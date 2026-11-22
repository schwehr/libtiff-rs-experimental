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

struct DecodeScratch {
    lengths: Vec<u8>,
    sym_codes: Vec<(u16, usize, usize)>,
}

impl DecodeScratch {
    fn new() -> Self {
        Self {
            lengths: Vec::with_capacity(2330),
            sym_codes: Vec::with_capacity(512),
        }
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
            table: vec![u32::from(sym)].into_boxed_slice(),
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

    fn build(code_lengths: &[u8], sym_codes: &mut Vec<(u16, usize, usize)>) -> Result<Self> {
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

        sym_codes.clear();
        for (sym, &len_u8) in code_lengths.iter().enumerate() {
            let len = usize::from(len_u8);
            if len == 0 {
                continue;
            }
            let msb_code = next_code[len];
            next_code[len] += 1;
            let rev = reverse_bits(msb_code, len) as usize;
            sym_codes.push((sym as u16, len, rev));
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
        let mut table = vec![0xFFFF_FFFFu32; root_size + total_sub];
        if max_len > ROOT_BITS {
            for (root_idx, &sub_bits) in sub_roots.iter().enumerate() {
                if sub_bits > 0 {
                    let sub_mask = (1u32 << sub_bits) - 1;
                    table[root_idx] = 0x8000_0000u32 | (sub_mask << 24) | sub_offsets[root_idx];
                }
            }
        }

        for &(sym, len, rev) in sym_codes.iter() {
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

    fn lut_bytes(&self) -> usize {
        if self.max_bits >= 2 {
            let root_size = 1usize << ROOT_BITS.min(usize::from(self.max_bits));
            let sub_len = self.table.len().saturating_sub(root_size);
            ROOT_SIZE * 4 + sub_len * 4
        } else {
            0
        }
    }

    fn pad_to_root256(&mut self) {
        if self.table.len() >= ROOT_SIZE || self.table.is_empty() {
            return;
        }
        let pat = &self.table[..];
        let mut padded = Vec::with_capacity(ROOT_SIZE);
        while padded.len() < ROOT_SIZE {
            padded.extend_from_slice(pat);
        }
        padded.truncate(ROOT_SIZE);
        self.table = padded.into_boxed_slice();
        self.mask = (ROOT_SIZE - 1) as u32;
    }

    #[inline]
    fn decode_subtable(table: &[u32], entry: u32, peek: usize) -> (u16, u8) {
        let sub_mask = ((entry >> 24) & 0x7F) as usize;
        let offset = (entry & 0x00FF_FFFF) as usize;
        let idx = offset + ((peek >> ROOT_BITS) & sub_mask);
        debug_assert!(idx < table.len());
        let sub_entry = table[idx.min(table.len() - 1)];
        ((sub_entry & 0xFFFF) as u16, (sub_entry >> 16) as u8)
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
    lut_budget: &mut usize,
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
        return Ok(PrefixCode::simple2(sym0 as u16, sym1 as u16));
    }

    let num_code_lengths = (reader.read_bits(4)? as usize) + 4;
    let mut bcode_lengths = [0u8; 19];
    for &sym in CODE_LENGTH_CODE_ORDER.iter().take(num_code_lengths) {
        bcode_lengths[sym] = reader.read_bits(3)? as u8;
    }
    let bcode_tree = PrefixCode::build(&bcode_lengths, &mut scratch.sym_codes)?;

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

    if !build_lut {
        PrefixCode::validate_only(lengths)?;
        return Ok(PrefixCode::single(0));
    }
    let pc = PrefixCode::build(lengths, &mut scratch.sym_codes)?;
    let bytes = pc.lut_bytes();
    if bytes > *lut_budget {
        return Err(WebpError::AllocationLimitExceeded(
            "VP8L Huffman lookup table memory budget exceeded",
        ));
    }
    *lut_budget -= bytes;
    Ok(pc)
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
}

impl HtreeGroup {
    fn read(
        reader: &mut BitReader<'_>,
        cache_size: usize,
        build_lut: bool,
        lut_budget: &mut usize,
        scratch: &mut DecodeScratch,
    ) -> Result<Self> {
        let green = read_prefix_code(
            reader,
            NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size,
            build_lut,
            lut_budget,
            scratch,
        )?;
        let red = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, lut_budget, scratch)?;
        let blue = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, lut_budget, scratch)?;
        let alpha = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, lut_budget, scratch)?;
        let distance =
            read_prefix_code(reader, NUM_DISTANCE_CODES, build_lut, lut_budget, scratch)?;
        let max_lit_bits = green.max_bits + red.max_bits + blue.max_bits + alpha.max_bits;
        Ok(Self {
            green,
            red,
            blue,
            alpha,
            distance,
            arena: Box::new([]),
            max_lit_bits,
        })
    }

    #[inline]
    fn pad_256(&mut self) {
        self.green.pad_to_root256();
        self.red.pad_to_root256();
        self.blue.pad_to_root256();
        self.alpha.pad_to_root256();
        self.distance.pad_to_root256();
    }

    fn build_arena(&mut self) {
        self.pad_256();
        let trees = [
            &self.green,
            &self.red,
            &self.blue,
            &self.alpha,
            &self.distance,
        ];
        if trees.iter().any(|t| t.table.len() < ROOT_SIZE) {
            return;
        }
        let mut total_sub = 0usize;
        for t in trees {
            total_sub += t.table.len() - ROOT_SIZE;
        }
        let mut arena = vec![0u32; ARENA_ROOT_LEN + total_sub];
        let mut sub_cursor = ARENA_ROOT_LEN;
        for (slot, t) in trees.iter().enumerate() {
            let root_base = slot * ROOT_SIZE;
            arena[root_base..root_base + ROOT_SIZE].copy_from_slice(&t.table[..ROOT_SIZE]);
            let sub_len = t.table.len() - ROOT_SIZE;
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
    cache_size: usize,
    huffman_bits: u8,
    entropy_width: usize,
    entropy_img: Option<Vec<u32>>,
    groups: Vec<HtreeGroup>,
    lit_kind: u8,
}

fn read_vp8l_stream_header(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    allow_meta: bool,
    lut_budget: &mut usize,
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

    let (huffman_bits, entropy_width, mut entropy_img, num_stream_groups, used_mask, remap) =
        if allow_meta && reader.read_bits(1)? == 1 {
            let hbits = (reader.read_bits(3)? as u8) + 2;
            let ew = subsampled_size(width, hbits);
            let eh = subsampled_size(height, hbits);
            let eimg = decode_image_stream(reader, ew, eh, false, lut_budget)?;
            let mut max_id = 0usize;
            for &px in &eimg {
                let gid = ((px >> 8) & 0xFFFF) as usize;
                max_id = max_id.max(gid);
            }
            let num_stream = max_id + 1;
            let mut used = vec![false; num_stream];
            for &px in &eimg {
                used[((px >> 8) & 0xFFFF) as usize] = true;
            }
            let mut map = vec![0u16; num_stream];
            let mut next_dense = 0usize;
            for (gid, &is_used) in used.iter().enumerate() {
                if is_used {
                    map[gid] = next_dense as u16;
                    next_dense += 1;
                }
            }
            (hbits, ew, Some(eimg), num_stream, Some(used), map)
        } else {
            (0u8, 0usize, None, 1usize, None, Vec::new())
        };

    let mut scratch = DecodeScratch::new();
    let mut groups = Vec::with_capacity(if used_mask.is_some() {
        remap.len().min(width * height)
    } else {
        1
    });
    match used_mask {
        None => {
            groups.push(HtreeGroup::read(
                reader,
                cache_size,
                true,
                lut_budget,
                &mut scratch,
            )?);
        }
        Some(ref used) => {
            for &is_used in used.iter().take(num_stream_groups) {
                let g = HtreeGroup::read(reader, cache_size, is_used, lut_budget, &mut scratch)?;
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

    if groups.len() <= 512 {
        for g in &mut groups {
            g.build_arena();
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
    Ok(Vp8lStreamHeader {
        color_cache_bits,
        cache_size,
        huffman_bits,
        entropy_width,
        entropy_img,
        groups,
        lit_kind,
    })
}

fn decode_image_stream_u32(
    reader: &mut BitReader<'_>,
    hdr: &Vp8lStreamHeader,
    width: usize,
    height: usize,
) -> Result<Vec<u32>> {
    let mut color_cache = vec![0u32; hdr.cache_size];
    let total_pixels = width * height;
    let mut pixels = vec![0u32; total_pixels];
    let has_fast = reader.data.len() >= 8;
    let fast_end = reader.data.len().saturating_sub(8);
    let cache_shift = 32 - u32::from(hdr.color_cache_bits.max(1));

    match (hdr.color_cache_bits != 0, hdr.entropy_img.as_deref()) {
        (false, None) => dispatch_lit_driver::<NoCache, NoMeta>(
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
        )?,
        (true, None) => dispatch_lit_driver::<WithCache, NoMeta>(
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
        )?,
        (false, Some(eimg)) => dispatch_lit_driver::<NoCache, WithMeta>(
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
        )?,
        (true, Some(eimg)) => dispatch_lit_driver::<WithCache, WithMeta>(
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
        )?,
    }

    Ok(pixels)
}

fn decode_image_stream(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    allow_meta: bool,
    lut_budget: &mut usize,
) -> Result<Vec<u32>> {
    let hdr = read_vp8l_stream_header(reader, width, height, allow_meta, lut_budget)?;
    decode_image_stream_u32(reader, &hdr, width, height)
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
    fn update_one(color_cache: &mut [u32], cache_shift: u32, px: u32);
    fn update_slice(color_cache: &mut [u32], cache_shift: u32, slice: &[u32]);
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        color_cache: &mut [u32],
        cache_shift: u32,
    );
    #[allow(clippy::too_many_arguments)]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut [u32],
        cache_shift: u32,
    ) -> Result<()>;
}

struct NoCache;
struct WithCache;

impl CachePolicy for NoCache {
    const HAS_CACHE: bool = false;

    #[inline]
    fn update_one(_color_cache: &mut [u32], _cache_shift: u32, _px: u32) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_slice(_color_cache: &mut [u32], _cache_shift: u32, _slice: &[u32]) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        _color_cache: &mut [u32],
        _cache_shift: u32,
    ) {
        for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
            *d = s;
        }
    }

    #[inline]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut [u32],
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

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_one(color_cache: &mut [u32], cache_shift: u32, px: u32) {
        debug_assert!(!color_cache.is_empty());
        let h = (px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift;
        let mask = color_cache.len() - 1;
        color_cache[(h as usize) & mask] = px;
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_slice(color_cache: &mut [u32], cache_shift: u32, slice: &[u32]) {
        debug_assert!(!color_cache.is_empty());
        let mask = color_cache.len() - 1;
        let mut c4 = slice.chunks_exact(4);
        for c in c4.by_ref() {
            let h0 = ((c[0].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift) as usize & mask;
            let h1 = ((c[1].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift) as usize & mask;
            let h2 = ((c[2].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift) as usize & mask;
            let h3 = ((c[3].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift) as usize & mask;
            color_cache[h0] = c[0];
            color_cache[h1] = c[1];
            color_cache[h2] = c[2];
            color_cache[h3] = c[3];
        }
        for &px in c4.remainder() {
            let h = (px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift;
            color_cache[(h as usize) & mask] = px;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        color_cache: &mut [u32],
        cache_shift: u32,
    ) {
        debug_assert!(!color_cache.is_empty());
        let mask = color_cache.len() - 1;
        for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
            *d = s;
            let h = (s.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> cache_shift;
            color_cache[(h as usize) & mask] = s;
        }
    }

    #[inline]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut [u32],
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
            let px = color_cache[cache_idx];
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

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn lit_cold_tail_step<L: LitPolicy>(
    lit: L,
    data: &[u8],
    rpos: usize,
    buf: u64,
    bits: u8,
    active_group: &HtreeGroup,
    green_sym: usize,
) -> Result<LitFastStep> {
    let mut br = BitReader {
        data,
        pos: rpos,
        buf,
        bits,
        pad_bytes: 0,
    };
    let argb = lit.decode_slow(&mut br, active_group, green_sym)?;
    Ok(LitFastStep::ColdTail {
        argb,
        rpos: br.pos,
        buf: br.buf,
        bits: br.bits,
        pad_bytes: br.pad_bytes,
    })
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
        if *bits < 30 {
            if *rpos <= fast_end {
                (*buf, *rpos, *bits) = fill_56_bytes_fast(data, *rpos, *buf, *bits);
            } else {
                return lit_cold_tail_step(self, data, *rpos, *buf, *bits, active_group, green_sym);
            }
        }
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
        if *bits < 15 {
            if *rpos <= fast_end {
                (*buf, *rpos, *bits) = fill_56_bytes_fast(data, *rpos, *buf, *bits);
            } else {
                return lit_cold_tail_step(self, data, *rpos, *buf, *bits, active_group, green_sym);
            }
        }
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
        if *bits < active_group.max_lit_bits - active_group.green.max_bits {
            if *rpos <= fast_end {
                (*buf, *rpos, *bits) = fill_56_bytes_fast(data, *rpos, *buf, *bits);
            } else {
                return lit_cold_tail_step(self, data, *rpos, *buf, *bits, active_group, green_sym);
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

impl LitPolicy for LitFull {
    #[inline]
    fn init(_group: &HtreeGroup) -> Self {
        Self
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.max_lit_bits.min(56)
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
        let (red, rb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE, *buf as usize);
        *buf >>= rb;
        *bits -= rb;
        if *bits < 30 {
            if *rpos <= fast_end {
                (*buf, *rpos, *bits) = fill_56_bytes_fast(data, *rpos, *buf, *bits);
            } else {
                let (argb, nr, nb, nbits, npad) = decode_blue_alpha_cold(
                    data,
                    *rpos,
                    *buf,
                    *bits,
                    active_group,
                    red as u8,
                    green_sym as u8,
                )?;
                return Ok(LitFastStep::ColdTail {
                    argb,
                    rpos: nr,
                    buf: nb,
                    bits: nbits,
                    pad_bytes: npad,
                });
            }
        }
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
    color_cache: &mut [u32],
    cache_shift: u32,
    has_fast: bool,
    fast_end: usize,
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
        ),
    }
}

#[inline(never)]
fn copy_lz77_run_out<C: CachePolicy>(
    pixels: &mut [u32],
    pos: usize,
    length: usize,
    dist: usize,
    color_cache: &mut [u32],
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
    color_cache: &mut [u32],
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
fn decode_blue_alpha_cold(
    data: &[u8],
    rpos: usize,
    buf: u64,
    bits: u8,
    active_group: &HtreeGroup,
    red: u8,
    green: u8,
) -> Result<(u32, usize, u64, u8, u8)> {
    let mut br = BitReader {
        data,
        pos: rpos,
        buf,
        bits,
        pad_bytes: 0,
    };
    let blue = active_group.blue.decode(&mut br)? as u8;
    let al = active_group.alpha.decode(&mut br)? as u8;
    Ok((
        argb_pack(al, red, green, blue),
        br.pos,
        br.buf,
        br.bits,
        br.pad_bytes,
    ))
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
    color_cache: &mut [u32],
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
    color_cache: &mut [u32],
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
    color_cache: &mut [u32],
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
    color_cache: &mut [u32],
    cache_shift: u32,
    has_fast: bool,
    fast_end: usize,
) -> Result<()> {
    let pixels = &mut pixels[..total_pixels];
    if C::HAS_CACHE {
        assert!(!color_cache.is_empty());
    }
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
                        let mask = color_cache.len() - 1;
                        debug_assert!(cache_idx < color_cache.len());
                        let px = color_cache[cache_idx & mask];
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
    color_cache: &mut [u32],
    cache_shift: u32,
) -> usize {
    if dist == 1 {
        let px = pixels[pos - 1];
        pixels[pos..pos + length].fill(px);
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
    color_cache: &mut [u32],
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

#[inline]
fn apply_cross_color_row(row_px: &mut [u32], cc_grid_row: &[u32], width: usize, tile_w: usize) {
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

        let mut chunks = row_px[x0..x1].chunks_exact_mut(8);
        for chunk in chunks.by_ref() {
            for px in chunk.iter_mut() {
                let v = *px;
                let gs = i16::from((v >> 8) as u8 as i8);
                let r0 = ((v >> 16) & 0xFF) as i16;
                let r = (r0 + ((gr * gs) >> 5)) as u8;
                let rs = i16::from(r as i8);
                let b0 = (v & 0xFF) as i16;
                let b = (b0 + ((gb * gs) >> 5) + ((rb * rs) >> 5)) as u8;
                *px = (v & 0xFF00_FF00) | (u32::from(r) << 16) | u32::from(b);
            }
        }
        for px in chunks.into_remainder() {
            let v = *px;
            let gs = i16::from((v >> 8) as u8 as i8);
            let r0 = ((v >> 16) & 0xFF) as i16;
            let r = (r0 + ((gr * gs) >> 5)) as u8;
            let rs = i16::from(r as i8);
            let b0 = (v & 0xFF) as i16;
            let b = (b0 + ((gb * gs) >> 5) + ((rb * rs) >> 5)) as u8;
            *px = (v & 0xFF00_FF00) | (u32::from(r) << 16) | u32::from(b);
        }
    }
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
const fn sad4(x: u64, y: u64) -> u16 {
    let d = (x | 0x0100_0100_0100_0100) - y;
    let neg_bit = (!d) & 0x0100_0100_0100_0100;
    let s1 = neg_bit >> 8;
    let mask = neg_bit - s1;
    let abs4 = ((d ^ mask) + s1) & 0x00FF_00FF_00FF_00FF;
    (abs4.wrapping_mul(0x0001_0001_0001_0001) >> 48) as u16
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

#[inline]
fn add_row_slice_swar(cur_t: &mut [u32], src: &[u32]) {
    let mut dc = cur_t.chunks_exact_mut(4);
    let mut sc = src.chunks_exact(4);
    for (d, s) in dc.by_ref().zip(sc.by_ref()) {
        let a: [[u8; 4]; 4] = [
            d[0].to_le_bytes(),
            d[1].to_le_bytes(),
            d[2].to_le_bytes(),
            d[3].to_le_bytes(),
        ];
        let b: [[u8; 4]; 4] = [
            s[0].to_le_bytes(),
            s[1].to_le_bytes(),
            s[2].to_le_bytes(),
            s[3].to_le_bytes(),
        ];
        for k in 0..4 {
            d[k] = u32::from_le_bytes([
                a[k][0].wrapping_add(b[k][0]),
                a[k][1].wrapping_add(b[k][1]),
                a[k][2].wrapping_add(b[k][2]),
                a[k][3].wrapping_add(b[k][3]),
            ]);
        }
    }
    for (d, &s) in dc.into_remainder().iter_mut().zip(sc.remainder()) {
        *d = add_pixels(*d, s);
    }
}

#[inline]
fn add_avg_row_slice_swar(cur_t: &mut [u32], src_a: &[u32], src_b: &[u32]) {
    let mut dc = cur_t.chunks_exact_mut(4);
    let mut ac = src_a.chunks_exact(4);
    let mut bc = src_b.chunks_exact(4);
    for ((d, sa), sb) in dc.by_ref().zip(ac.by_ref()).zip(bc.by_ref()) {
        for k in 0..4 {
            let a = sa[k].to_le_bytes();
            let b = sb[k].to_le_bytes();
            let c = d[k].to_le_bytes();
            d[k] = u32::from_le_bytes([
                c[0].wrapping_add(((u16::from(a[0]) + u16::from(b[0])) >> 1) as u8),
                c[1].wrapping_add(((u16::from(a[1]) + u16::from(b[1])) >> 1) as u8),
                c[2].wrapping_add(((u16::from(a[2]) + u16::from(b[2])) >> 1) as u8),
                c[3].wrapping_add(((u16::from(a[3]) + u16::from(b[3])) >> 1) as u8),
            ]);
        }
    }
    for (d, (&sa, &sb)) in dc
        .into_remainder()
        .iter_mut()
        .zip(ac.remainder().iter().zip(bc.remainder()))
    {
        *d = add_pixels(*d, average2(sa, sb));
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
fn apply_predictor_mid_tile(prev_t: &[u32], cur_t: &mut [u32], left: u32, mode: u8) -> u32 {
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
        5 => {
            let mut left64 = unpack4(left);
            for (dst, (&t, &tr)) in cur_t
                .iter_mut()
                .zip(prev_t[1..=tlen].iter().zip(&prev_t[2..tlen + 2]))
            {
                let pred = avg4(avg4(left64, unpack4(tr)), unpack4(t));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
        6 => {
            let mut left64 = unpack4(left);
            for (dst, &tl) in cur_t.iter_mut().zip(&prev_t[..tlen]) {
                let pred = avg4(left64, unpack4(tl));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
        7 => {
            let mut left64 = unpack4(left);
            for (dst, &t) in cur_t.iter_mut().zip(&prev_t[1..=tlen]) {
                let pred = avg4(left64, unpack4(t));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
        8 => {
            add_avg_row_slice_swar(cur_t, &prev_t[..tlen], &prev_t[1..=tlen]);
            cur_t[tlen - 1]
        }
        9 => {
            add_avg_row_slice_swar(cur_t, &prev_t[1..=tlen], &prev_t[2..tlen + 2]);
            cur_t[tlen - 1]
        }
        10 => {
            let mut left64 = unpack4(left);
            for (dst, ((&tl, &t), &tr)) in cur_t.iter_mut().zip(
                prev_t[..tlen]
                    .iter()
                    .zip(&prev_t[1..=tlen])
                    .zip(&prev_t[2..tlen + 2]),
            ) {
                let pred = avg4(avg4(left64, unpack4(tl)), avg4(unpack4(t), unpack4(tr)));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
        11 => {
            let mut left64 = unpack4(left);
            let mut off = 0usize;
            while off < tlen {
                let n = (tlen - off).min(32);
                let mut pa_arr = [0u16; 32];
                for ((out, &t), &tl) in pa_arr[..n]
                    .iter_mut()
                    .zip(&prev_t[off + 1..off + 1 + n])
                    .zip(&prev_t[off..off + n])
                {
                    let [t0, t1, t2, t3] = t.to_le_bytes();
                    let [l0, l1, l2, l3] = tl.to_le_bytes();
                    *out = u16::from(t0.abs_diff(l0))
                        + u16::from(t1.abs_diff(l1))
                        + u16::from(t2.abs_diff(l2))
                        + u16::from(t3.abs_diff(l3));
                }
                for (((dst, &t), &tl), &pa) in cur_t[off..off + n]
                    .iter_mut()
                    .zip(&prev_t[off + 1..off + 1 + n])
                    .zip(&prev_t[off..off + n])
                    .zip(&pa_arr[..n])
                {
                    let tl64 = unpack4(tl);
                    let pb = sad4(left64, tl64);
                    let t64 = unpack4(t);
                    let pred = if pa < pb { left64 } else { t64 };
                    left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                    *dst = pack4(left64);
                }
                off += n;
            }
            pack4(left64)
        }
        12 => {
            let mut left64 = unpack4(left);
            for (dst, (&t, &tl)) in cur_t
                .iter_mut()
                .zip(prev_t[1..=tlen].iter().zip(&prev_t[..tlen]))
            {
                let pred = clamp_full4(left64, unpack4(t), unpack4(tl));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
        _ => {
            let mut left64 = unpack4(left);
            for (dst, (&t, &tl)) in cur_t
                .iter_mut()
                .zip(prev_t[1..=tlen].iter().zip(&prev_t[..tlen]))
            {
                let pred = clamp_half4(avg4(left64, unpack4(t)), unpack4(tl));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
            pack4(left64)
        }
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

#[inline]
fn apply_predictor_row(
    prev: &[u32],
    cur: &mut [u32],
    pred_grid_row: &[u32],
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
            left = apply_predictor_mid_tile(&prev[x0 - 1..=xe], &mut cur[x0..xe], left, mode);
        }
        if x1 >= n {
            apply_predictor_last_px(cur, prev, cur0, n, mode);
            break;
        }
        x0 = x1;
        ti = ti_end;
    }
}

#[inline]
fn apply_row_nonpred_transforms(
    row: &mut [u32],
    subg: bool,
    cc: Option<(u8, usize, &[u32])>,
    subg_first: bool,
    y: usize,
    width: usize,
) {
    if subg && subg_first {
        apply_subtract_green_row(row);
    }
    if let Some((size_bits, grid_width, data)) = cc {
        let tile_w = 1usize << size_bits;
        let off = (y >> size_bits) * grid_width;
        apply_cross_color_row(row, &data[off..off + grid_width], width, tile_w);
    }
    if subg && !subg_first {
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
                let (pre_subg, pre_cc, pre_subg_first) =
                    extract_nonpred_flags(&transforms[pred_idx + 1..]);
                let (post_subg, post_cc, post_subg_first) =
                    extract_nonpred_flags(&transforms[..pred_idx]);
                let has_post = post_subg || post_cc.is_some();
                let p_tw = 1usize << p_bits;
                let mut prev_buf = if has_post {
                    vec![0u32; width]
                } else {
                    Vec::new()
                };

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
                        apply_row_nonpred_transforms(
                            row0,
                            post_subg,
                            post_cc,
                            post_subg_first,
                            0,
                            width,
                        );
                    }
                }

                for y in 1..height {
                    let row = y * width;
                    let (above_all, cur_all) = pixels.split_at_mut(row);
                    let cur = &mut cur_all[..width];
                    apply_row_nonpred_transforms(cur, pre_subg, pre_cc, pre_subg_first, y, width);
                    let p_off = (y >> p_bits) * *p_gw;
                    let prev = if has_post {
                        prev_buf.as_slice()
                    } else {
                        &above_all[row - width..row]
                    };
                    apply_predictor_row(prev, cur, &p_data[p_off..p_off + *p_gw], width, p_tw);
                    if has_post {
                        if y + 1 < height {
                            prev_buf.copy_from_slice(cur);
                        }
                        apply_row_nonpred_transforms(
                            cur,
                            post_subg,
                            post_cc,
                            post_subg_first,
                            y,
                            width,
                        );
                    }
                }
                return pixels;
            }
        } else if !transforms.is_empty() {
            let (subg, cc, subg_first) = extract_nonpred_flags(transforms);
            for y in 0..height {
                let row = y * width;
                apply_row_nonpred_transforms(
                    &mut pixels[row..row + width],
                    subg,
                    cc,
                    subg_first,
                    y,
                    width,
                );
            }
            return pixels;
        }
    }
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
                if wb == 0 {
                    for px in &mut pixels {
                        *px = pal[((*px >> 8) & 0xFF) as usize];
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
    lut_budget: &mut usize,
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
                let grid = decode_image_stream(reader, gw, gh, false, lut_budget)?;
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
                let grid = decode_image_stream(reader, gw, gh, false, lut_budget)?;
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
                let mut palette = decode_image_stream(reader, table_size, 1, false, lut_budget)?;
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

pub(crate) fn decode_vp8l_alpha(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(WebpError::InvalidInput("invalid VP8L dimensions"));
    }
    let mut lut_budget = (u64::from(width) * u64::from(height))
        .min(67_108_864)
        .saturating_mul(64)
        .clamp(256 * 1024, 256 * 1024 * 1024) as usize;
    let mut reader = BitReader::new(data);
    let w = width as usize;
    let h = height as usize;
    let (curr_width, transforms) = read_vp8l_transforms(&mut reader, w, h, &mut lut_budget)?;
    let raw_pixels = decode_image_stream(&mut reader, curr_width, h, true, &mut lut_budget)?;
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

pub(crate) fn decode_vp8l_raw_with_limit(
    data: &[u8],
    width: u32,
    height: u32,
    max_pixels: u64,
) -> Result<Vec<u32>> {
    let mut lut_budget = (max_pixels.min(67_108_864) as usize)
        .saturating_mul(64)
        .clamp(256 * 1024, 256 * 1024 * 1024);

    let mut reader = BitReader::new(data);
    let height = height as usize;
    let (curr_width, transforms) =
        read_vp8l_transforms(&mut reader, width as usize, height, &mut lut_budget)?;

    let hdr = read_vp8l_stream_header(&mut reader, curr_width, height, true, &mut lut_budget)?;
    let raw_pixels = decode_image_stream_u32(&mut reader, &hdr, curr_width, height)?;
    Ok(apply_inverse_transforms(
        raw_pixels,
        curr_width,
        height,
        &transforms,
    ))
}

/// Decode a `VP8L` lossless chunk into `(width, height, has_alpha, argb_u32_pixels)`.
pub fn decode_vp8l_argb(data: &[u8]) -> Result<(u32, u32, bool, Vec<u32>)> {
    let hdr = parse_vp8l_header(data)?;
    let pixels = decode_vp8l_raw(&data[5..], hdr.width, hdr.height)?;
    Ok((hdr.width, hdr.height, hdr.has_alpha, pixels))
}

pub(crate) fn decode_vp8l_rgba_with_limit(
    data: &[u8],
    max_pixels: u64,
) -> Result<(u32, u32, bool, Vec<u8>)> {
    let hdr = parse_vp8l_header(data)?;
    let argb = decode_vp8l_raw_with_limit(&data[5..], hdr.width, hdr.height, max_pixels)?;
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

#[allow(clippy::inline_always)]
#[inline(always)]
const fn pack_rgb_quad_words(p0: u32, p1: u32, p2: u32, p3: u32) -> (u32, u32, u32) {
    let w0 =
        ((p0 >> 16) & 0xFF) | (p0 & 0x0000_FF00) | ((p0 & 0xFF) << 16) | ((p1 & 0x00FF_0000) << 8);
    let w1 =
        ((p1 >> 8) & 0xFF) | ((p1 & 0xFF) << 8) | (p2 & 0x00FF_0000) | ((p2 & 0x0000_FF00) << 16);
    let w2 =
        (p2 & 0xFF) | ((p3 >> 8) & 0x0000_FF00) | ((p3 & 0x0000_FF00) << 8) | ((p3 & 0xFF) << 24);
    (w0, w1, w2)
}

pub(crate) fn decode_vp8l_rgb_with_limit(
    data: &[u8],
    max_pixels: u64,
) -> Result<(u32, u32, Vec<u8>)> {
    let hdr = parse_vp8l_header(data)?;
    let argb = decode_vp8l_raw_with_limit(&data[5..], hdr.width, hdr.height, max_pixels)?;
    let mut rgb = vec![0u8; argb.len() * 3];
    let n4 = argb.len() / 4;
    for (dst12, src4) in rgb[..n4 * 12]
        .chunks_exact_mut(12)
        .zip(argb[..n4 * 4].chunks_exact(4))
    {
        let (w0, w1, w2) = pack_rgb_quad_words(src4[0], src4[1], src4[2], src4[3]);
        dst12[0..4].copy_from_slice(&w0.to_le_bytes());
        dst12[4..8].copy_from_slice(&w1.to_le_bytes());
        dst12[8..12].copy_from_slice(&w2.to_le_bytes());
    }
    for (dst, &px) in rgb[n4 * 12..].chunks_exact_mut(3).zip(&argb[n4 * 4..]) {
        dst[0] = ((px >> 16) & 0xFF) as u8;
        dst[1] = ((px >> 8) & 0xFF) as u8;
        dst[2] = (px & 0xFF) as u8;
    }
    Ok((hdr.width, hdr.height, rgb))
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

#[derive(Clone, Copy)]
struct PmNode {
    weight: u64,
    left: i32,
    right: i32,
}

struct HuffmanScratch {
    active: Vec<(usize, u64)>,
    slab: Vec<PmNode>,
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
            slab: Vec::with_capacity(4096),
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
    sc.slab.clear();
    for &(s, w) in &sc.active {
        sc.slab.push(PmNode {
            weight: w,
            left: !(s as i32),
            right: -1,
        });
    }

    sc.curr.clear();
    for _level in 0..max_bits {
        sc.pairs.clear();
        let mut i = 0;
        while i + 1 < sc.curr.len() {
            let l_idx = sc.curr[i];
            let r_idx = sc.curr[i + 1];
            let w = sc.slab[l_idx].weight.saturating_add(sc.slab[r_idx].weight);
            let node_idx = sc.slab.len();
            sc.slab.push(PmNode {
                weight: w,
                left: l_idx as i32,
                right: r_idx as i32,
            });
            sc.pairs.push(node_idx);
            i += 2;
        }
        sc.next.clear();
        let (mut bi, mut pi) = (0usize, 0usize);
        while bi < k && pi < sc.pairs.len() {
            if sc.slab[bi].weight <= sc.slab[sc.pairs[pi]].weight {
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
        let node = sc.slab[idx];
        if node.left < 0 {
            sc.lengths[(!node.left) as usize] += 1;
        } else {
            sc.dfs.push(node.left as usize);
            sc.dfs.push(node.right as usize);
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
        len_sym: usize,
        len_ex: u32,
        len_eb: u8,
        dist_sym: usize,
        dist_ex: u32,
        dist_eb: u8,
    },
    Cache(usize),
}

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

#[inline]
fn find_best_match_at(
    pixels: &[u32],
    pos: usize,
    width: usize,
    est_lit_half_bits: i32,
    head: &[u32],
    prev: &[u32],
    max_chain: usize,
) -> MatchCand {
    const HASH_BITS: usize = 18;
    const MAX_BACKWARD_LIMIT: usize = (1 << 20) - 120;
    let hash_pair = |a: u32, b: u32| -> usize {
        (((a.wrapping_mul(0x9E37_79B1)) ^ (b.wrapping_mul(0x85EB_CA77))) >> (32 - HASH_BITS))
            as usize
    };
    let len_eb = |m: usize| -> i32 {
        if m <= 4 {
            0
        } else {
            (usize::BITS - (m - 1).leading_zeros() - 2) as i32
        }
    };

    let mut best = MatchCand {
        len: 0,
        dist_code: 0,
        score: 0,
    };
    if pos == 0 {
        return best;
    }

    let max_match = (pixels.len() - pos).min(4096);
    for (dc_idx, &(dx, dy)) in DISTANCE_MAP[..16].iter().enumerate() {
        let d = isize::from(dy) * (width as isize) + isize::from(dx);
        if d >= 1 && (d as usize) <= pos {
            let src = pos - (d as usize);
            if pixels[src] == pixels[pos] {
                let mut m = 1usize;
                while m < max_match && pixels[src + m] == pixels[pos + m] {
                    m += 1;
                }
                let copy_half_bits = (10 + (dist_code_eb(dc_idx + 1) as i32) + len_eb(m)) * 2;
                let gain = (m as i32) * est_lit_half_bits - copy_half_bits;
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

    if pos + 1 < pixels.len() && best.len < 256 {
        let h = hash_pair(pixels[pos], pixels[pos + 1]);
        let mut cur = head[h];
        let mut steps = 0usize;
        while cur != u32::MAX && steps < max_chain {
            let src = cur as usize;
            let dist = pos - src;
            if dist > MAX_BACKWARD_LIMIT {
                break;
            }
            if pixels[src] == pixels[pos] && pixels[src + 1] == pixels[pos + 1] {
                let mut m = 2usize;
                while m < max_match && pixels[src + m] == pixels[pos + m] {
                    m += 1;
                }
                let dc = linear_to_dist_code(dist, width);
                let copy_half_bits = (10 + (dist_code_eb(dc) as i32) + len_eb(m)) * 2;
                let gain = (m as i32) * est_lit_half_bits - copy_half_bits;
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
            cur = prev[src];
            steps += 1;
        }
    }
    best
}

fn find_raw_tokens(
    pixels: &[u32],
    width: usize,
    level: u8,
    est_lit_half_bits: u32,
) -> Vec<RawMatchToken> {
    const HASH_BITS: usize = 18;
    const HASH_SIZE: usize = 1 << HASH_BITS;

    let mut out = Vec::with_capacity(pixels.len() / 2 + 16);
    if level == 0 || pixels.len() < 4 {
        for &px in pixels {
            out.push(RawMatchToken::Lit(px));
        }
        return out;
    }

    let max_chain = match level {
        1..=2 => 4usize,
        3..=4 => 8,
        5..=6 => 20,
        _ => 32,
    };
    let lazy_enabled = level >= 5;
    let lit_half_bits = est_lit_half_bits as i32;

    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; pixels.len()];
    let mut pos = 0usize;

    let hash_pair = |a: u32, b: u32| -> usize {
        (((a.wrapping_mul(0x9E37_79B1)) ^ (b.wrapping_mul(0x85EB_CA77))) >> (32 - HASH_BITS))
            as usize
    };

    while pos < pixels.len() {
        let best = find_best_match_at(pixels, pos, width, lit_half_bits, &head, &prev, max_chain);

        if best.len >= 2 || (best.len == 1 && best.score > 2 && best.dist_code <= 8) {
            if lazy_enabled && best.len >= 2 && best.len <= 24 && pos + 2 < pixels.len() {
                let next_best = find_best_match_at(
                    pixels,
                    pos + 1,
                    width,
                    lit_half_bits,
                    &head,
                    &prev,
                    max_chain / 2,
                );
                if next_best.score > best.score + (lit_half_bits / 2) {
                    out.push(RawMatchToken::Lit(pixels[pos]));
                    let h = hash_pair(pixels[pos], pixels[pos + 1]);
                    prev[pos] = head[h];
                    head[h] = pos as u32;
                    pos += 1;
                    continue;
                }
            }
            out.push(RawMatchToken::Copy {
                len: best.len as u16,
                dist_code: best.dist_code as u32,
            });
            let end = (pos + best.len).min(pixels.len().saturating_sub(1));
            for p in pos..end {
                let h = hash_pair(pixels[p], pixels[p + 1]);
                prev[p] = head[h];
                head[h] = p as u32;
            }
            pos += best.len;
        } else {
            out.push(RawMatchToken::Lit(pixels[pos]));
            if pos + 1 < pixels.len() {
                let h = hash_pair(pixels[pos], pixels[pos + 1]);
                prev[pos] = head[h];
                head[h] = pos as u32;
            }
            pos += 1;
        }
    }

    out
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn huffman_tree_cost_bits(freqs: &[u32]) -> f64 {
    let mut total = 0u64;
    for &f in freqs {
        total += u64::from(f);
    }
    if total == 0 {
        return 4.0;
    }
    let log_tot = (total as f64).log2();
    let mut bits = 0.0f64;
    let mut active = 0usize;
    let mut last_nz = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            let ff = f64::from(f);
            bits += ff * (log_tot - ff.log2());
            active += 1;
            last_nz = sym;
        }
    }
    if active == 1 {
        return if last_nz < 256 { 10.0 } else { 48.0 };
    }
    if active == 2 {
        return (total as f64) + if last_nz < 256 { 19.0 } else { 64.0 };
    }
    bits + 75.0 + (active as f64) * 5.8 + (last_nz as f64) * 0.15
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn shannon_cost_bits(freqs: &[u32]) -> f64 {
    let mut total = 0u64;
    for &f in freqs {
        total += u64::from(f);
    }
    if total == 0 {
        return 0.0;
    }
    let log_tot = (total as f64).log2();
    let mut bits = 0.0f64;
    let mut active = 0usize;
    for &f in freqs {
        if f > 0 {
            let ff = f64::from(f);
            bits += ff * (log_tot - ff.log2());
            active += 1;
        }
    }
    bits + (active as f64) * 5.5
}

#[allow(clippy::cast_precision_loss)]
fn eval_cache_bits_cost(raw: &[RawMatchToken], pixels: &[u32], cache_bits: u8) -> f64 {
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let mut cache = vec![0u32; cache_size];
    let mut cache_init = vec![false; cache_size];
    let mut green_freqs = vec![0u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size];
    let mut red_freqs = [0u32; NUM_LITERAL_CODES];
    let mut blue_freqs = [0u32; NUM_LITERAL_CODES];
    let mut alpha_freqs = [0u32; NUM_LITERAL_CODES];
    let mut dist_freqs = [0u32; NUM_DISTANCE_CODES];
    let shift = 32 - u32::from(cache_bits.max(1));
    let mut pos = 0usize;
    let mut extra_bits = 0u64;

    for &tok in raw {
        match tok {
            RawMatchToken::Lit(px) => {
                if cache_bits > 0 {
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        green_freqs[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                        pos += 1;
                        continue;
                    }
                    cache[ch] = px;
                    cache_init[ch] = true;
                }
                green_freqs[((px >> 8) & 0xFF) as usize] += 1;
                red_freqs[((px >> 16) & 0xFF) as usize] += 1;
                blue_freqs[(px & 0xFF) as usize] += 1;
                alpha_freqs[((px >> 24) & 0xFF) as usize] += 1;
                pos += 1;
            }
            RawMatchToken::Copy { len, dist_code } => {
                let len_u = usize::from(len);
                if len_u == 1 && cache_bits > 0 {
                    let px = pixels[pos];
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        green_freqs[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                        pos += 1;
                        continue;
                    }
                }
                let (ls, _, leb) = encode_lz77_prefix(len_u);
                let (ds, _, deb) = encode_lz77_prefix(dist_code as usize);
                green_freqs[NUM_LITERAL_CODES + ls] += 1;
                dist_freqs[ds] += 1;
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

    shannon_cost_bits(&green_freqs)
        + shannon_cost_bits(&red_freqs)
        + shannon_cost_bits(&blue_freqs)
        + shannon_cost_bits(&alpha_freqs)
        + shannon_cost_bits(&dist_freqs)
        + (extra_bits as f64)
}

fn materialize_tokens(
    raw: &[RawMatchToken],
    pixels: &[u32],
    cache_bits: u8,
) -> Vec<(EncodedToken, u16)> {
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let mut cache = vec![0u32; cache_size];
    let mut cache_init = vec![false; cache_size];
    let shift = 32 - u32::from(cache_bits.max(1));
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;

    for &tok in raw {
        match tok {
            RawMatchToken::Lit(px) => {
                if cache_bits > 0 {
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        out.push((EncodedToken::Cache(ch), 1));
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
                        out.push((EncodedToken::Cache(ch), 1));
                        pos += 1;
                        continue;
                    }
                }
                let (len_sym, len_ex, len_eb) = encode_lz77_prefix(len_u);
                let (dist_sym, dist_ex, dist_eb) = encode_lz77_prefix(dist_code as usize);
                out.push((
                    EncodedToken::Copy {
                        len_sym,
                        len_ex,
                        len_eb,
                        dist_sym,
                        dist_ex,
                        dist_eb,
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
        }
    }

    fn recompute_cost(&mut self) {
        self.cost = huffman_tree_cost_bits(&self.g)
            + huffman_tree_cost_bits(&self.r)
            + huffman_tree_cost_bits(&self.b)
            + huffman_tree_cost_bits(&self.a)
            + huffman_tree_cost_bits(&self.d);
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
        fn comb(a: &[u32], b: &[u32]) -> f64 {
            let mut tot = 0u64;
            for (&x, &y) in a.iter().zip(b) {
                tot += u64::from(x + y);
            }
            if tot == 0 {
                return 4.0;
            }
            let log_t = (tot as f64).log2();
            let mut bits = 0.0;
            let mut act = 0usize;
            let mut last_nz = 0usize;
            for (sym, (&x, &y)) in a.iter().zip(b).enumerate() {
                let s = x + y;
                if s > 0 {
                    let sf = f64::from(s);
                    bits += sf * (log_t - sf.log2());
                    act += 1;
                    last_nz = sym;
                }
            }
            if act == 1 {
                return if last_nz < 256 { 10.0 } else { 48.0 };
            }
            if act == 2 {
                return (tot as f64) + if last_nz < 256 { 19.0 } else { 64.0 };
            }
            bits + 75.0 + (act as f64) * 5.8 + (last_nz as f64) * 0.15
        }
        comb(&self.g, &other.g)
            + comb(&self.r, &other.r)
            + comb(&self.b, &other.b)
            + comb(&self.a, &other.a)
            + comb(&self.d, &other.d)
    }
}

#[allow(clippy::too_many_arguments)]
fn write_image_stream(
    writer: &mut BitWriter,
    pixels: &[u32],
    width: usize,
    level: u8,
    allow_cache: bool,
    allow_meta: bool,
    est_lit_half_bits: u32,
    sc: &mut HuffmanScratch,
) {
    let raw = find_raw_tokens(pixels, width, level, est_lit_half_bits);
    let cache_bits: u8 = if !allow_cache || level == 0 || pixels.len() < 16 {
        0
    } else if level >= 3 && pixels.len() >= 1024 {
        let mut best_cb = 0u8;
        let mut best_cost = eval_cache_bits_cost(&raw, pixels, 0);
        for cb in [4u8, 5, 6, 7, 8, 9, 10] {
            let penalty = f64::from(1u32 << cb) * if cb <= 9 { 1.5 } else { 1.0 };
            let c = eval_cache_bits_cost(&raw, pixels, cb) + penalty;
            if c < best_cost {
                best_cost = c;
                best_cb = cb;
            }
        }
        best_cb
    } else {
        6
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
    let tokens = materialize_tokens(&raw, pixels, cache_bits);

    let do_meta = allow_meta && level >= 3 && pixels.len() >= 16_384 && tokens.len() >= 2_048;
    if do_meta {
        let hbits = if pixels.len() >= 262_144 { 6u8 } else { 5u8 };
        let height = pixels.len() / width;
        let ew = subsampled_size(width, hbits);
        let eh = subsampled_size(height, hbits);
        let num_tiles = ew * eh;

        let mut tile_hists: Vec<ClusterHist> =
            (0..num_tiles).map(|_| ClusterHist::new(g_len)).collect();
        let mut x = 0usize;
        let mut y = 0usize;
        for &(tok, px_len) in &tokens {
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
                    h.g[NUM_LITERAL_CODES + len_sym] += 1;
                    h.d[dist_sym] += 1;
                }
                EncodedToken::Cache(ch) => {
                    h.g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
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

        // Fast Pass 1: merge neighboring tiles cleanly to reduce cluster count <= 64.
        let mut cluster_of = vec![0usize; num_tiles];
        let mut clusters: Vec<ClusterHist> = Vec::with_capacity(64);
        let mut prev_c = 0usize;
        for tid in 0..num_tiles {
            let th = &tile_hists[tid];
            if clusters.is_empty() {
                clusters.push(th.clone());
                cluster_of[tid] = 0;
                prev_c = 0;
            } else {
                let mut best_c = prev_c;
                let mut best_delta =
                    clusters[prev_c].combined_cost(th) - (clusters[prev_c].cost + th.cost);
                if tid >= ew {
                    let top_c = cluster_of[tid - ew];
                    if top_c != prev_c {
                        let d =
                            clusters[top_c].combined_cost(th) - (clusters[top_c].cost + th.cost);
                        if d < best_delta {
                            best_delta = d;
                            best_c = top_c;
                        }
                    }
                }
                if best_delta < 40.0 || clusters.len() >= 64 {
                    clusters[best_c].add_other(th);
                    cluster_of[tid] = best_c;
                    prev_c = best_c;
                } else {
                    let nc = clusters.len();
                    clusters.push(th.clone());
                    cluster_of[tid] = nc;
                    prev_c = nc;
                }
            }
        }

        // Fast Pass 2: greedily merge lowest-penalty pair down to <= 24 clusters while merging reduces bit cost.
        let mut alive = vec![true; clusters.len()];
        let mut active_cnt = clusters.len();
        let mut parent: Vec<usize> = (0..clusters.len()).collect();
        while active_cnt > 1 {
            let mut best_pair = None;
            let mut best_delta = f64::INFINITY;
            for i in 0..clusters.len() {
                if !alive[i] {
                    continue;
                }
                for j in (i + 1)..clusters.len() {
                    if !alive[j] {
                        continue;
                    }
                    let delta = clusters[i].combined_cost(&clusters[j])
                        - (clusters[i].cost + clusters[j].cost);
                    if delta < best_delta {
                        best_delta = delta;
                        best_pair = Some((i, j));
                    }
                }
            }
            let Some((i, j)) = best_pair else {
                break;
            };
            if active_cnt <= 28 && best_delta > 16.0 {
                break;
            }
            let c_j = clusters[j].clone();
            clusters[i].add_other(&c_j);
            alive[j] = false;
            parent[j] = i;
            active_cnt -= 1;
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

        if num_groups > 1 {
            writer.write_bits(1, 1); // meta prefix present
            writer.write_bits(u32::from(hbits - 2), 3);
            let mut entropy_img = Vec::with_capacity(num_tiles);
            for &c in &cluster_of {
                let gid = resolve(c) as u32;
                entropy_img.push(ARGB_BLACK | (gid << 8));
            }
            write_image_stream(writer, &entropy_img, ew, 2, false, false, 12, sc);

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

            for h in &final_clusters {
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
                let tid = (px_y >> hbits) * ew + (px_x >> hbits);
                let gid = resolve(cluster_of[tid]);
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
                        let (gc, gl) = all_g[g_base + NUM_LITERAL_CODES + len_sym];
                        writer.write_bits(gc, gl);
                        writer.write_bits(len_ex, len_eb);
                        let (dc, dl) = all_d[d_base + dist_sym];
                        writer.write_bits(dc, dl);
                        writer.write_bits(dist_ex, dist_eb);
                    }
                    EncodedToken::Cache(ch) => {
                        let (gc, gl) = all_g[g_base + NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch];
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
                green_freqs[NUM_LITERAL_CODES + len_sym] += 1;
                dist_freqs[dist_sym] += 1;
            }
            EncodedToken::Cache(ch) => {
                green_freqs[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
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
                let (gc, gl) = g_codes[NUM_LITERAL_CODES + len_sym];
                writer.write_bits(gc, gl);
                writer.write_bits(len_ex, len_eb);
                let (dc, dl) = d_codes[dist_sym];
                writer.write_bits(dc, dl);
                writer.write_bits(dist_ex, dist_eb);
            }
            EncodedToken::Cache(ch) => {
                let (gc, gl) = g_codes[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch];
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
    let candidates: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];

    for ty in 0..gh {
        let y0 = (ty * tile_size).max(1);
        let y1 = ((ty + 1) * tile_size).min(height);
        for tx in 0..gw {
            let x0 = (tx * tile_size).max(1);
            let x1 = ((tx + 1) * tile_size).min(width);
            let mut best_mode = 1u8;
            let mut best_score = u64::MAX;

            if y0 < y1 && x0 < x1 {
                for &mode in candidates {
                    let mut score = 0u64;
                    match mode {
                        0 => {
                            for y in y0..y1 {
                                let row = y * width;
                                for &px in &pixels[row + x0..row + x1] {
                                    score += argb_l1_abs(sub_pixels(px, ARGB_BLACK));
                                }
                            }
                        }
                        1 => {
                            for y in y0..y1 {
                                let row = y * width;
                                for x in x0..x1 {
                                    score += argb_l1_abs(sub_pixels(
                                        pixels[row + x],
                                        pixels[row + x - 1],
                                    ));
                                }
                            }
                        }
                        2 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    score +=
                                        argb_l1_abs(sub_pixels(pixels[row + x], pixels[prev + x]));
                                }
                            }
                        }
                        3 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    score += argb_l1_abs(sub_pixels(
                                        pixels[row + x],
                                        pixels[prev + x + 1],
                                    ));
                                }
                            }
                        }
                        4 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    score += argb_l1_abs(sub_pixels(
                                        pixels[row + x],
                                        pixels[prev + x - 1],
                                    ));
                                }
                            }
                        }
                        5 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(
                                        average2(pixels[row + x - 1], pixels[prev + x + 1]),
                                        pixels[prev + x],
                                    );
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        6 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(pixels[row + x - 1], pixels[prev + x - 1]);
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        7 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(pixels[row + x - 1], pixels[prev + x]);
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        8 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(pixels[prev + x - 1], pixels[prev + x]);
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        9 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(pixels[prev + x], pixels[prev + x + 1]);
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        10 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = average2(
                                        average2(pixels[row + x - 1], pixels[prev + x - 1]),
                                        average2(pixels[prev + x], pixels[prev + x + 1]),
                                    );
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        11 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = select_predictor(
                                        pixels[row + x - 1],
                                        pixels[prev + x],
                                        pixels[prev + x - 1],
                                    );
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        12 => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = clamp_add_subtract_full(
                                        pixels[row + x - 1],
                                        pixels[prev + x],
                                        pixels[prev + x - 1],
                                    );
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                        _ => {
                            for y in y0..y1 {
                                let row = y * width;
                                let prev = (y - 1) * width;
                                for x in x0..x1 {
                                    let p = clamp_add_subtract_half(
                                        average2(pixels[row + x - 1], pixels[prev + x]),
                                        pixels[prev + x - 1],
                                    );
                                    score += argb_l1_abs(sub_pixels(pixels[row + x], p));
                                }
                            }
                        }
                    }
                    if score < best_score {
                        best_score = score;
                        best_mode = mode;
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
            for delta in [-4i32, -2, -1, 0, 1, 2, 4] {
                let cand = (i32::from(best_g_to_r) + delta).clamp(-128, 127) as i8;
                let mut err = 0u64;
                for y in (y0..y1).step_by(2) {
                    let row = y * width;
                    for &px in pixels[row + x0..row + x1].iter().step_by(2) {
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
            for dg in [-4i32, 0, 4] {
                let cgb = (i32::from(best_g_to_b) + dg).clamp(-128, 127) as i8;
                for dr in [-4i32, 0, 4] {
                    let crb = (i32::from(best_r_to_b) + dr).clamp(-128, 127) as i8;
                    let mut err = 0u64;
                    for y in (y0..y1).step_by(2) {
                        let row = y * width;
                        for &px in pixels[row + x0..row + x1].iter().step_by(2) {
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
                for &px in &pixels[row + x0..row + x1] {
                    let r = ((px >> 16) & 0xFF) as i32;
                    let g = ((px >> 8) & 0xFF) as u8 as i8;
                    let b = (px & 0xFF) as i32;
                    let rn = ((r - color_transform_delta(cur_gr, g)) & 0xFF) as u8 as i8;
                    let bn = ((b
                        - color_transform_delta(cur_gb, g)
                        - color_transform_delta(cur_rb, (r as u8) as i8))
                        & 0xFF) as u8 as i8;
                    tile_after += u64::from(rn.unsigned_abs()) + u64::from(bn.unsigned_abs());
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

    // Only commit CrossColor if it significantly reduces R/B L1 residual after paying grid cost.
    if after_err + (after_err / 16) + (gw * gh * 24) as u64 >= before_err {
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
fn sample_est_lit_half_bits(pixels: &[u32]) -> u32 {
    if pixels.is_empty() {
        return 24;
    }
    let step = (pixels.len() / 16_384).max(1);
    let mut gh = [0u32; 256];
    let mut rh = [0u32; 256];
    let mut bh = [0u32; 256];
    let mut ah = [0u32; 256];
    let mut samples = 0usize;
    for &px in pixels.iter().step_by(step) {
        ah[((px >> 24) & 0xFF) as usize] += 1;
        rh[((px >> 16) & 0xFF) as usize] += 1;
        gh[((px >> 8) & 0xFF) as usize] += 1;
        bh[(px & 0xFF) as usize] += 1;
        samples += 1;
    }
    let nf = samples as f64;
    let log_n = nf.log2();
    let mut bits_per_px = 0.0f64;
    for hist in [&gh, &rh, &bh, &ah] {
        for &c in hist {
            if c > 0 {
                let cf = f64::from(c);
                bits_per_px += (cf / nf) * (log_n - cf.log2());
            }
        }
    }
    ((bits_per_px * 2.0).round() as u32).clamp(4, 56)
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

fn encode_vp8l_raw_into(
    writer: &mut BitWriter,
    argb: &[u32],
    w: usize,
    h: usize,
    config: Vp8lEncodeConfig,
) {
    let mut sc = HuffmanScratch::new();
    let pal_tab = if config.level >= 1 {
        try_build_palette(argb).filter(|p| {
            if p.palette.len() <= 16 {
                return true;
            }
            if w * h < p.palette.len() * 3 {
                return false;
            }
            if p.palette.len() > 64 && w >= 4 && argb.len() >= 256 {
                let step = (argb.len() / 4096).max(1);
                let mut delta_l1 = 0u64;
                let mut samples = 0usize;
                let mut i = 1usize;
                while i < argb.len() {
                    let cur = argb[i];
                    let prev = argb[i - 1];
                    delta_l1 += argb_l1_abs(sub_pixels(cur, prev));
                    samples += 1;
                    i += step;
                }
                if samples > 0 && delta_l1 < (samples as u64) * 24 {
                    return false;
                }
            }
            true
        })
    } else {
        None
    };

    if let Some(pt) = pal_tab {
        let pal = &pt.palette;
        let width_bits = if pal.len() <= 2 {
            3u8
        } else if pal.len() <= 4 {
            2
        } else {
            u8::from(pal.len() <= 16)
        };
        let mut pal_deltas = Vec::with_capacity(pal.len());
        pal_deltas.push(pal[0]);
        for i in 1..pal.len() {
            pal_deltas.push(sub_pixels(pal[i], pal[i - 1]));
        }

        writer.write_bits(1, 1); // transform present
        writer.write_bits(3, 2); // ColorIndexing
        writer.write_bits((pal.len() - 1) as u32, 8);
        write_image_stream(writer, &pal_deltas, pal.len(), 2, false, false, 32, &mut sc);

        let (packed, packed_w) = if width_bits == 0 {
            let mut indices = Vec::with_capacity(argb.len());
            for &px in argb {
                indices.push(ARGB_BLACK | (pt.lookup(px) << 8));
            }
            (indices, w)
        } else {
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
            (packed, pw)
        };

        let est_lit_half_bits = sample_est_lit_half_bits(&packed);
        writer.write_bits(0, 1); // end of transforms
        write_image_stream(
            writer,
            &packed,
            packed_w,
            config.level,
            true,
            true,
            est_lit_half_bits,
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
        let size_bits = if w * h >= 65_536 { 5u8 } else { 4u8 };
        let (res, gw, grid) = apply_forward_predictor(&work, w, h, size_bits);
        work = res;
        writer.write_bits(1, 1);
        writer.write_bits(0, 2); // Predictor
        writer.write_bits(u32::from(size_bits - 2), 3);
        write_image_stream(writer, &grid, gw, 2, false, false, 12, &mut sc);

        if config.level >= 4 && w >= 16 && h >= 16 {
            let cc_bits = if w * h >= 262_144 { 6u8 } else { 5u8 };
            if let Some((cc_gw, cc_grid)) = try_apply_forward_cross_color(&mut work, w, h, cc_bits)
            {
                writer.write_bits(1, 1);
                writer.write_bits(1, 2); // CrossColor
                writer.write_bits(u32::from(cc_bits - 2), 3);
                write_image_stream(writer, &cc_grid, cc_gw, 2, false, false, 24, &mut sc);
            }
        }
    }

    let est_lit_half_bits = sample_est_lit_half_bits(&work);
    writer.write_bits(0, 1); // no more transforms
    write_image_stream(
        writer,
        &work,
        w,
        config.level,
        true,
        true,
        est_lit_half_bits,
        &mut sc,
    );
}
