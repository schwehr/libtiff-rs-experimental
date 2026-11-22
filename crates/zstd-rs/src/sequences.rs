// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Zstandard sequence encoding/decoding, LL/OF/ML baseline tables, and repcode tracking.

use std::sync::OnceLock;

use crate::error::Error;
use crate::fse::{BitReaderRev, FseCTable, FseTable, normalize_counts_into, write_ncount_header};

/// Maximum literal length symbol code (`0..=35`).
pub const LL_MAX_CODE: usize = 35;
/// Maximum offset symbol code (`0..=31`).
pub const OF_MAX_CODE: usize = 31;
/// Maximum match length symbol code (`0..=52`).
pub const ML_MAX_CODE: usize = 52;

/// Maximum FSE `tableLog` for literal lengths and match lengths (`9`).
pub const LL_ML_MAX_TABLELOG: u8 = 9;
/// Maximum FSE `tableLog` for offsets (`8`).
pub const OF_MAX_TABLELOG: u8 = 8;

/// Initial frame repeat offsets `[1, 4, 8]`.
pub const INITIAL_REPCODES: [u32; 3] = [1, 4, 8];

/// A single decoded or encoded Zstandard sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sequence {
    /// Number of literal bytes to copy before the match.
    pub lit_length: u32,
    /// Number of bytes to copy from history (`>= 3`).
    pub match_length: u32,
    /// Actual match offset (`>= 1`).
    pub offset: u32,
}

/// Sequence symbol distribution mode (RFC 8878 Section 3.1.1.3.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqMode {
    /// RFC 8878 predefined default distribution (`0`).
    Predefined,
    /// Single constant symbol (`1`).
    Rle,
    /// Custom FSE distribution (`2`).
    FseCompressed,
    /// Reuse table from previous block or dictionary (`3`).
    Repeat,
}

impl SeqMode {
    #[inline]
    fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Predefined,
            1 => Self::Rle,
            2 => Self::FseCompressed,
            _ => Self::Repeat,
        }
    }
}

/// Predefined Literal Length normalized distribution (`tableLog = 6`, 36 symbols).
pub const PREDEFINED_LL_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

/// Predefined Match Length normalized distribution (`tableLog = 6`, 53 symbols).
pub const PREDEFINED_ML_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

/// Predefined Offset normalized distribution (`tableLog = 5`, 29 symbols).
pub const PREDEFINED_OF_NORM: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

pub(crate) const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

pub(crate) const LL_EXTRA_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];

const LL_BASE_64: [u32; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const LL_EXTRA_64: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0,
];

pub(crate) const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];

pub(crate) const ML_EXTRA_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

const ML_BASE_64: [u32; 64] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const ML_EXTRA_64: [u8; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0,
];

#[inline]
pub(crate) fn predefined_ll_table_ref() -> &'static FseTable {
    static TABLE: OnceLock<FseTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        FseTable::from_normalized(&PREDEFINED_LL_NORM, 6).expect("valid predefined LL table")
    })
}

#[inline]
pub(crate) fn predefined_ml_table_ref() -> &'static FseTable {
    static TABLE: OnceLock<FseTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        FseTable::from_normalized(&PREDEFINED_ML_NORM, 6).expect("valid predefined ML table")
    })
}

#[inline]
pub(crate) fn predefined_of_table_ref() -> &'static FseTable {
    static TABLE: OnceLock<FseTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        FseTable::from_normalized(&PREDEFINED_OF_NORM, 5).expect("valid predefined OF table")
    })
}

/// Returns the predefined Literal Length FSE decoding table.
#[must_use]
pub fn predefined_ll_table() -> FseTable {
    predefined_ll_table_ref().clone()
}

/// Returns the predefined Match Length FSE decoding table.
#[must_use]
pub fn predefined_ml_table() -> FseTable {
    predefined_ml_table_ref().clone()
}

/// Returns the predefined Offset FSE decoding table.
#[must_use]
pub fn predefined_of_table() -> FseTable {
    predefined_of_table_ref().clone()
}

const LL_CODE_TABLE: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0usize;
    while i < 16 {
        t[i] = i as u8;
        i += 1;
    }
    while i < 64 {
        let off = i - 16;
        t[i] = if off < 8 {
            16 + (off >> 1) as u8
        } else if off < 16 {
            20 + ((off - 8) >> 2) as u8
        } else if off < 32 {
            22 + ((off - 16) >> 3) as u8
        } else {
            24
        };
        i += 1;
    }
    t
};

const ML_CODE_TABLE: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0usize;
    while i < 32 {
        t[i] = i as u8;
        i += 1;
    }
    while i < 128 {
        let off = i - 32;
        t[i] = if off < 8 {
            32 + (off >> 1) as u8
        } else if off < 16 {
            36 + ((off - 8) >> 2) as u8
        } else if off < 32 {
            38 + ((off - 16) >> 3) as u8
        } else if off < 64 {
            40 + ((off - 32) >> 4) as u8
        } else {
            42
        };
        i += 1;
    }
    t
};

/// Maps a literal length value (`0..=131071`) to `(ll_code, extra_bits_val, nb_extra_bits)`.
#[allow(clippy::inline_always)]
#[inline(always)]
#[must_use]
pub fn encode_ll(ll: u32) -> (u8, u32, u8) {
    if ll < 64 {
        let idx = usize::from(LL_CODE_TABLE[ll as usize]);
        return (idx as u8, ll - LL_BASE[idx], LL_EXTRA_BITS[idx]);
    }
    let hb = ll.ilog2();
    let idx = (19 + hb as usize).min(LL_MAX_CODE);
    (idx as u8, ll - LL_BASE[idx], LL_EXTRA_BITS[idx])
}

/// Maps a match length value (`>= 3`, clamped safely if `< 3`) to `(ml_code, extra_bits_val, nb_extra_bits)`.
#[allow(clippy::inline_always)]
#[inline(always)]
#[must_use]
pub fn encode_ml(ml: u32) -> (u8, u32, u8) {
    let ml = ml.max(3);
    let adj = ml - 3;
    if adj < 128 {
        let idx = usize::from(ML_CODE_TABLE[adj as usize]);
        return (idx as u8, ml - ML_BASE[idx], ML_EXTRA_BITS[idx]);
    }
    let hb = adj.ilog2();
    let idx = (36 + hb as usize).min(ML_MAX_CODE);
    (idx as u8, ml - ML_BASE[idx], ML_EXTRA_BITS[idx])
}

/// Maps an `offset_value` (`>= 1`, clamped safely if `0`) to `(of_code, extra_bits_val, nb_extra_bits)`.
#[allow(clippy::inline_always)]
#[inline(always)]
#[must_use]
pub fn encode_offset_value(offset_value: u32) -> (u8, u32, u8) {
    let hb = (offset_value | 1).ilog2() as u8;
    let base = 1u32 << hb;
    (hb, offset_value.saturating_sub(base), hb)
}

/// Resolves a raw `offset_value` (`>= 1`) against `rep` and updates `rep` in place.
#[inline]
pub fn resolve_offset(
    offset_value: u32,
    lit_length: u32,
    rep: &mut [u32; 3],
) -> Result<u32, Error> {
    if offset_value > 3 {
        let offset = offset_value - 3;
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = offset;
        return Ok(offset);
    }
    let offset = if lit_length > 0 {
        match offset_value {
            1 => rep[0],
            2 => {
                rep.swap(1, 0);
                rep[0]
            }
            _ => {
                let off = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off;
                off
            }
        }
    } else {
        match offset_value {
            1 => {
                rep.swap(1, 0);
                rep[0]
            }
            2 => {
                let off = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off;
                off
            }
            _ => {
                let off = rep[0].saturating_sub(1);
                if off == 0 {
                    return Err(Error::Corruption("repeat offset underflow to zero"));
                }
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off;
                off
            }
        }
    };
    Ok(offset)
}

/// Encodes `offset` using `rep` if a repeat match applies, updating `rep` in place, and returns
/// `offset_value` (`1..=3` for repeat codes, `offset + 3` otherwise).
#[inline(always)]
pub fn encode_offset_with_rep(offset: u32, lit_length: u32, rep: &mut [u32; 3]) -> u32 {
    let r0 = rep[0];
    let r1 = rep[1];
    let r2 = rep[2];
    let c0 = if lit_length > 0 { r0 } else { r1 };
    let c1 = if lit_length > 0 { r1 } else { r2 };
    let c2 = if lit_length > 0 {
        r2
    } else {
        r0.saturating_sub(1)
    };
    if offset != c0 && offset != c1 && (offset != c2 || (lit_length == 0 && offset == 0)) {
        rep[2] = r1;
        rep[1] = r0;
        rep[0] = offset;
        return offset.saturating_add(3);
    }
    if offset == c0 {
        if lit_length == 0 {
            rep[1] = r0;
            rep[0] = r1;
        }
        return 1;
    }
    if offset == c1 {
        if lit_length > 0 {
            rep[1] = r0;
            rep[0] = r1;
        } else {
            rep[2] = r1;
            rep[1] = r0;
            rep[0] = r2;
        }
        return 2;
    }
    rep[2] = r1;
    rep[1] = r0;
    rep[0] = offset;
    3
}

/// Persistent sequence FSE decoding tables across blocks within a frame.
#[derive(Debug, Clone, Default)]
pub struct SequenceTables {
    /// Literal length FSE table.
    pub ll: Option<FseTable>,
    /// Offset FSE table.
    pub of: Option<FseTable>,
    /// Match length FSE table.
    pub ml: Option<FseTable>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeqTableKind {
    Ll,
    Of,
    Ml,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SeqSymbol {
    /// Packed `next_base` (`0..9`), `nb_bits` (`9..13`), `nb_extra` (`13..18`), `fse_mask` (`23..32`).
    pub(crate) meta: u32,
    pub(crate) base_val: u32,
}

impl SeqSymbol {
    #[inline]
    fn from_entry(entry: crate::fse::FseEntry, kind: SeqTableKind) -> Self {
        let code = usize::from(entry.symbol);
        let (nb_extra, base_val) = match kind {
            SeqTableKind::Ll => {
                let c = code & 63;
                (LL_EXTRA_64[c], LL_BASE_64[c])
            }
            SeqTableKind::Of => (entry.symbol, 1u32 << (code & 31)),
            SeqTableKind::Ml => {
                let c = code & 63;
                (ML_EXTRA_64[c], ML_BASE_64[c])
            }
        };
        let nb = u32::from(entry.nb_bits).min(9);
        let mask = (1u32 << nb) - 1;
        let meta = (u32::from(entry.next_base) & 511)
            | (nb << 9)
            | ((u32::from(nb_extra) & 31) << 13)
            | (mask << 23);
        Self { meta, base_val }
    }

    #[inline]
    fn next_base(self) -> usize {
        (self.meta & 511) as usize
    }

    #[inline]
    fn nb_bits_u8(self) -> u8 {
        ((self.meta >> 9) & 15) as u8
    }

    #[inline]
    fn nb_extra(self) -> u8 {
        ((self.meta >> 13) & 31) as u8
    }
}

#[derive(Debug, Clone)]
struct SeqFastTable {
    table_log: u8,
    entries: Box<[SeqSymbol; 512]>,
}

impl SeqFastTable {
    fn empty() -> Self {
        Self {
            table_log: 0,
            entries: Box::new([SeqSymbol::default(); 512]),
        }
    }

    fn from_fse(table: &FseTable, kind: SeqTableKind) -> Self {
        let mut out = Self::empty();
        fill_slice_from_fse(&mut out.entries, table, kind);
        out.table_log = table.table_log();
        out
    }
}

#[inline]
fn fill_slice_from_fse(dst: &mut [SeqSymbol; 512], table: &FseTable, kind: SeqTableKind) {
    let src = table.entries();
    let tsize = src.len().clamp(1, 512);
    for (d, &e) in dst[..tsize].iter_mut().zip(src.iter()) {
        *d = SeqSymbol::from_entry(e, kind);
    }
}

fn fill_slice_from_normalized(
    dst: &mut [SeqSymbol; 512],
    norm: &[i16],
    table_log: u8,
    kind: SeqTableKind,
) -> Result<(), Error> {
    match kind {
        SeqTableKind::Ll => fill_slice_from_normalized_kind::<0>(dst, norm, table_log),
        SeqTableKind::Of => fill_slice_from_normalized_kind::<1>(dst, norm, table_log),
        SeqTableKind::Ml => fill_slice_from_normalized_kind::<2>(dst, norm, table_log),
    }
}

const fn make_kind_packed_64<const KIND: u8>() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut c = 0usize;
    while c < 64 {
        let (nb_extra, base_val) = if KIND == 0 {
            (LL_EXTRA_64[c], LL_BASE_64[c])
        } else if KIND == 1 {
            (c as u8, 1u32 << (c & 31))
        } else {
            (ML_EXTRA_64[c], ML_BASE_64[c])
        };
        let meta_fixed = (nb_extra as u64 & 31) << 13;
        out[c] = meta_fixed | ((base_val as u64) << 32);
        c += 1;
    }
    out
}

fn fill_slice_from_normalized_kind<const KIND: u8>(
    dst: &mut [SeqSymbol; 512],
    norm: &[i16],
    table_log: u8,
) -> Result<(), Error> {
    if !(5..=9).contains(&table_log) {
        return Err(Error::Corruption("FSE tableLog out of bounds"));
    }
    let packed_tbl: [u64; 64] = match KIND {
        0 => const { make_kind_packed_64::<0>() },
        1 => const { make_kind_packed_64::<1>() },
        _ => const { make_kind_packed_64::<2>() },
    };
    let table_size = 1usize << table_log;
    let mut syms = [0u8; 512];
    let mut next_state = [0u16; 64];
    let mut high_threshold = table_size;

    for (sym_idx, &c) in norm.iter().enumerate() {
        if c == -1 {
            high_threshold -= 1;
            syms[high_threshold] = sym_idx as u8;
            next_state[sym_idx] = 1;
        } else if c > 0 {
            next_state[sym_idx] = c as u16;
        } else if c < -1 {
            return Err(Error::Corruption("invalid negative FSE normalized count"));
        }
    }

    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mask = table_size - 1;
    let mut pos = 0usize;
    if high_threshold == table_size {
        for (sym_idx, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            for _ in 0..c {
                syms[pos] = sym_idx as u8;
                pos = (pos + step) & mask;
            }
        }
    } else {
        for (sym_idx, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            for _ in 0..c {
                syms[pos] = sym_idx as u8;
                pos = (pos + step) & mask;
                while pos >= high_threshold {
                    pos = (pos + step) & mask;
                }
            }
        }
    }

    for (d, &sym) in dst[..table_size].iter_mut().zip(&syms[..table_size]) {
        let code = usize::from(sym) & 63;
        let ns = next_state[code];
        next_state[code] = ns + 1;
        let high_bit = 15 - (ns.leading_zeros() as u32);
        let nb_bits = u32::from(table_log) - high_bit;
        let next_base = ((u32::from(ns) << nb_bits) - (table_size as u32)) & 511;
        let fmask = (1u32 << (nb_bits & 15)) - 1;
        let p = packed_tbl[code];
        let meta = next_base | ((nb_bits & 15) << 9) | (p as u32) | (fmask << 23);
        let base_val = (p >> 32) as u32;
        *d = SeqSymbol { meta, base_val };
    }
    Ok(())
}

fn predefined_ll_seq_ref() -> &'static SeqFastTable {
    static TABLE: OnceLock<SeqFastTable> = OnceLock::new();
    TABLE.get_or_init(|| SeqFastTable::from_fse(predefined_ll_table_ref(), SeqTableKind::Ll))
}

fn predefined_of_seq_ref() -> &'static SeqFastTable {
    static TABLE: OnceLock<SeqFastTable> = OnceLock::new();
    TABLE.get_or_init(|| SeqFastTable::from_fse(predefined_of_table_ref(), SeqTableKind::Of))
}

fn predefined_ml_seq_ref() -> &'static SeqFastTable {
    static TABLE: OnceLock<SeqFastTable> = OnceLock::new();
    TABLE.get_or_init(|| SeqFastTable::from_fse(predefined_ml_table_ref(), SeqTableKind::Ml))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotContents {
    Empty,
    Predef,
    Custom,
}

/// Allocation-free sequence decoding table holder across blocks in a frame.
#[derive(Debug, Clone)]
pub(crate) struct FastSeqTables {
    ll_contents: SlotContents,
    of_contents: SlotContents,
    ml_contents: SlotContents,
    ll_valid: bool,
    of_valid: bool,
    ml_valid: bool,
    ll_tlog: u8,
    of_tlog: u8,
    ml_tlog: u8,
    table: Box<[SeqSymbol; 1536]>,
    fse_scratch: FseTable,
}

impl FastSeqTables {
    pub(crate) fn new() -> Self {
        Self {
            ll_contents: SlotContents::Empty,
            of_contents: SlotContents::Empty,
            ml_contents: SlotContents::Empty,
            ll_valid: false,
            of_valid: false,
            ml_valid: false,
            ll_tlog: 0,
            of_tlog: 0,
            ml_tlog: 0,
            table: Box::new([SeqSymbol::default(); 1536]),
            fse_scratch: FseTable::empty(),
        }
    }

    pub(crate) fn reset(&mut self, dict_tables: Option<&SequenceTables>) {
        self.ll_valid = false;
        self.of_valid = false;
        self.ml_valid = false;
        if let Some(dt) = dict_tables {
            if let Some(t) = &dt.ll {
                let slice: &mut [SeqSymbol; 512] = (&mut self.table[0..512]).try_into().unwrap();
                fill_slice_from_fse(slice, t, SeqTableKind::Ll);
                self.ll_contents = SlotContents::Custom;
                self.ll_tlog = t.table_log();
                self.ll_valid = true;
            }
            if let Some(t) = &dt.of {
                let slice: &mut [SeqSymbol; 512] = (&mut self.table[512..1024]).try_into().unwrap();
                fill_slice_from_fse(slice, t, SeqTableKind::Of);
                self.of_contents = SlotContents::Custom;
                self.of_tlog = t.table_log();
                self.of_valid = true;
            }
            if let Some(t) = &dt.ml {
                let slice: &mut [SeqSymbol; 512] =
                    (&mut self.table[1024..1536]).try_into().unwrap();
                fill_slice_from_fse(slice, t, SeqTableKind::Ml);
                self.ml_contents = SlotContents::Custom;
                self.ml_tlog = t.table_log();
                self.ml_valid = true;
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn update_fast_slot(
    src: &[u8],
    pos: &mut usize,
    mode: SeqMode,
    kind: SeqTableKind,
    max_sym: usize,
    max_tlog: u8,
    predef: fn() -> &'static SeqFastTable,
    slot_slice: &mut [SeqSymbol; 512],
    contents: &mut SlotContents,
    valid: &mut bool,
    tlog: &mut u8,
    fse_scratch: &mut FseTable,
) -> Result<u8, Error> {
    match mode {
        SeqMode::Repeat => {
            if *valid {
                Ok(*tlog)
            } else {
                Err(Error::Corruption(
                    "repeat FSE sequence mode with no previous table",
                ))
            }
        }
        SeqMode::Predefined => {
            let p = predef();
            if *contents != SlotContents::Predef {
                let n = 1usize << p.table_log;
                slot_slice[..n].copy_from_slice(&p.entries[..n]);
                *contents = SlotContents::Predef;
            }
            *tlog = p.table_log;
            *valid = true;
            Ok(*tlog)
        }
        SeqMode::Rle => {
            let &sym = src.get(*pos).ok_or(Error::UnexpectedEof)?;
            *pos += 1;
            if usize::from(sym) > max_sym {
                return Err(Error::Corruption("RLE sequence symbol exceeds max code"));
            }
            let entry = SeqSymbol::from_entry(
                crate::fse::FseEntry {
                    next_base: 0,
                    symbol: sym,
                    nb_bits: 0,
                },
                kind,
            );
            slot_slice[0] = entry;
            *contents = SlotContents::Custom;
            *tlog = 0;
            *valid = true;
            Ok(0)
        }
        SeqMode::FseCompressed => {
            let mut norm = [0i16; 64];
            let (used, norm_len, table_log) =
                crate::fse::decode_ncount_into(&src[*pos..], max_sym, max_tlog, &mut norm)?;
            *pos += used;
            fill_slice_from_normalized(slot_slice, &norm[..norm_len], table_log, kind)?;
            let _ = fse_scratch;
            *contents = SlotContents::Custom;
            *tlog = table_log;
            *valid = true;
            Ok(*tlog)
        }
    }
}

#[inline]
fn parse_nb_seq(src: &[u8]) -> Result<(usize, usize), Error> {
    if src.is_empty() {
        return Err(Error::UnexpectedEof);
    }
    let b0 = usize::from(src[0]);
    if b0 == 0 {
        if src.len() != 1 {
            return Err(Error::Corruption(
                "trailing bytes after zero-sequence header",
            ));
        }
        return Ok((0, 1));
    }
    if b0 < 128 {
        return Ok((b0, 1));
    }
    if b0 < 255 {
        let &b1 = src.get(1).ok_or(Error::UnexpectedEof)?;
        let n = ((b0 - 128) << 8) + usize::from(b1);
        if n == 0 && src.len() != 2 {
            return Err(Error::Corruption(
                "trailing bytes after zero-sequence header",
            ));
        }
        return Ok((n, 2));
    }
    if src.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let lo = u16::from_le_bytes([src[1], src[2]]);
    Ok((usize::from(lo) + 0x7F00, 3))
}

fn read_seq_table_slot<'a>(
    src: &[u8],
    pos: &mut usize,
    mode: SeqMode,
    max_sym: usize,
    max_tlog: u8,
    predefined: fn() -> FseTable,
    slot: &'a mut Option<FseTable>,
) -> Result<&'a FseTable, Error> {
    match mode {
        SeqMode::Predefined => {
            *slot = Some(predefined());
            Ok(slot.as_ref().expect("just set"))
        }
        SeqMode::Rle => {
            let &sym = src.get(*pos).ok_or(Error::UnexpectedEof)?;
            *pos += 1;
            if usize::from(sym) > max_sym {
                return Err(Error::Corruption("RLE sequence symbol exceeds max code"));
            }
            if let Some(t) = slot {
                t.set_rle(sym);
            } else {
                *slot = Some(FseTable::rle(sym));
            }
            Ok(slot.as_ref().expect("just set"))
        }
        SeqMode::FseCompressed => {
            let table = slot.get_or_insert_with(FseTable::empty);
            let used = table.decode_header_into(&src[*pos..], max_sym, max_tlog)?;
            *pos += used;
            Ok(&*table)
        }
        SeqMode::Repeat => slot.as_ref().ok_or(Error::Corruption(
            "repeat FSE sequence mode with no previous table",
        )),
    }
}

/// Decodes the `Sequences_Section` from `src` into `out_seqs`, updating `tables` and `rep`.
pub fn decode_sequences(
    src: &[u8],
    tables: &mut SequenceTables,
    rep: &mut [u32; 3],
    out_seqs: &mut Vec<Sequence>,
) -> Result<(), Error> {
    out_seqs.clear();
    let (nb_seq, mut pos) = parse_nb_seq(src)?;
    if nb_seq == 0 {
        return Ok(());
    }

    let &modes_byte = src.get(pos).ok_or(Error::UnexpectedEof)?;
    pos += 1;
    if (modes_byte & 0x03) != 0 {
        return Err(Error::Corruption(
            "reserved bits set in Symbol_Compression_Modes",
        ));
    }

    let ll_mode = SeqMode::from_bits(modes_byte >> 6);
    let of_mode = SeqMode::from_bits(modes_byte >> 4);
    let ml_mode = SeqMode::from_bits(modes_byte >> 2);

    let ll_table = read_seq_table_slot(
        src,
        &mut pos,
        ll_mode,
        LL_MAX_CODE,
        LL_ML_MAX_TABLELOG,
        predefined_ll_table,
        &mut tables.ll,
    )?;
    let of_table = read_seq_table_slot(
        src,
        &mut pos,
        of_mode,
        OF_MAX_CODE,
        OF_MAX_TABLELOG,
        predefined_of_table,
        &mut tables.of,
    )?;
    let ml_table = read_seq_table_slot(
        src,
        &mut pos,
        ml_mode,
        ML_MAX_CODE,
        LL_ML_MAX_TABLELOG,
        predefined_ml_table,
        &mut tables.ml,
    )?;

    let bitstream = &src[pos..];
    let mut reader = BitReaderRev::new(bitstream)?;

    let mut ll_state = reader.read_bits(ll_table.table_log())? as usize;
    let mut of_state = reader.read_bits(of_table.table_log())? as usize;
    let mut ml_state = reader.read_bits(ml_table.table_log())? as usize;

    let ll_entries = ll_table.entries();
    let of_entries = of_table.entries();
    let ml_entries = ml_table.entries();
    let ll_mask = ll_entries.len() - 1;
    let of_mask = of_entries.len() - 1;
    let ml_mask = ml_entries.len() - 1;

    out_seqs.reserve(nb_seq);
    for seq_idx in 0..nb_seq {
        let ll_entry = ll_entries[ll_state & ll_mask];
        let of_entry = of_entries[of_state & of_mask];
        let ml_entry = ml_entries[ml_state & ml_mask];

        let ll_code = usize::from(ll_entry.symbol);
        let of_code = of_entry.symbol;
        let ml_code = usize::from(ml_entry.symbol);
        let ml_eb = ML_EXTRA_BITS[ml_code];
        let ll_eb = LL_EXTRA_BITS[ll_code];

        let (of_extra, ml_extra, ll_extra) = if reader.ptr_ge_8() && of_code <= 24 {
            reader.reload_fast();
            let oe = reader.read_bits_unchecked(of_code);
            let me = reader.read_bits_unchecked(ml_eb);
            let le = reader.read_bits_unchecked(ll_eb);
            (oe, me, le)
        } else {
            let oe = reader.read_bits(of_code)?;
            let me = reader.read_bits(ml_eb)?;
            let le = reader.read_bits(ll_eb)?;
            (oe, me, le)
        };

        let offset_value = (1u32 << of_code).wrapping_add(of_extra);
        let match_length = ML_BASE[ml_code] + ml_extra;
        let lit_length = LL_BASE[ll_code] + ll_extra;

        let offset = resolve_offset(offset_value, lit_length, rep)?;
        out_seqs.push(Sequence {
            lit_length,
            match_length,
            offset,
        });

        if seq_idx + 1 < nb_seq {
            if reader.ptr_ge_8() {
                reader.reload_fast();
                ll_state = usize::from(ll_entry.next_base)
                    + (reader.read_bits_unchecked(ll_entry.nb_bits) as usize);
                ml_state = usize::from(ml_entry.next_base)
                    + (reader.read_bits_unchecked(ml_entry.nb_bits) as usize);
                of_state = usize::from(of_entry.next_base)
                    + (reader.read_bits_unchecked(of_entry.nb_bits) as usize);
            } else {
                ll_state = usize::from(ll_entry.next_base)
                    + (reader.read_bits(ll_entry.nb_bits)? as usize);
                ml_state = usize::from(ml_entry.next_base)
                    + (reader.read_bits(ml_entry.nb_bits)? as usize);
                of_state = usize::from(of_entry.next_base)
                    + (reader.read_bits(of_entry.nb_bits)? as usize);
            }
        }
    }

    if !reader.is_empty() {
        return Err(Error::Corruption(
            "trailing unread bits in sequences stream",
        ));
    }
    Ok(())
}

/// Output limit mode shared between `Vec<u8>` one-shot decoding and in-place slice decoding.
#[derive(Debug, Clone, Copy)]
pub(crate) enum OutputLimit {
    None,
    MaxOutput(usize),
    DstBuffer(usize),
}

#[inline]
pub(crate) fn check_output_limit(new_total: usize, limit: OutputLimit) -> Result<(), Error> {
    match limit {
        OutputLimit::None => Ok(()),
        OutputLimit::MaxOutput(lim) => {
            if new_total > lim {
                Err(Error::OutputLimitExceeded {
                    size: new_total as u64,
                    limit: lim,
                })
            } else {
                Ok(())
            }
        }
        OutputLimit::DstBuffer(cap) => {
            if new_total > cap {
                Err(Error::DstTooSmall {
                    needed: new_total,
                    available: cap,
                })
            } else {
                Ok(())
            }
        }
    }
}

#[cold]
#[inline(never)]
fn err_corrupt(msg: &'static str) -> Error {
    Error::Corruption(msg)
}

#[inline]
fn copy_overlap_doubling(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    let first = offset.min(ml);
    dst.copy_within(pos - offset..pos - offset + first, pos);
    let mut copied = first;
    while copied < ml {
        let chunk = copied.min(ml - copied);
        dst.copy_within(pos..pos + chunk, pos + copied);
        copied += chunk;
    }
}

#[inline(never)]
fn copy_overlap_16(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    let src = pos - offset;
    let mut k = 0usize;
    while k < ml {
        let chunk: [u8; 16] = dst[src + k..src + k + 16].try_into().unwrap();
        dst[pos + k..pos + k + 16].copy_from_slice(&chunk);
        k += 16;
    }
}

#[inline(never)]
fn copy_overlap_8(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    let src = pos - offset;
    let mut k = 0usize;
    while k < ml {
        let chunk: [u8; 8] = dst[src + k..src + k + 8].try_into().unwrap();
        dst[pos + k..pos + k + 8].copy_from_slice(&chunk);
        k += 8;
    }
}

/// Overlap-safe 8-byte wildcopy for `1 <= offset < 8` when `pos >= offset` and `pos + ml + 8 <= dst.len()`.
#[inline]
fn copy_overlap_lt8_wild(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    const DEC32_BACK: [usize; 8] = [0, 0, 0, 2, 0, 1, 2, 3];
    const DEC64_BACK: [usize; 8] = [0, 0, 0, 1, 0, 2, 4, 6];

    if offset == 1 {
        let b = dst[pos - 1];
        if ml <= 16 && pos + 16 <= dst.len() {
            dst[pos..pos + 16].copy_from_slice(&[b; 16]);
        } else {
            dst[pos..pos + ml].fill(b);
        }
        return;
    }

    for i in 0..4 {
        dst[pos + i] = dst[pos + i - offset];
    }
    if ml <= 4 {
        return;
    }
    let m1 = pos - DEC32_BACK[offset];
    let c4: [u8; 4] = dst[m1..m1 + 4].try_into().unwrap();
    dst[pos + 4..pos + 8].copy_from_slice(&c4);
    if ml <= 8 {
        return;
    }
    let m2 = pos - DEC64_BACK[offset];
    if ml <= 16 {
        let c8: [u8; 8] = dst[m2..m2 + 8].try_into().unwrap();
        dst[pos + 8..pos + 16].copy_from_slice(&c8);
        return;
    }
    let mut k = 8usize;
    while k < ml {
        let c8: [u8; 8] = dst[m2 + k - 8..m2 + k].try_into().unwrap();
        dst[pos + k..pos + k + 8].copy_from_slice(&c8);
        k += 8;
    }
}

#[inline]
pub(crate) fn copy_match_fast(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    if offset == 0 || offset > pos || pos + ml > dst.len() {
        return;
    }
    let src = pos - offset;
    let dst_len = dst.len();
    if offset >= 16 {
        if pos + ml + 16 <= dst_len {
            if ml <= 16 {
                let c0: [u8; 16] = dst[src..src + 16].try_into().unwrap();
                dst[pos..pos + 16].copy_from_slice(&c0);
            } else if ml <= 32 {
                let c0: [u8; 16] = dst[src..src + 16].try_into().unwrap();
                dst[pos..pos + 16].copy_from_slice(&c0);
                let c1: [u8; 16] = dst[src + 16..src + 32].try_into().unwrap();
                dst[pos + 16..pos + 32].copy_from_slice(&c1);
            } else if offset >= ml {
                dst.copy_within(src..src + ml, pos);
            } else {
                copy_overlap_16(dst, pos, offset, ml);
            }
        } else if offset >= ml {
            dst.copy_within(src..src + ml, pos);
        } else {
            copy_overlap_doubling(dst, pos, offset, ml);
        }
    } else if offset >= 8 {
        if pos + ml + 8 <= dst_len {
            if ml <= 8 {
                let c0: [u8; 8] = dst[src..src + 8].try_into().unwrap();
                dst[pos..pos + 8].copy_from_slice(&c0);
            } else if ml <= 16 {
                let c0: [u8; 8] = dst[src..src + 8].try_into().unwrap();
                dst[pos..pos + 8].copy_from_slice(&c0);
                let c1: [u8; 8] = dst[src + 8..src + 16].try_into().unwrap();
                dst[pos + 8..pos + 16].copy_from_slice(&c1);
            } else {
                copy_overlap_8(dst, pos, offset, ml);
            }
        } else if offset >= ml {
            dst.copy_within(src..src + ml, pos);
        } else {
            copy_overlap_doubling(dst, pos, offset, ml);
        }
    } else if pos + ml + 8 <= dst_len {
        copy_overlap_lt8_wild(dst, pos, offset, ml);
    } else if offset == 1 {
        let b = dst[src];
        dst[pos..pos + ml].fill(b);
    } else if offset >= ml {
        dst.copy_within(src..src + ml, pos);
    } else {
        copy_overlap_doubling(dst, pos, offset, ml);
    }
}

#[inline]
fn copy_from_dict_and_frame(
    dst: &mut [u8],
    frame_base: usize,
    pos: usize,
    dict_content: &[u8],
    offset: usize,
    ml: usize,
) {
    let in_frame = pos - frame_base;
    let dict_back = offset - in_frame;
    let dict_start = dict_content.len() - dict_back;
    let dict_take = ml.min(dict_back);
    dst[pos..pos + dict_take].copy_from_slice(&dict_content[dict_start..dict_start + dict_take]);
    let rest = ml - dict_take;
    if rest > 0 {
        for i in 0..rest {
            dst[pos + dict_take + i] = dst[frame_base + i];
        }
    }
}

struct FastCtx<'a> {
    bytes: &'a [u8],
    tbl: &'a [SeqSymbol; 1536],
}

struct FastLoopState {
    rem_seq: usize,
    out_p: usize,
    lit_cursor: usize,
    ll_state: usize,
    of_state: usize,
    ml_state: usize,
    bc: u64,
    bcons: u32,
    ptr: usize,
    window_usize: usize,
    rep: [u32; 3],
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_lt8_inline(dst: &mut [u8], new_out: usize, offset: usize, ml: usize) {
    let Some(ws) = dst.get_mut(new_out.wrapping_sub(8)..new_out + 32) else {
        return;
    };
    let w: &mut [u8; 40] = ws.try_into().unwrap();
    let o = offset & 7;
    if o == 1 {
        let p = u64::from(w[7])
            .wrapping_mul(0x0101_0101_0101_0101)
            .to_le_bytes();
        w[8..16].copy_from_slice(&p);
        if ml > 8 {
            w[16..24].copy_from_slice(&p);
            if ml > 16 {
                w[24..32].copy_from_slice(&p);
                if ml > 24 {
                    w[32..40].copy_from_slice(&p);
                }
            }
        }
        return;
    }
    if o == 0 {
        return;
    }
    let prev = u64::from_le_bytes(w[0..8].try_into().unwrap());
    let o_u32 = o as u32;
    let t = prev >> ((8 - o_u32) << 3);
    let mut q0 = t | (t << (o_u32 << 3));
    if o_u32 < 4 {
        q0 |= q0 << (o_u32 << 4);
    }
    let q0_bytes = q0.to_le_bytes();
    w[8..16].copy_from_slice(&q0_bytes);
    if ml > 8 {
        if o == 2 || o == 4 {
            w[16..24].copy_from_slice(&q0_bytes);
            if ml > 16 {
                w[24..32].copy_from_slice(&q0_bytes);
                if ml > 24 {
                    w[32..40].copy_from_slice(&q0_bytes);
                }
            }
            return;
        }
        const BACK_P: [u8; 8] = [8, 8, 8, 9, 8, 10, 12, 14];
        let p = usize::from(BACK_P[o]);
        let s1 = (16 - p) & 15;
        let c1: [u8; 8] = w[s1..][..8].try_into().unwrap();
        w[16..24].copy_from_slice(&c1);
        if ml > 16 {
            let s2 = (24 - p) & 31;
            let c2: [u8; 8] = w[s2..][..8].try_into().unwrap();
            w[24..32].copy_from_slice(&c2);
            if ml > 24 {
                let s3 = (32 - p) & 31;
                let c3: [u8; 8] = w[s3..][..8].try_into().unwrap();
                w[32..40].copy_from_slice(&c3);
            }
        }
    }
}

const PERIOD_LT32: [u8; 32] = [
    16, 16, 16, 18, 16, 20, 18, 21, 16, 18, 20, 22, 24, 26, 28, 30, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31,
];

#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_match_lt16<const ALLOW_GT32: bool>(
    w: &mut [u8],
    new_out: usize,
    offset: usize,
    ml_s: usize,
) {
    if offset >= 8 {
        let (past, cur) = w.split_at_mut(new_out);
        let c0: [u8; 8] = past[past.len() - offset..][..8].try_into().unwrap();
        cur[..8].copy_from_slice(&c0);
        if ml_s > 8 {
            let (p1, c1) = w.split_at_mut(new_out + 8);
            let b1: [u8; 8] = p1[p1.len() - offset..][..8].try_into().unwrap();
            c1[..8].copy_from_slice(&b1);
            if ml_s > 16 {
                let (p2, c2) = w.split_at_mut(new_out + 16);
                let b2: [u8; 8] = p2[p2.len() - offset..][..8].try_into().unwrap();
                c2[..8].copy_from_slice(&b2);
                if ml_s > 24 {
                    let (p3, c3) = w.split_at_mut(new_out + 24);
                    let b3: [u8; 8] = p3[p3.len() - offset..][..8].try_into().unwrap();
                    c3[..8].copy_from_slice(&b3);
                }
            }
        }
    } else {
        copy_lt8_inline(w, new_out, offset, ml_s.min(32));
    }
    if ALLOW_GT32 && ml_s > 32 {
        let period = usize::from(PERIOD_LT32[offset & 31]).max(16);
        let (past32, cur32) = w.split_at_mut(new_out + 32);
        let c32: [u8; 16] = past32[past32.len() - period..][..16].try_into().unwrap();
        cur32[..16].copy_from_slice(&c32);
        if ml_s > 48 {
            let (past48, cur48) = w.split_at_mut(new_out + 48);
            let c48: [u8; 16] = past48[past48.len() - period..][..16].try_into().unwrap();
            cur48[..16].copy_from_slice(&c48);
        }
    }
}

#[cold]
#[inline(never)]
fn err_seq_offset() -> Error {
    err_corrupt("sequence offset out of range")
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_small_scalar<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    exec_fast_arm_small_core::<WIN_BOUNDED>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_small_at<const WIN_BOUNDED: bool>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (dst, lits_ref, bslice_ref, tbl, window_usize, st),
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_small_core::<WIN_BOUNDED>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_small_scalar::<WIN_BOUNDED>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
    )
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn exec_fast_arm_small_core<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    let mut bslice = *bslice_ref;
    if st.out_p < 8 || dst.len() < 48 || bslice.len() < 16 || st.rem_seq <= 1 {
        return Ok(false);
    }
    let mut rem_seq = st.rem_seq;
    let mut bc = st.bc;
    let mut bcons = st.bcons & 7;
    let mut out_p = st.out_p;
    let mut fse_states =
        (st.ll_state & 511) | ((st.ml_state & 511) << 10) | ((st.of_state & 511) << 20);
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut lits = *lits_ref;
    let mut exit_reason = 0u8;

    let dst_limit = dst.len() - 48;
    while rem_seq > 1 && bslice.len() >= 16 && out_p <= dst_limit && lits.len() >= 16 {
        let ll_sym = tbl[fse_states & 511];
        let of_sym = tbl[512 + ((fse_states >> 20) & 511)];
        let ml_sym = tbl[1024 + ((fse_states >> 10) & 511)];

        let ll_meta = ll_sym.meta;
        let of_meta = of_sym.meta;
        let ml_meta = ml_sym.meta;
        let of_eb = (of_meta >> 13) & 31;
        let ll = ll_sym.base_val as usize;
        let ml = ml_sym.base_val as usize;
        if (u32::from(of_eb > 22)
            | u32::from(ll > 15)
            | u32::from(ml > 32)
            | u32::from(lits.len() < (ll & 15) + 16))
            != 0
        {
            exit_reason = 1;
            break;
        }
        let ll_m = ll & 15;
        let ml_m = ml.min(32);

        let p_of = bcons + of_eb;
        let of_base = of_sym.base_val;
        let of_extra = (bc.rotate_left(p_of) as u32) & of_base.wrapping_sub(1);
        let offset_val = of_base | of_extra;

        let (offset32, nr12) = if offset_val > 3 {
            (offset_val.wrapping_sub(3), (r12 << 32) | u64::from(r0))
        } else {
            let rep_idx = (offset_val.wrapping_sub(1) + u32::from(ll_m == 0)) & 3;
            let r1 = r12 as u32;
            let r2 = (r12 >> 32) as u32;
            let rep_01 = if rep_idx == 0 { r0 } else { r1 };
            let rep_23 = if rep_idx == 2 { r2 } else { r0.wrapping_sub(1) };
            let off = if rep_idx <= 1 { rep_01 } else { rep_23 };
            let nr1 = if rep_idx == 0 { r1 } else { r0 };
            let nr2 = if rep_idx <= 1 { r2 } else { r1 };
            (off, u64::from(nr1) | (u64::from(nr2) << 32))
        };
        let new_out = out_p + ll_m;
        let offset = offset32 as usize;

        if offset == 0 || offset > new_out || (WIN_BOUNDED && offset > window_usize) {
            exit_reason = 2;
            break;
        }

        let ll_nb = (ll_meta >> 9) & 15;
        let ml_nb = (ml_meta >> 9) & 15;
        let of_nb = (of_meta >> 9) & 15;
        let p2 = p_of + ll_nb;
        let p3 = p2 + ml_nb;
        let p4 = p3 + of_nb;
        let next_ll =
            ((ll_meta & 511) as usize) + ((bc.rotate_left(p2) as usize) & ((ll_meta >> 23) as usize));
        let next_ml =
            ((ml_meta & 511) as usize) + ((bc.rotate_left(p3) as usize) & ((ml_meta >> 23) as usize));
        let next_of =
            ((of_meta & 511) as usize) + ((bc.rotate_left(p4) as usize) & ((of_meta >> 23) as usize));
        fse_states = next_ll | (next_ml << 10) | (next_of << 20);
        let step = (p4 >> 3) as usize;
        bslice = &bslice[..bslice.len() - step];
        bc = u64::from_le_bytes(bslice[bslice.len() - 8..].try_into().unwrap());
        bcons = p4 & 7;
        rem_seq -= 1;

        r0 = offset32;
        r12 = nr12;

        let w = &mut dst[..out_p + 48];
        let lc0: [u8; 16] = lits[..16].try_into().unwrap();
        w[out_p..out_p + 16].copy_from_slice(&lc0);
        lits = &lits[ll_m..];

        if offset >= 32 {
            let (past, cur) = w.split_at_mut(new_out);
            let c: [u8; 32] = past[past.len() - offset..][..32].try_into().unwrap();
            cur[..32].copy_from_slice(&c);
        } else if offset >= 16 {
            let (past, cur) = w.split_at_mut(new_out);
            let c0: [u8; 16] = past[past.len() - offset..][..16].try_into().unwrap();
            cur[..16].copy_from_slice(&c0);
            if ml_m > 16 {
                let (past2, cur2) = w.split_at_mut(new_out + 16);
                let c1: [u8; 16] = past2[past2.len() - offset..][..16].try_into().unwrap();
                cur2[..16].copy_from_slice(&c1);
            }
        } else {
            copy_match_lt16::<false>(w, new_out, offset, ml_m);
        }
        out_p = new_out + ml_m;
    }

    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = fse_states & 511;
    st.ml_state = (fse_states >> 10) & 511;
    st.of_state = (fse_states >> 20) & 511;
    st.bcons = bcons & 7;
    st.bc = bc;
    st.r0 = r0;
    st.r12 = r12;
    *bslice_ref = bslice;
    *lits_ref = lits;
    if exit_reason == 2 {
        return Err(err_seq_offset());
    }
    Ok(exit_reason != 0)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_general_scalar<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    exec_fast_arm_general_core::<WIN_BOUNDED>(
        dst,
        lits_ref,
        bslice_ref,
        tbl,
        window_usize,
        st,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_general_at<const WIN_BOUNDED: bool>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (dst, lits_ref, bslice_ref, tbl, window_usize, st),
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_general_core::<WIN_BOUNDED>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_general_scalar::<WIN_BOUNDED>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
    )
}

#[inline(never)]
fn copy_lits_gt16_tail(dst: &mut [u8], out_p: usize, lits: &[u8], ll_m: usize) {
    let dst_w = &mut dst[out_p..out_p + ll_m];
    dst_w[16..].copy_from_slice(&lits[16..ll_m]);
}

#[inline(never)]
fn copy_match_gt32_tail(w: &mut [u8], new_out: usize, offset: usize, ml_m: usize) {
    if offset >= 32 {
        let mut mp = 32usize;
        while mp < ml_m {
            let (pm, cm) = w.split_at_mut(new_out + mp);
            let sm = pm.len() - offset;
            let c: [u8; 32] = pm[sm..sm + 32].try_into().unwrap();
            cm[..32].copy_from_slice(&c);
            mp += 32;
        }
    } else {
        let period = usize::from(PERIOD_LT32[offset & 31]).max(16);
        let mut mp = 32usize;
        while mp < ml_m {
            let (pm, cm) = w.split_at_mut(new_out + mp);
            let sm = pm.len() - period;
            let c: [u8; 16] = pm[sm..sm + 16].try_into().unwrap();
            cm[..16].copy_from_slice(&c);
            mp += 16;
        }
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn exec_fast_arm_general_core<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    let mut bslice = *bslice_ref;
    if st.out_p < 8 || dst.len() < 32 || bslice.len() < 16 || st.rem_seq <= 1 {
        return Ok(false);
    }
    let mut rem_seq = st.rem_seq;
    let mut bc = st.bc;
    let mut bcons = st.bcons & 7;
    let mut out_p = st.out_p;
    let mut fse_states =
        (st.ll_state & 511) | ((st.ml_state & 511) << 10) | ((st.of_state & 511) << 20);
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut lits = *lits_ref;
    let mut exit_reason = 0u8;

    while rem_seq > 1 && bslice.len() >= 16 && lits.len() >= 16 {
        let ll_sym = tbl[fse_states & 511];
        let of_sym = tbl[512 + ((fse_states >> 20) & 511)];
        let ml_sym = tbl[1024 + ((fse_states >> 10) & 511)];

        let ll_meta = ll_sym.meta;
        let of_meta = of_sym.meta;
        let ml_meta = ml_sym.meta;
        let of_eb = (of_meta >> 13) & 31;
        if of_eb > 24 {
            exit_reason = 1;
            break;
        }
        let ll = ll_sym.base_val as usize;
        let ml = ml_sym.base_val as usize;
        let ll_eb = (ll_meta >> 13) & 31;
        let ml_eb = (ml_meta >> 13) & 31;

        let p_of = bcons + of_eb;
        let of_base = of_sym.base_val;
        let of_extra = (bc.rotate_left(p_of) as u32) & of_base.wrapping_sub(1);
        let offset_val = of_base | of_extra;

        let p_ml = p_of + ml_eb;
        let ml_extra = (bc.rotate_left(p_ml) as u32) & ((1u32 << (ml_eb & 31)) - 1);
        let ml_m = ml + (ml_extra as usize);

        let p_ll = p_ml + ll_eb;
        let ll_extra = (bc.rotate_left(p_ll) as u32) & ((1u32 << (ll_eb & 31)) - 1);
        let ll_m = ll + (ll_extra as usize);

        let new_out = out_p + ll_m;
        let next_out = new_out + ml_m;
        if next_out > dst.len() - 32 || lits.len() < ll_m + 16 {
            exit_reason = 1;
            break;
        }

        let (bc2, q0) = if p_ll > 37 {
            let step1 = (p_ll >> 3) as usize;
            if bslice.len() < step1 + 12 {
                exit_reason = 1;
                break;
            }
            bslice = &bslice[..bslice.len() - step1];
            (
                u64::from_le_bytes(bslice[bslice.len() - 8..].try_into().unwrap()),
                p_ll & 7,
            )
        } else {
            (bc, p_ll)
        };

        let ll_nb = (ll_meta >> 9) & 15;
        let ml_nb = (ml_meta >> 9) & 15;
        let of_nb = (of_meta >> 9) & 15;
        let q1 = q0 + ll_nb;
        let q2 = q1 + ml_nb;
        let q3 = q2 + of_nb;
        let next_ll =
            ((ll_meta & 511) as usize) + ((bc2.rotate_left(q1) as usize) & ((ll_meta >> 23) as usize));
        let next_ml =
            ((ml_meta & 511) as usize) + ((bc2.rotate_left(q2) as usize) & ((ml_meta >> 23) as usize));
        let next_of =
            ((of_meta & 511) as usize) + ((bc2.rotate_left(q3) as usize) & ((of_meta >> 23) as usize));
        fse_states = next_ll | (next_ml << 10) | (next_of << 20);
        let step2 = (q3 >> 3) as usize;
        bslice = &bslice[..bslice.len() - step2];
        bc = u64::from_le_bytes(bslice[bslice.len() - 8..].try_into().unwrap());
        bcons = q3 & 7;
        rem_seq -= 1;

        let (offset32, nr12) = if offset_val > 3 {
            (offset_val.wrapping_sub(3), (r12 << 32) | u64::from(r0))
        } else {
            let rep_idx = (offset_val.wrapping_sub(1) + u32::from(ll_m == 0)) & 3;
            let r1 = r12 as u32;
            let r2 = (r12 >> 32) as u32;
            let rep_01 = if rep_idx == 0 { r0 } else { r1 };
            let rep_23 = if rep_idx == 2 { r2 } else { r0.wrapping_sub(1) };
            let off = if rep_idx <= 1 { rep_01 } else { rep_23 };
            let nr1 = if rep_idx == 0 { r1 } else { r0 };
            let nr2 = if rep_idx <= 1 { r2 } else { r1 };
            (off, u64::from(nr1) | (u64::from(nr2) << 32))
        };
        let offset = offset32 as usize;

        if offset == 0 || offset > new_out || (WIN_BOUNDED && offset > window_usize) {
            exit_reason = 2;
            break;
        }
        r0 = offset32;
        r12 = nr12;

        let w = &mut dst[..next_out + 32];
        let lc0: [u8; 16] = lits[..16].try_into().unwrap();
        w[out_p..out_p + 16].copy_from_slice(&lc0);
        if ll_m > 16 {
            copy_lits_gt16_tail(w, out_p, lits, ll_m);
        }
        lits = &lits[ll_m..];

        if offset >= 32 {
            let (past, cur) = w.split_at_mut(new_out);
            let src_start = past.len() - offset;
            let c0: [u8; 32] = past[src_start..src_start + 32].try_into().unwrap();
            cur[..32].copy_from_slice(&c0);
        } else if offset >= 16 {
            let (past, cur) = w.split_at_mut(new_out);
            let src_start = past.len() - offset;
            let c0: [u8; 16] = past[src_start..src_start + 16].try_into().unwrap();
            cur[..16].copy_from_slice(&c0);
            if ml_m > 16 {
                let (p2, c2) = w.split_at_mut(new_out + 16);
                let s2 = p2.len() - offset;
                let c1: [u8; 16] = p2[s2..s2 + 16].try_into().unwrap();
                c2[..16].copy_from_slice(&c1);
            }
        } else {
            copy_match_lt16::<false>(w, new_out, offset, ml_m.min(32));
        }
        if ml_m > 32 {
            copy_match_gt32_tail(w, new_out, offset, ml_m);
        }
        out_p = next_out;
    }

    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = fse_states & 511;
    st.ml_state = (fse_states >> 10) & 511;
    st.of_state = (fse_states >> 20) & 511;
    st.bcons = bcons & 7;
    st.bc = bc;
    st.r0 = r0;
    st.r12 = r12;
    *bslice_ref = bslice;
    *lits_ref = lits;
    if exit_reason == 2 {
        return Err(err_seq_offset());
    }
    Ok(exit_reason == 1)
}

struct FastArmRegs {
    rem_seq: usize,
    out_p: usize,
    ll_state: usize,
    of_state: usize,
    ml_state: usize,
    bc: u64,
    bcons: u32,
    r0: u32,
    r12: u64,
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_long_lits_slow(dst: &mut [u8], out_p: usize, lits: &[u8], ll: usize) {
    dst[out_p..out_p + ll].copy_from_slice(&lits[..ll]);
}

#[cold]
#[inline(never)]
fn copy_match_slow(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    copy_match_fast(dst, pos, offset, ml);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_slow_step_no_dict_at<const WIN_BOUNDED: bool>(
    _level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> bool {
    exec_slow_step_no_dict_inner::<WIN_BOUNDED>(
        dst,
        lits_ref,
        bslice_ref,
        tbl,
        window_usize,
        st,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_slow_step_no_dict_inner<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> bool {
    let mut rem_seq = st.rem_seq;
    let mut out_p = st.out_p;
    let mut ll_state = st.ll_state & 511;
    let mut of_state = st.of_state & 511;
    let mut ml_state = st.ml_state & 511;
    let mut bc = st.bc;
    let mut bcons = st.bcons & 7;
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut lits = *lits_ref;
    let mut bslice = *bslice_ref;
    let mut resume_fast = false;
    let mut fast_streak = 0u32;

    while rem_seq > 0
        && bslice.len() >= 16
        && out_p <= dst.len()
        && dst.len() - out_p >= 56
        && lits.len() >= 16
    {
        let ll_sym = tbl[ll_state & 511];
        let of_sym = tbl[512 + (of_state & 511)];
        let ml_sym = tbl[1024 + (ml_state & 511)];
        let of_meta = of_sym.meta;
        let ml_meta = ml_sym.meta;
        let of_eb = (of_meta >> 13) & 31;
        if of_eb > 24 {
            break;
        }
        let ll = ll_sym.base_val as usize;
        let ml = ml_sym.base_val as usize;
        let ll_meta = ll_sym.meta;
        let ll_eb = (ll_meta >> 13) & 31;
        let ml_eb = (ml_meta >> 13) & 31;
        let p_of = bcons + of_eb;
        let of_base = of_sym.base_val;
        let of_extra = (bc.rotate_left(p_of) as u32) & of_base.wrapping_sub(1);
        let p_ml = p_of + ml_eb;
        let ml_extra = (bc.rotate_left(p_ml) as u32) & ((1u32 << (ml_eb & 31)) - 1);
        let p_ll = p_ml + ll_eb;
        let ll_extra = (bc.rotate_left(p_ll) as u32) & ((1u32 << (ll_eb & 31)) - 1);

        let ll_real = ll + (ll_extra as usize);
        let ml_real = ml + (ml_extra as usize);
        let new_out = out_p + ll_real;
        if lits.len() < ll_real + 16
            || new_out > dst.len()
            || dst.len() - new_out < ml_real.max(56)
        {
            break;
        }
        let offset_val = of_base | of_extra;
        let is_new = offset_val > 3;
        let rep_idx = (offset_val.wrapping_sub(1) + u32::from(ll_real == 0)) & 3;
        let r1 = r12 as u32;
        let r2 = (r12 >> 32) as u32;
        let rep_01 = if rep_idx == 0 { r0 } else { r1 };
        let rep_23 = if rep_idx == 2 { r2 } else { r0.wrapping_sub(1) };
        let rep_off = if rep_idx <= 1 { rep_01 } else { rep_23 };
        let offset32 = if is_new {
            offset_val.wrapping_sub(3)
        } else {
            rep_off
        };
        let keep_rep = !is_new && rep_idx == 0;
        let nr1 = if keep_rep { r1 } else { r0 };
        let nr2 = if keep_rep || (!is_new && rep_idx == 1) {
            r2
        } else {
            r1
        };
        let offset = offset32 as usize;
        let next_r0 = offset32;
        let next_r12 = u64::from(nr1) | (u64::from(nr2) << 32);

        let max_offset = if WIN_BOUNDED {
            window_usize.min(new_out)
        } else {
            new_out
        };
        if offset == 0 || offset > max_offset {
            break;
        }

        let mut q0 = p_ll;
        if p_ll > 37 {
            let step1 = ((p_ll >> 3) & 7) as usize;
            if bslice.len() < step1 + 12 {
                break;
            }
            bslice = &bslice[..bslice.len() - step1];
            bc = u64::from_le_bytes(bslice[bslice.len() - 8..].try_into().unwrap());
            q0 = p_ll & 7;
        }

        let q1 = q0 + ((ll_meta >> 9) & 15);
        let q2 = q1 + ((ml_meta >> 9) & 15);
        let q3 = q2 + ((of_meta >> 9) & 15);
        let next_ll_state =
            ((ll_meta & 511) as usize) + ((bc.rotate_left(q1) as usize) & ((ll_meta >> 23) as usize));
        let next_ml_state =
            ((ml_meta & 511) as usize) + ((bc.rotate_left(q2) as usize) & ((ml_meta >> 23) as usize));
        let next_of_state =
            ((of_meta & 511) as usize) + ((bc.rotate_left(q3) as usize) & ((of_meta >> 23) as usize));
        let step2 = ((q3 >> 3) & 7) as usize;
        if bslice.len() < step2 + 8 {
            break;
        }
        ll_state = next_ll_state;
        ml_state = next_ml_state;
        of_state = next_of_state;
        r0 = next_r0;
        r12 = next_r12;
        rem_seq -= 1;
        bslice = &bslice[..bslice.len() - step2];
        bc = u64::from_le_bytes(bslice[bslice.len() - 8..].try_into().unwrap());
        bcons = q3 & 7;

        if ll_real <= 16 {
            let lc: [u8; 16] = lits[..16].try_into().unwrap();
            dst[out_p..out_p + 16].copy_from_slice(&lc);
        } else if ll_real <= 32 {
            let lc0: [u8; 16] = lits[..16].try_into().unwrap();
            let lc1: [u8; 16] = lits[16..32].try_into().unwrap();
            dst[out_p..out_p + 16].copy_from_slice(&lc0);
            dst[out_p + 16..out_p + 32].copy_from_slice(&lc1);
        } else {
            copy_long_lits_slow(dst, out_p, lits, ll_real);
        }
        lits = &lits[ll_real..];
        if new_out + 32 <= dst.len() {
            let src = new_out - offset;
            if offset >= 16 && ml_real <= 32 {
                let c0: [u8; 16] = dst[src..src + 16].try_into().unwrap();
                dst[new_out..new_out + 16].copy_from_slice(&c0);
                if ml_real > 16 {
                    let c1: [u8; 16] = dst[src + 16..src + 32].try_into().unwrap();
                    dst[new_out + 16..new_out + 32].copy_from_slice(&c1);
                }
            } else if offset >= ml_real && new_out + ml_real <= dst.len() {
                let (left, right) = dst.split_at_mut(new_out);
                right[..ml_real].copy_from_slice(&left[src..src + ml_real]);
            } else if offset >= 8 && ml_real <= 16 {
                let c0: [u8; 8] = dst[src..src + 8].try_into().unwrap();
                dst[new_out..new_out + 8].copy_from_slice(&c0);
                if ml_real > 8 {
                    let c1: [u8; 8] = dst[src + 8..src + 16].try_into().unwrap();
                    dst[new_out + 8..new_out + 16].copy_from_slice(&c1);
                }
            } else if offset <= 7 && ml_real <= 32 {
                copy_lt8_inline(dst, new_out, offset, ml_real);
            } else if offset == 1 && new_out + ml_real <= dst.len() {
                let b = dst[src];
                dst[new_out..new_out + ml_real].fill(b);
            } else {
                copy_match_slow(dst, new_out, offset, ml_real);
            }
        } else {
            copy_match_slow(dst, new_out, offset, ml_real);
        }
        out_p = new_out + ml_real;
        if ll_real <= 63 && ml_real <= 128 && of_eb <= 22 {
            fast_streak += 1;
            if fast_streak >= 1
                && bslice.len() >= 16
                && out_p <= dst.len()
                && dst.len() - out_p >= 128
                && lits.len() >= 16
                && rem_seq > 0
            {
                resume_fast = true;
                break;
            }
        } else {
            fast_streak = 0;
        }
    }
    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = ll_state & 511;
    st.of_state = of_state & 511;
    st.ml_state = ml_state & 511;
    st.bc = bc;
    st.bcons = bcons;
    st.r0 = r0;
    st.r12 = r12;
    *lits_ref = lits;
    *bslice_ref = bslice;
    resume_fast
}

#[inline(never)]
fn exec_fast_sequences_no_dict<const WIN_BOUNDED: bool>(
    dst: &mut [u8],
    lits_in: &[u8],
    ctx: &FastCtx<'_>,
    st: &mut FastLoopState,
) -> Result<(), Error> {
    exec_fast_sequences_no_dict_at::<WIN_BOUNDED>(
        tiff_simd::SimdLevel::detect(),
        dst,
        lits_in,
        ctx,
        st,
    )
}

fn exec_fast_sequences_no_dict_at<const WIN_BOUNDED: bool>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_in: &[u8],
    ctx: &FastCtx<'_>,
    st: &mut FastLoopState,
) -> Result<(), Error> {
    let bytes = ctx.bytes;
    let tbl = ctx.tbl;
    let window_usize = st.window_usize;
    let orig_lits_len = lits_in.len();
    let mut lits = &lits_in[st.lit_cursor.min(orig_lits_len)..];
    let mut bslice = &bytes[..(st.ptr + 8).min(bytes.len())];
    let mut regs = FastArmRegs {
        rem_seq: st.rem_seq,
        out_p: st.out_p,
        ll_state: st.ll_state & 511,
        of_state: st.of_state & 511,
        ml_state: st.ml_state & 511,
        bc: st.bc,
        bcons: st.bcons & 7,
        r0: st.rep[0],
        r12: u64::from(st.rep[1]) | (u64::from(st.rep[2]) << 32),
    };

    if regs.out_p >= 8 && bytes.len() >= 16 && st.ptr <= bytes.len() - 8 && dst.len() >= 96 {
        let mut short_runs = 0u32;
        loop {
            let before = regs.rem_seq;
            let in_general = short_runs >= 2;
            let need_slow = if in_general {
                exec_fast_arm_general_at::<WIN_BOUNDED>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )?
            } else {
                exec_fast_arm_small_at::<WIN_BOUNDED>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )?
            };
            if !need_slow {
                break;
            }
            let consumed = before - regs.rem_seq;
            if !in_general {
                if consumed < 128 {
                    short_runs += 1;
                } else {
                    short_runs = 0;
                }
            } else if consumed >= 256 && regs.rem_seq > 0 {
                // Keep GENERAL active for blocks that hit mid-block exits.
                short_runs = 8;
            }
            let ok = exec_slow_step_no_dict_at::<WIN_BOUNDED>(
                level,
                dst,
                &mut lits,
                &mut bslice,
                tbl,
                window_usize,
                &mut regs,
            );
            if !ok {
                break;
            }
        }
    }

    st.rep = [regs.r0, regs.r12 as u32, (regs.r12 >> 32) as u32];
    st.rem_seq = regs.rem_seq;
    st.out_p = regs.out_p;
    st.lit_cursor = orig_lits_len - lits.len();
    st.ll_state = regs.ll_state & 511;
    st.of_state = regs.of_state & 511;
    st.ml_state = regs.ml_state & 511;
    st.bc = regs.bc;
    st.bcons = regs.bcons;
    st.ptr = bslice.len().saturating_sub(8);
    Ok(())
}

/// Fused sequence decoding + literal/match execution directly into `dst[out_pos..]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_execute_sequences(
    seq_src: &[u8],
    tables: &mut FastSeqTables,
    rep: &mut [u32; 3],
    lits: &[u8],
    lits_len: usize,
    dst: &mut [u8],
    out_pos: &mut usize,
    frame_base: usize,
    total_before_window: u64,
    window_size: u64,
    dict_content: &[u8],
    block_max: usize,
    output_limit: OutputLimit,
) -> Result<(), Error> {
    let (nb_seq, mut pos) = parse_nb_seq(seq_src)?;
    let dst_len = dst.len();
    let mut out_p = *out_pos;
    let block_start = out_p;

    if nb_seq == 0 {
        let next_pos = out_p.saturating_add(lits_len);
        debug_assert!(next_pos - block_start <= block_max);
        check_output_limit(next_pos, output_limit)?;
        if lits_len > 0 {
            dst[out_p..next_pos].copy_from_slice(&lits[..lits_len]);
        }
        *out_pos = next_pos;
        return Ok(());
    }

    let &modes_byte = seq_src.get(pos).ok_or(Error::UnexpectedEof)?;
    pos += 1;
    if (modes_byte & 0x03) != 0 {
        return Err(err_corrupt("reserved bits set in Symbol_Compression_Modes"));
    }

    let ll_mode = SeqMode::from_bits(modes_byte >> 6);
    let of_mode = SeqMode::from_bits(modes_byte >> 4);
    let ml_mode = SeqMode::from_bits(modes_byte >> 2);

    let ll_tlog = update_fast_slot(
        seq_src,
        &mut pos,
        ll_mode,
        SeqTableKind::Ll,
        LL_MAX_CODE,
        LL_ML_MAX_TABLELOG,
        predefined_ll_seq_ref,
        (&mut tables.table[0..512]).try_into().unwrap(),
        &mut tables.ll_contents,
        &mut tables.ll_valid,
        &mut tables.ll_tlog,
        &mut tables.fse_scratch,
    )?;
    let of_tlog = update_fast_slot(
        seq_src,
        &mut pos,
        of_mode,
        SeqTableKind::Of,
        OF_MAX_CODE,
        OF_MAX_TABLELOG,
        predefined_of_seq_ref,
        (&mut tables.table[512..1024]).try_into().unwrap(),
        &mut tables.of_contents,
        &mut tables.of_valid,
        &mut tables.of_tlog,
        &mut tables.fse_scratch,
    )?;
    let ml_tlog = update_fast_slot(
        seq_src,
        &mut pos,
        ml_mode,
        SeqTableKind::Ml,
        ML_MAX_CODE,
        LL_ML_MAX_TABLELOG,
        predefined_ml_seq_ref,
        (&mut tables.table[1024..1536]).try_into().unwrap(),
        &mut tables.ml_contents,
        &mut tables.ml_valid,
        &mut tables.ml_tlog,
        &mut tables.fse_scratch,
    )?;

    let bitstream = &seq_src[pos..];
    let mut reader = BitReaderRev::new(bitstream)?;

    let mut ll_state = reader.read_bits(ll_tlog)? as usize;
    let mut of_state = reader.read_bits(of_tlog)? as usize;
    let mut ml_state = reader.read_bits(ml_tlog)? as usize;

    let tbl = &*tables.table;
    let has_dict = !dict_content.is_empty();
    let mut lit_cursor = 0usize;
    let mut seq_idx = 0usize;

    let safe_limit = match output_limit {
        OutputLimit::None => dst_len,
        OutputLimit::MaxOutput(lim) | OutputLimit::DstBuffer(lim) => dst_len.min(lim),
    };

    let fast_end = nb_seq - 1;
    let dst_cap = safe_limit.min(block_start.saturating_add(block_max));
    let window_usize = window_size.min(usize::MAX as u64) as usize;

    let mut tried_fast = false;
    while seq_idx < nb_seq {
        if !tried_fast
            && !has_dict
            && total_before_window == 0
            && seq_idx < fast_end
            && bitstream.len() >= 16
            && lits.len() >= lits_len + 16
            && out_p >= frame_base + 8
            && out_p <= dst_cap.saturating_sub(48)
        {
            if reader.ptr_ge_8() {
                reader.reload_fast();
            }
            if reader.ptr() >= 16 {
                tried_fast = true;
                let (bc, bcons, ptr, bytes) = reader.raw_parts();
                let before = fast_end - seq_idx;
                let ctx = FastCtx { bytes, tbl };
                let mut st = FastLoopState {
                    rem_seq: before,
                    out_p: out_p - frame_base,
                    lit_cursor,
                    ll_state,
                    of_state,
                    ml_state,
                    bc,
                    bcons,
                    ptr,
                    window_usize,
                    rep: *rep,
                };
                let win_bounded = dst_cap - frame_base > window_usize;
                let dst_slice = &mut dst[frame_base..dst_cap];
                let lits_slice = &lits[..lits_len + 16];
                if win_bounded {
                    exec_fast_sequences_no_dict::<true>(dst_slice, lits_slice, &ctx, &mut st)?;
                } else {
                    exec_fast_sequences_no_dict::<false>(dst_slice, lits_slice, &ctx, &mut st)?;
                }
                let done = before - st.rem_seq;
                if done > 0 {
                    *rep = st.rep;
                    seq_idx += done;
                    out_p = frame_base + st.out_p;
                    lit_cursor = st.lit_cursor;
                    ll_state = st.ll_state;
                    of_state = st.of_state;
                    ml_state = st.ml_state;
                    reader.set_raw_parts(st.bc, st.bcons, st.ptr);
                }
            }
        }
        let ll_sym = tbl[ll_state & 511];
        let of_sym = tbl[512 + (of_state & 511)];
        let ml_sym = tbl[1024 + (ml_state & 511)];

        let of_eb = of_sym.nb_extra();
        let ml_eb = ml_sym.nb_extra();
        let ll_eb = ll_sym.nb_extra();

        let (of_extra, ml_extra, ll_extra) = if reader.ptr_ge_8() && of_eb <= 24 {
            reader.reload_fast();
            let oe = reader.read_bits_unchecked(of_eb);
            let me = reader.read_bits_unchecked(ml_eb);
            let le = reader.read_bits_unchecked(ll_eb);
            (oe, me, le)
        } else {
            let oe = reader.read_bits(of_eb)?;
            let me = reader.read_bits(ml_eb)?;
            let le = reader.read_bits(ll_eb)?;
            (oe, me, le)
        };

        let offset_value = of_sym.base_val.wrapping_add(of_extra);
        let ml = (ml_sym.base_val + ml_extra) as usize;
        let ll = (ll_sym.base_val + ll_extra) as usize;

        let offset = resolve_offset(offset_value, ll as u32, rep)? as usize;

        let next_lit = lit_cursor.saturating_add(ll);
        if next_lit > lits_len {
            return Err(err_corrupt(
                "sequence literal length exceeds decoded literals",
            ));
        }
        let next_pos = out_p.saturating_add(ll).saturating_add(ml);
        if next_pos - block_start > block_max {
            return Err(err_corrupt("decompressed block exceeds block maximum size"));
        }
        if next_pos > safe_limit {
            check_output_limit(next_pos, output_limit)?;
        }

        if ll > 0 {
            if ll <= 16 && out_p + 16 <= dst_len && lit_cursor + 16 <= lits.len() {
                let chunk: [u8; 16] = lits[lit_cursor..lit_cursor + 16].try_into().unwrap();
                dst[out_p..out_p + 16].copy_from_slice(&chunk);
            } else {
                dst[out_p..out_p + ll].copy_from_slice(&lits[lit_cursor..next_lit]);
            }
            out_p += ll;
            lit_cursor = next_lit;
        }

        let in_frame = out_p - frame_base;
        let total_produced = total_before_window + (in_frame as u64);
        let dict_reachable = has_dict && total_before_window == 0 && total_produced <= window_size;
        let max_offset = if dict_reachable {
            in_frame.saturating_add(dict_content.len())
        } else {
            window_size.min(total_produced) as usize
        };
        if offset == 0 || offset > max_offset {
            return Err(err_corrupt("match offset exceeds available history/window"));
        }

        if has_dict && offset > in_frame {
            copy_from_dict_and_frame(dst, frame_base, out_p, dict_content, offset, ml);
        } else {
            copy_match_fast(dst, out_p, offset, ml);
        }
        out_p += ml;

        if seq_idx + 1 < nb_seq {
            if reader.ptr_ge_8() {
                reader.reload_fast();
                ll_state =
                    ll_sym.next_base() + (reader.read_bits_unchecked(ll_sym.nb_bits_u8()) as usize);
                ml_state =
                    ml_sym.next_base() + (reader.read_bits_unchecked(ml_sym.nb_bits_u8()) as usize);
                of_state =
                    of_sym.next_base() + (reader.read_bits_unchecked(of_sym.nb_bits_u8()) as usize);
            } else {
                ll_state = ll_sym.next_base() + (reader.read_bits(ll_sym.nb_bits_u8())? as usize);
                ml_state = ml_sym.next_base() + (reader.read_bits(ml_sym.nb_bits_u8())? as usize);
                of_state = of_sym.next_base() + (reader.read_bits(of_sym.nb_bits_u8())? as usize);
            }
        }
        seq_idx += 1;
    }

    if !reader.is_empty() {
        return Err(err_corrupt("trailing unread bits in sequences stream"));
    }

    let trailing = lits_len - lit_cursor;
    let final_pos = out_p.saturating_add(trailing);
    if final_pos - block_start > block_max {
        return Err(err_corrupt(
            "decompressed block trailing literals exceed block maximum",
        ));
    }
    check_output_limit(final_pos, output_limit)?;
    if trailing > 0 {
        dst[out_p..final_pos].copy_from_slice(&lits[lit_cursor..lits_len]);
    }
    *out_pos = final_pos;
    Ok(())
}

/// Pre-encoded sequence symbols for emission.
#[derive(Debug, Clone, Copy)]
pub struct EncodedSeq {
    /// LL symbol (`0..=35`).
    pub ll_code: u8,
    /// LL extra value.
    pub ll_extra: u32,
    /// LL extra bit count.
    pub ll_bits: u8,
    /// OF symbol (`0..=31`).
    pub of_code: u8,
    /// OF extra value.
    pub of_extra: u32,
    /// OF extra bit count.
    pub of_bits: u8,
    /// ML symbol (`0..=52`).
    pub ml_code: u8,
    /// ML extra value.
    pub ml_extra: u32,
    /// ML extra bit count.
    pub ml_bits: u8,
}

fn predefined_ll_ctable_ref() -> &'static FseCTable {
    static CT: OnceLock<FseCTable> = OnceLock::new();
    CT.get_or_init(|| {
        FseCTable::from_normalized(&PREDEFINED_LL_NORM, 6).expect("valid predefined LL CTable")
    })
}

fn predefined_ml_ctable_ref() -> &'static FseCTable {
    static CT: OnceLock<FseCTable> = OnceLock::new();
    CT.get_or_init(|| {
        FseCTable::from_normalized(&PREDEFINED_ML_NORM, 6).expect("valid predefined ML CTable")
    })
}

fn predefined_of_ctable_ref() -> &'static FseCTable {
    static CT: OnceLock<FseCTable> = OnceLock::new();
    CT.get_or_init(|| {
        FseCTable::from_normalized(&PREDEFINED_OF_NORM, 5).expect("valid predefined OF CTable")
    })
}

fn rle_seq_ctable_ref() -> &'static FseCTable {
    static CT: OnceLock<FseCTable> = OnceLock::new();
    CT.get_or_init(FseCTable::dummy_rle)
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct CompactSeq {
    of_extra: u32,
    ll_extra: u32,
    ml_extra: u32,
    // bits 0..6: ll_code, 6..11: of_code (== of_bits), 11..17: ml_code, 17..22: ll_bits, 22..27: ml_bits
    meta: u32,
}

impl CompactSeq {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ll_code: u8,
        ll_extra: u32,
        ll_bits: u8,
        of_code: u8,
        of_extra: u32,
        ml_code: u8,
        ml_extra: u32,
        ml_bits: u8,
    ) -> Self {
        let meta = u32::from(ll_code)
            | (u32::from(of_code) << 6)
            | (u32::from(ml_code) << 11)
            | (u32::from(ll_bits) << 17)
            | (u32::from(ml_bits) << 22);
        Self {
            of_extra,
            ll_extra,
            ml_extra,
            meta,
        }
    }

    #[inline]
    fn ll_code(self) -> u8 {
        (self.meta & 0x3F) as u8
    }

    #[inline]
    fn of_code(self) -> u8 {
        ((self.meta >> 6) & 0x1F) as u8
    }

    #[inline]
    fn ml_code(self) -> u8 {
        ((self.meta >> 11) & 0x3F) as u8
    }

    #[inline]
    fn ll_bits(self) -> u8 {
        ((self.meta >> 17) & 0x1F) as u8
    }

    #[inline]
    fn ml_bits(self) -> u8 {
        ((self.meta >> 22) & 0x1F) as u8
    }
}

/// Reusable sequence encoder slot tracking previous block distribution for `SeqMode::Repeat`.
#[derive(Debug, Clone)]
struct SeqEncSlot {
    ctable: FseCTable,
    has_prev: bool,
    prev_is_predef: bool,
    prev_norm: [i16; 64],
    prev_tlog: u8,
    prev_len: usize,
}

impl Default for SeqEncSlot {
    fn default() -> Self {
        Self {
            ctable: FseCTable::empty(),
            has_prev: false,
            prev_is_predef: false,
            prev_norm: [0; 64],
            prev_tlog: 0,
            prev_len: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct SeqSlotStage {
    ctable: FseCTable,
    choice: ChosenMode,
    norm: [i16; 64],
    norm_len: usize,
}

impl Default for SeqSlotStage {
    fn default() -> Self {
        Self {
            ctable: FseCTable::empty(),
            choice: ChosenMode::Predefined,
            norm: [0; 64],
            norm_len: 0,
        }
    }
}

/// Staging workspace for non-destructive sequence encoding before block commit.
#[derive(Debug, Clone, Default)]
pub(crate) struct SeqStagingScratch {
    ll: SeqSlotStage,
    of: SeqSlotStage,
    ml: SeqSlotStage,
    bit_scratch: Vec<u8>,
}

/// Reusable scratch buffers and cross-block FSE state for zero-allocation sequence encoding.
#[derive(Debug, Clone, Default)]
pub struct SeqCompressScratch {
    encoded: Vec<CompactSeq>,
    ll_slot: SeqEncSlot,
    of_slot: SeqEncSlot,
    ml_slot: SeqEncSlot,
    bit_scratch: Vec<u8>,
}

impl SeqCompressScratch {
    /// Creates an empty reusable sequence compression scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets cross-block repeat-table state at the start of a new frame.
    pub fn reset_frame(&mut self) {
        self.ll_slot.has_prev = false;
        self.of_slot.has_prev = false;
        self.ml_slot.has_prev = false;
    }

    pub(crate) fn commit_stage(&mut self, stage: &mut SeqStagingScratch) {
        commit_slot_stage(&mut self.ll_slot, &mut stage.ll, &PREDEFINED_LL_NORM, 6);
        commit_slot_stage(&mut self.of_slot, &mut stage.of, &PREDEFINED_OF_NORM, 5);
        commit_slot_stage(&mut self.ml_slot, &mut stage.ml, &PREDEFINED_ML_NORM, 6);
    }
}

#[derive(Debug, Clone, Copy)]
enum ChosenMode {
    Predefined,
    Rle(u8),
    Repeat,
    Custom(u8),
}

// Fixed-point log2(k) * 256 for k in 0..=64 (approximate fractional bit cost).
#[inline]
const fn fse_sym_bits_q8_const(norm_val: i16, table_log: u8) -> u32 {
    let abs_v = norm_val.unsigned_abs();
    let v = if abs_v == 0 { 1 } else { abs_v };
    let hb = v.ilog2();
    let frac = if hb == 0 {
        0
    } else {
        (((v as u32) - (1u32 << hb)) << 8) >> hb
    };
    ((table_log as u32) << 8).saturating_sub((hb << 8) + frac)
}

const fn build_predef_costs<const N: usize>(norm: &[i16; N], tlog: u8) -> [u32; N] {
    let mut out = [0u32; N];
    let mut i = 0usize;
    while i < N {
        out[i] = fse_sym_bits_q8_const(norm[i], tlog);
        i += 1;
    }
    out
}

const PREDEF_LL_COSTS_Q8: [u32; 36] = build_predef_costs(&PREDEFINED_LL_NORM, 6);
const PREDEF_OF_COSTS_Q8: [u32; 29] = build_predef_costs(&PREDEFINED_OF_NORM, 5);
const PREDEF_ML_COSTS_Q8: [u32; 53] = build_predef_costs(&PREDEFINED_ML_NORM, 6);

#[inline]
fn fse_sym_bits_q8(norm_val: i16, table_log: u8) -> u32 {
    fse_sym_bits_q8_const(norm_val, table_log)
}

#[inline]
fn estimate_predef_bits(counts: &[u32], costs: &[u32]) -> Option<u32> {
    if counts.len() > costs.len() && counts[costs.len()..].iter().any(|&c| c > 0) {
        return None;
    }
    let mut bits_q8 = 0u32;
    for (&c, &cost) in counts.iter().zip(costs.iter()) {
        bits_q8 = bits_q8.saturating_add(c.saturating_mul(cost));
    }
    Some(bits_q8 >> 8)
}

#[inline]
fn estimate_table_bits(counts: &[u32], norm: &[i16], table_log: u8) -> Option<u32> {
    let mut bits_q8 = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            if i >= norm.len() || norm[i] == 0 {
                return None;
            }
            bits_q8 = bits_q8.saturating_add(c.saturating_mul(fse_sym_bits_q8(norm[i], table_log)));
        }
    }
    Some(bits_q8 >> 8)
}

fn choose_seq_mode(
    counts: &[u32],
    predef_norm: &[i16],
    predef_tlog: u8,
    max_log: u8,
    has_prev: bool,
    prev_norm: &[i16],
    prev_tlog: u8,
    target_ctable: &mut FseCTable,
    custom_norm_out: &mut [i16],
) -> ChosenMode {
    let mut nonzero_syms = 0usize;
    let mut only_sym = 0u8;
    let mut total = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            nonzero_syms += 1;
            only_sym = i as u8;
            total += c;
        }
    }

    if nonzero_syms == 1 {
        return ChosenMode::Rle(only_sym);
    }

    let _ = predef_norm;
    let predef_bits = if counts.len() == LL_MAX_CODE + 1 {
        estimate_predef_bits(counts, &PREDEF_LL_COSTS_Q8)
    } else if counts.len() == OF_MAX_CODE + 1 {
        estimate_predef_bits(counts, &PREDEF_OF_COSTS_Q8)
    } else if counts.len() == ML_MAX_CODE + 1 {
        estimate_predef_bits(counts, &PREDEF_ML_COSTS_Q8)
    } else {
        estimate_table_bits(counts, predef_norm, predef_tlog)
    };
    let repeat_bits = if has_prev {
        estimate_table_bits(counts, prev_norm, prev_tlog)
    } else {
        None
    };

    let min_log = (usize::BITS - (nonzero_syms.max(2) - 1).leading_zeros()).max(5) as u8;
    let target_log = if total < 64 {
        5
    } else if total < 256 {
        6
    } else if total < 1024 {
        7
    } else {
        8
    }
    .clamp(min_log, max_log);

    // Quick bypass for very small sequence counts when Predefined or Repeat fits.
    if total <= 36 {
        if let Some(rb) = repeat_bits
            && predef_bits.is_none_or(|pb| rb <= pb)
        {
            return ChosenMode::Repeat;
        }
        if predef_bits.is_some() {
            return ChosenMode::Predefined;
        }
    }

    let ok = normalize_counts_into(counts, target_log, custom_norm_out);
    debug_assert!(ok, "target_log must cover active symbols");
    let custom_stream_bits =
        estimate_table_bits(counts, &custom_norm_out[..counts.len()], target_log)
            .unwrap_or(u32::MAX);
    // Approximate NCount header cost in bits (~9 bits per active symbol + 16 bits overhead).
    let custom_total_bits = custom_stream_bits.saturating_add((nonzero_syms as u32) * 9 + 16);

    if let Some(rb) = repeat_bits
        && rb <= custom_total_bits
        && predef_bits.is_none_or(|pb| rb <= pb)
    {
        return ChosenMode::Repeat;
    }
    if let Some(pb) = predef_bits
        && pb <= custom_total_bits
    {
        return ChosenMode::Predefined;
    }

    target_ctable
        .reset_from_normalized(&custom_norm_out[..counts.len()], target_log)
        .expect("normalized counts valid");
    ChosenMode::Custom(target_log)
}

fn commit_slot_choice(
    slot: &mut SeqEncSlot,
    choice: ChosenMode,
    custom_norm: &[i16],
    predef_norm: &[i16],
    predef_tlog: u8,
) {
    match choice {
        ChosenMode::Repeat => {}
        ChosenMode::Rle(_) => {
            slot.has_prev = false;
        }
        ChosenMode::Predefined => {
            slot.has_prev = true;
            slot.prev_is_predef = true;
            slot.prev_tlog = predef_tlog;
            slot.prev_len = predef_norm.len();
            slot.prev_norm[..predef_norm.len()].copy_from_slice(predef_norm);
        }
        ChosenMode::Custom(tlog) => {
            slot.has_prev = true;
            slot.prev_is_predef = false;
            slot.prev_tlog = tlog;
            slot.prev_len = custom_norm.len();
            slot.prev_norm[..custom_norm.len()].copy_from_slice(custom_norm);
        }
    }
}

fn commit_slot_stage(
    slot: &mut SeqEncSlot,
    stage: &mut SeqSlotStage,
    predef_norm: &[i16],
    predef_tlog: u8,
) {
    if matches!(stage.choice, ChosenMode::Custom(_)) {
        std::mem::swap(&mut slot.ctable, &mut stage.ctable);
    }
    commit_slot_choice(
        slot,
        stage.choice,
        &stage.norm[..stage.norm_len],
        predef_norm,
        predef_tlog,
    );
}

#[inline]
fn slot_ctable<'a>(
    choice: ChosenMode,
    custom_ct: &'a FseCTable,
    prev_slot: &'a SeqEncSlot,
    predef_fn: fn() -> &'static FseCTable,
) -> &'a FseCTable {
    match choice {
        ChosenMode::Predefined => predef_fn(),
        ChosenMode::Rle(_) => rle_seq_ctable_ref(),
        ChosenMode::Custom(_) => custom_ct,
        ChosenMode::Repeat => {
            if prev_slot.prev_is_predef {
                predef_fn()
            } else {
                &prev_slot.ctable
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_sequences_bitstream(
    encoded: &[CompactSeq],
    ll_choice: ChosenMode,
    of_choice: ChosenMode,
    ml_choice: ChosenMode,
    ll_norm: &[i16],
    of_norm: &[i16],
    ml_norm: &[i16],
    ll_ct: &FseCTable,
    of_ct: &FseCTable,
    ml_ct: &FseCTable,
    bit_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    encode_sequences_bitstream_at(
        tiff_simd::SimdLevel::detect(),
        encoded,
        ll_choice,
        of_choice,
        ml_choice,
        ll_norm,
        of_norm,
        ml_norm,
        ll_ct,
        of_ct,
        ml_ct,
        bit_scratch,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_sequences_bitstream_at(
    level: tiff_simd::SimdLevel,
    encoded: &[CompactSeq],
    ll_choice: ChosenMode,
    of_choice: ChosenMode,
    ml_choice: ChosenMode,
    ll_norm: &[i16],
    of_norm: &[i16],
    ml_norm: &[i16],
    ll_ct: &FseCTable,
    of_ct: &FseCTable,
    ml_ct: &FseCTable,
    bit_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    crate::dispatch_v3!(
        level,
        (
            encoded,
            ll_choice,
            of_choice,
            ml_choice,
            ll_norm,
            of_norm,
            ml_norm,
            ll_ct,
            of_ct,
            ml_ct,
            bit_scratch,
            out,
        ),
        |(
            encoded,
            ll_choice,
            of_choice,
            ml_choice,
            ll_norm,
            of_norm,
            ml_norm,
            ll_ct,
            of_ct,
            ml_ct,
            bit_scratch,
            out,
        )| {
            encode_sequences_bitstream_inner(
                encoded,
                ll_choice,
                of_choice,
                ml_choice,
                ll_norm,
                of_norm,
                ml_norm,
                ll_ct,
                of_ct,
                ml_ct,
                bit_scratch,
                out,
            );
        }
    );
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn encode_sequences_bitstream_inner(
    encoded: &[CompactSeq],
    ll_choice: ChosenMode,
    of_choice: ChosenMode,
    ml_choice: ChosenMode,
    ll_norm: &[i16],
    of_norm: &[i16],
    ml_norm: &[i16],
    ll_ct: &FseCTable,
    of_ct: &FseCTable,
    ml_ct: &FseCTable,
    bit_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let nb_seq = encoded.len();
    let mode_bits = |c: ChosenMode| -> u8 {
        match c {
            ChosenMode::Predefined => 0,
            ChosenMode::Rle(_) => 1,
            ChosenMode::Custom(_) => 2,
            ChosenMode::Repeat => 3,
        }
    };

    let modes_byte =
        (mode_bits(ll_choice) << 6) | (mode_bits(of_choice) << 4) | (mode_bits(ml_choice) << 2);
    out.push(modes_byte);

    let emit_table_hdr = |choice: ChosenMode, norm: &[i16], dst: &mut Vec<u8>| match choice {
        ChosenMode::Predefined | ChosenMode::Repeat => {}
        ChosenMode::Rle(sym) => dst.push(sym),
        ChosenMode::Custom(tlog) => write_ncount_header(norm, tlog, dst),
    };
    emit_table_hdr(ll_choice, ll_norm, out);
    emit_table_hdr(of_choice, of_norm, out);
    emit_table_hdr(ml_choice, ml_norm, out);

    if bit_scratch.len() < 4120 {
        bit_scratch.resize(4120, 0);
    }
    let local: &mut [u8; 4120] = (&mut bit_scratch[..4120]).try_into().unwrap();
    let mut wp = 0usize;
    let mut bit_buf = 0u64;
    let mut bit_count = 0u32;

    out.reserve(nb_seq * 11 + 64);

    let last = encoded[nb_seq - 1];
    let mut ll_state = ll_ct.init_state(last.ll_code());
    let mut of_state = of_ct.init_state(last.of_code());
    let mut ml_state = ml_ct.init_state(last.ml_code());

    if last.ll_bits() > 0 {
        let masked = u64::from(last.ll_extra) & ((1u64 << last.ll_bits()) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(last.ll_bits());
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    if last.ml_bits() > 0 {
        let masked = u64::from(last.ml_extra) & ((1u64 << last.ml_bits()) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(last.ml_bits());
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    if last.of_code() > 0 {
        let masked = u64::from(last.of_extra) & ((1u64 << last.of_code()) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(last.of_code());
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    let wi0 = wp.min(4112);
    local[wi0..wi0 + 8].copy_from_slice(&bit_buf.to_le_bytes());
    let nb0 = (bit_count >> 3) as usize;
    wp += nb0;
    bit_buf >>= bit_count & !7;
    bit_count &= 7;

    let of_d = of_ct.cdata();
    let ml_d = ml_ct.cdata();
    let ll_d = ll_ct.cdata();

    for chunk in encoded[..nb_seq - 1].rchunks(300) {
        if wp > 0 {
            out.extend_from_slice(&local[..wp.min(4112)]);
            wp = 0;
        }
        for seq in chunk.iter().rev() {
            let meta = seq.meta;
            let of_bits = ((meta >> 6) & 0x1F) as u8;
            let (ns_of, v_of, nb_of) = of_d.encode_raw(of_state, of_bits);
            of_state = ns_of;
            let (ns_ml, v_ml, nb_ml) = ml_d.encode_raw(ml_state, ((meta >> 11) & 0x3F) as u8);
            ml_state = ns_ml;
            let (ns_ll, v_ll, nb_ll) = ll_d.encode_raw(ll_state, (meta & 0x3F) as u8);
            ll_state = ns_ll;

            let m_of = u64::from(v_of) & ((1u64 << (nb_of & 15)) - 1);
            let m_ml = u64::from(v_ml) & ((1u64 << (nb_ml & 15)) - 1);
            let m_ll = u64::from(v_ll) & ((1u64 << (nb_ll & 15)) - 1);
            let fse_bits = m_of | (m_ml << nb_of) | (m_ll << (nb_of + nb_ml));
            let fse_nb = u32::from(nb_of) + u32::from(nb_ml) + u32::from(nb_ll);

            let ll_bits = ((meta >> 17) & 0x1F) as u8;
            let ml_bits = ((meta >> 22) & 0x1F) as u8;
            let total_extra = u32::from(ll_bits) + u32::from(ml_bits) + u32::from(of_bits);
            let lm = u64::from(seq.ll_extra) | (u64::from(seq.ml_extra) << ll_bits);
            if total_extra <= 30 {
                let full_extra = lm | (u64::from(seq.of_extra) << (ll_bits + ml_bits));
                bit_buf |= (fse_bits | (full_extra << fse_nb)) << bit_count;
                bit_count += fse_nb + total_extra;
                let wi = wp.min(4112);
                local[wi..wi + 8].copy_from_slice(&bit_buf.to_le_bytes());
                let nb = (bit_count >> 3) as usize;
                wp += nb;
                bit_buf >>= bit_count & !7;
                bit_count &= 7;
            } else {
                bit_buf |= fse_bits << bit_count;
                bit_count += fse_nb;
                let wi1 = wp.min(4112);
                local[wi1..wi1 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                let nb1 = (bit_count >> 3) as usize;
                wp += nb1;
                bit_buf >>= bit_count & !7;
                bit_count &= 7;
                if total_extra <= 56 && bit_count + total_extra <= 63 {
                    let full_extra = lm | (u64::from(seq.of_extra) << (ll_bits + ml_bits));
                    bit_buf |= full_extra << bit_count;
                    bit_count += total_extra;
                    let wi2 = wp.min(4112);
                    local[wi2..wi2 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    let nb2 = (bit_count >> 3) as usize;
                    wp += nb2;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                } else {
                    bit_buf |= lm << bit_count;
                    bit_count += u32::from(ll_bits) + u32::from(ml_bits);
                    let wi2 = wp.min(4112);
                    local[wi2..wi2 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    let nb2 = (bit_count >> 3) as usize;
                    wp += nb2;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                    bit_buf |= u64::from(seq.of_extra) << bit_count;
                    bit_count += u32::from(of_bits);
                    let wi3 = wp.min(4112);
                    local[wi3..wi3 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    let nb3 = (bit_count >> 3) as usize;
                    wp += nb3;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                }
            }
        }
    }

    let wif = wp.min(4112);
    local[wif..wif + 8].copy_from_slice(&bit_buf.to_le_bytes());
    let nbf = (bit_count >> 3) as usize;
    wp += nbf;
    bit_buf >>= bit_count & !7;
    bit_count &= 7;
    if wp >= 4040 {
        out.extend_from_slice(&local[..wp.min(4112)]);
        wp = 0;
    }

    let ml_tlog = ml_ct.table_log();
    if ml_tlog > 0 {
        let masked = u64::from(ml_state - (1u32 << ml_tlog)) & ((1u64 << ml_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(ml_tlog);
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    let of_tlog = of_ct.table_log();
    if of_tlog > 0 {
        let masked = u64::from(of_state - (1u32 << of_tlog)) & ((1u64 << of_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(of_tlog);
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    let ll_tlog = ll_ct.table_log();
    if ll_tlog > 0 {
        let masked = u64::from(ll_state - (1u32 << ll_tlog)) & ((1u64 << ll_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(ll_tlog);
        if bit_count >= 32 {
            let wi = wp.min(4112);
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    bit_buf |= 1u64 << bit_count;
    bit_count += 1;
    while bit_count > 0 {
        local[wp.min(4119)] = (bit_buf & 0xFF) as u8;
        wp += 1;
        bit_buf >>= 8;
        bit_count = bit_count.saturating_sub(8);
    }
    out.extend_from_slice(&local[..wp.min(4120)]);
}

#[inline]
fn write_nb_seq_header(nb_seq: usize, out: &mut Vec<u8>) -> Result<bool, Error> {
    if nb_seq == 0 {
        out.push(0);
        return Ok(false);
    }
    if nb_seq < 128 {
        out.push(nb_seq as u8);
    } else if nb_seq < 0x7F00 {
        out.push(((nb_seq >> 8) + 128) as u8);
        out.push((nb_seq & 0xFF) as u8);
    } else {
        let adj = u16::try_from(nb_seq - 0x7F00).map_err(|_| Error::InputTooLarge)?;
        out.push(255);
        out.extend_from_slice(&adj.to_le_bytes());
    }
    Ok(true)
}

#[inline(never)]
fn prepare_encoded_sequences_resolved(
    seqs: &[Sequence],
    ov_slice: &[u32],
    encoded_buf: &mut Vec<CompactSeq>,
    ll_counts: &mut [u32; 64],
    of_counts: &mut [u32; 32],
    ml_counts: &mut [u32; 64],
) {
    let nb_seq = seqs.len();
    for ((dst, seq), &off_val) in encoded_buf[..nb_seq]
        .iter_mut()
        .zip(seqs)
        .zip(&ov_slice[..nb_seq])
    {
        let (ll_code, ll_extra, ll_bits) = encode_ll(seq.lit_length);
        let (ml_code, ml_extra, ml_bits) = encode_ml(seq.match_length);
        let (of_code, of_extra, _) = encode_offset_value(off_val);

        ll_counts[usize::from(ll_code) & 63] += 1;
        of_counts[usize::from(of_code) & 31] += 1;
        ml_counts[usize::from(ml_code) & 63] += 1;

        *dst = CompactSeq::new(
            ll_code, ll_extra, ll_bits, of_code, of_extra, ml_code, ml_extra, ml_bits,
        );
    }
}

#[inline(never)]
fn prepare_encoded_sequences_checked(
    seqs: &[Sequence],
    rep: &mut [u32; 3],
    encoded_buf: &mut Vec<CompactSeq>,
    ll_counts: &mut [u32; 64],
    of_counts: &mut [u32; 32],
    ml_counts: &mut [u32; 64],
) -> Result<(), Error> {
    let nb_seq = seqs.len();
    for (dst, seq) in encoded_buf[..nb_seq].iter_mut().zip(seqs) {
        if seq.match_length < 3 {
            return Err(Error::Corruption("sequence match_length < 3"));
        }
        if seq.offset == 0 {
            return Err(Error::Corruption("sequence offset == 0"));
        }
        if seq.offset > u32::MAX - 3 {
            return Err(Error::Corruption("sequence offset exceeds maximum"));
        }
        let (ll_code, ll_extra, ll_bits) = encode_ll(seq.lit_length);
        let (ml_code, ml_extra, ml_bits) = encode_ml(seq.match_length);
        let off_val = encode_offset_with_rep(seq.offset, seq.lit_length, rep);
        let (of_code, of_extra, _) = encode_offset_value(off_val);

        ll_counts[usize::from(ll_code) & 63] += 1;
        of_counts[usize::from(of_code) & 31] += 1;
        ml_counts[usize::from(ml_code) & 63] += 1;

        *dst = CompactSeq::new(
            ll_code, ll_extra, ll_bits, of_code, of_extra, ml_code, ml_extra, ml_bits,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_encoded_sequences_into(
    seqs: &[Sequence],
    off_vals: Option<&[u32]>,
    rep: &mut [u32; 3],
    encoded_buf: &mut Vec<CompactSeq>,
    out: &mut Vec<u8>,
    ll_counts: &mut [u32; 64],
    of_counts: &mut [u32; 32],
    ml_counts: &mut [u32; 64],
) -> Result<bool, Error> {
    let nb_seq = seqs.len();
    if !write_nb_seq_header(nb_seq, out)? {
        return Ok(false);
    }
    if encoded_buf.len() < nb_seq {
        encoded_buf.resize(nb_seq, CompactSeq::default());
    }
    ll_counts.fill(0);
    of_counts.fill(0);
    ml_counts.fill(0);

    if let Some(ov_slice) = off_vals
        && ov_slice.len() >= nb_seq
    {
        prepare_encoded_sequences_resolved(
            seqs,
            ov_slice,
            encoded_buf,
            ll_counts,
            of_counts,
            ml_counts,
        );
    } else {
        prepare_encoded_sequences_checked(
            seqs,
            rep,
            encoded_buf,
            ll_counts,
            of_counts,
            ml_counts,
        )?;
    }
    Ok(true)
}

/// Non-destructively encodes `seqs` into `out` using `scratch` (read-only) and `stage`,
/// allowing caller to commit FSE table updates only if `BlockType::Compressed` is emitted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sequences_staged_with_offvals(
    seqs: &[Sequence],
    off_vals: Option<&[u32]>,
    rep: &mut [u32; 3],
    scratch: &SeqCompressScratch,
    encoded_buf: &mut Vec<CompactSeq>,
    stage: &mut SeqStagingScratch,
    out: &mut Vec<u8>,
) -> Result<bool, Error> {
    let mut ll_counts = [0u32; 64];
    let mut of_counts = [0u32; 32];
    let mut ml_counts = [0u32; 64];
    if !prepare_encoded_sequences_into(
        seqs,
        off_vals,
        rep,
        encoded_buf,
        out,
        &mut ll_counts,
        &mut of_counts,
        &mut ml_counts,
    )? {
        return Ok(false);
    }

    stage.ll.norm_len = LL_MAX_CODE + 1;
    stage.of.norm_len = OF_MAX_CODE + 1;
    stage.ml.norm_len = ML_MAX_CODE + 1;

    stage.ll.choice = choose_seq_mode(
        &ll_counts[..LL_MAX_CODE + 1],
        &PREDEFINED_LL_NORM,
        6,
        LL_ML_MAX_TABLELOG,
        scratch.ll_slot.has_prev,
        &scratch.ll_slot.prev_norm[..scratch.ll_slot.prev_len],
        scratch.ll_slot.prev_tlog,
        &mut stage.ll.ctable,
        &mut stage.ll.norm[..LL_MAX_CODE + 1],
    );
    stage.of.choice = choose_seq_mode(
        &of_counts[..OF_MAX_CODE + 1],
        &PREDEFINED_OF_NORM,
        5,
        OF_MAX_TABLELOG,
        scratch.of_slot.has_prev,
        &scratch.of_slot.prev_norm[..scratch.of_slot.prev_len],
        scratch.of_slot.prev_tlog,
        &mut stage.of.ctable,
        &mut stage.of.norm[..OF_MAX_CODE + 1],
    );
    stage.ml.choice = choose_seq_mode(
        &ml_counts[..ML_MAX_CODE + 1],
        &PREDEFINED_ML_NORM,
        6,
        LL_ML_MAX_TABLELOG,
        scratch.ml_slot.has_prev,
        &scratch.ml_slot.prev_norm[..scratch.ml_slot.prev_len],
        scratch.ml_slot.prev_tlog,
        &mut stage.ml.ctable,
        &mut stage.ml.norm[..ML_MAX_CODE + 1],
    );

    let ll_ct = slot_ctable(
        stage.ll.choice,
        &stage.ll.ctable,
        &scratch.ll_slot,
        predefined_ll_ctable_ref,
    );
    let of_ct = slot_ctable(
        stage.of.choice,
        &stage.of.ctable,
        &scratch.of_slot,
        predefined_of_ctable_ref,
    );
    let ml_ct = slot_ctable(
        stage.ml.choice,
        &stage.ml.ctable,
        &scratch.ml_slot,
        predefined_ml_ctable_ref,
    );

    encode_sequences_bitstream(
        &encoded_buf[..seqs.len()],
        stage.ll.choice,
        stage.of.choice,
        stage.ml.choice,
        &stage.ll.norm[..LL_MAX_CODE + 1],
        &stage.of.norm[..OF_MAX_CODE + 1],
        &stage.ml.norm[..ML_MAX_CODE + 1],
        ll_ct,
        of_ct,
        ml_ct,
        &mut stage.bit_scratch,
        out,
    );
    Ok(true)
}

/// Non-destructively encodes `seqs` into `out` using `scratch` (read-only) and `stage`,
/// allowing caller to commit FSE table updates only if `BlockType::Compressed` is emitted.
#[allow(dead_code)]
pub(crate) fn encode_sequences_staged(
    seqs: &[Sequence],
    rep: &mut [u32; 3],
    scratch: &SeqCompressScratch,
    encoded_buf: &mut Vec<CompactSeq>,
    stage: &mut SeqStagingScratch,
    out: &mut Vec<u8>,
) -> Result<bool, Error> {
    encode_sequences_staged_with_offvals(seqs, None, rep, scratch, encoded_buf, stage, out)
}

/// Encodes `seqs` (with resolved `rep` tracking) into `out` using reusable `scratch`
/// (zero heap allocations in steady state).
pub fn encode_sequences_with_scratch(
    seqs: &[Sequence],
    rep: &mut [u32; 3],
    scratch: &mut SeqCompressScratch,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let mut encoded_buf = std::mem::take(&mut scratch.encoded);
    let res = (|| {
        let mut ll_counts = [0u32; 64];
        let mut of_counts = [0u32; 32];
        let mut ml_counts = [0u32; 64];
        if !prepare_encoded_sequences_into(
            seqs,
            None,
            rep,
            &mut encoded_buf,
            out,
            &mut ll_counts,
            &mut of_counts,
            &mut ml_counts,
        )? {
            return Ok(());
        }

        let mut ll_norm = [0i16; LL_MAX_CODE + 1];
        let mut of_norm = [0i16; OF_MAX_CODE + 1];
        let mut ml_norm = [0i16; ML_MAX_CODE + 1];

        let ll_choice = choose_seq_mode(
            &ll_counts[..LL_MAX_CODE + 1],
            &PREDEFINED_LL_NORM,
            6,
            LL_ML_MAX_TABLELOG,
            scratch.ll_slot.has_prev,
            &scratch.ll_slot.prev_norm[..scratch.ll_slot.prev_len],
            scratch.ll_slot.prev_tlog,
            &mut scratch.ll_slot.ctable,
            &mut ll_norm,
        );
        commit_slot_choice(
            &mut scratch.ll_slot,
            ll_choice,
            &ll_norm,
            &PREDEFINED_LL_NORM,
            6,
        );
        let of_choice = choose_seq_mode(
            &of_counts[..OF_MAX_CODE + 1],
            &PREDEFINED_OF_NORM,
            5,
            OF_MAX_TABLELOG,
            scratch.of_slot.has_prev,
            &scratch.of_slot.prev_norm[..scratch.of_slot.prev_len],
            scratch.of_slot.prev_tlog,
            &mut scratch.of_slot.ctable,
            &mut of_norm,
        );
        commit_slot_choice(
            &mut scratch.of_slot,
            of_choice,
            &of_norm,
            &PREDEFINED_OF_NORM,
            5,
        );
        let ml_choice = choose_seq_mode(
            &ml_counts[..ML_MAX_CODE + 1],
            &PREDEFINED_ML_NORM,
            6,
            LL_ML_MAX_TABLELOG,
            scratch.ml_slot.has_prev,
            &scratch.ml_slot.prev_norm[..scratch.ml_slot.prev_len],
            scratch.ml_slot.prev_tlog,
            &mut scratch.ml_slot.ctable,
            &mut ml_norm,
        );
        commit_slot_choice(
            &mut scratch.ml_slot,
            ml_choice,
            &ml_norm,
            &PREDEFINED_ML_NORM,
            6,
        );

        let ll_ct = slot_ctable(
            ll_choice,
            &scratch.ll_slot.ctable,
            &scratch.ll_slot,
            predefined_ll_ctable_ref,
        );
        let of_ct = slot_ctable(
            of_choice,
            &scratch.of_slot.ctable,
            &scratch.of_slot,
            predefined_of_ctable_ref,
        );
        let ml_ct = slot_ctable(
            ml_choice,
            &scratch.ml_slot.ctable,
            &scratch.ml_slot,
            predefined_ml_ctable_ref,
        );

        let mut bit_scratch = std::mem::take(&mut scratch.bit_scratch);
        encode_sequences_bitstream(
            &encoded_buf[..seqs.len()],
            ll_choice,
            of_choice,
            ml_choice,
            &ll_norm,
            &of_norm,
            &ml_norm,
            ll_ct,
            of_ct,
            ml_ct,
            &mut bit_scratch,
            out,
        );
        scratch.bit_scratch = bit_scratch;
        Ok(())
    })();
    scratch.encoded = encoded_buf;
    res
}

/// Encodes `seqs` (with resolved `rep` tracking) into `out`, writing `Sequences_Section`.
pub fn encode_sequences(
    seqs: &[Sequence],
    rep: &mut [u32; 3],
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    let mut scratch = SeqCompressScratch::new();
    encode_sequences_with_scratch(seqs, rep, &mut scratch, out)
}
