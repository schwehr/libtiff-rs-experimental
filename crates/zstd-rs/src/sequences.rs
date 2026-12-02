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

const LL_PACKED_64: [u32; 64] = {
    let mut t = [0u32; 64];
    let mut i = 0usize;
    while i < 64 {
        let code = LL_CODE_TABLE[i] as usize;
        let extra = (i as u32) - LL_BASE[code];
        let bits = LL_EXTRA_BITS[code] as u32;
        t[i] = (code as u32) | (bits << 8) | (extra << 16);
        i += 1;
    }
    t
};

const ML_PACKED_128: [u32; 128] = {
    let mut t = [0u32; 128];
    let mut i = 0usize;
    while i < 128 {
        let code = ML_CODE_TABLE[i] as usize;
        let extra = ((i as u32) + 3) - ML_BASE[code];
        let bits = ML_EXTRA_BITS[code] as u32;
        t[i] = (code as u32) | (bits << 8) | (extra << 16);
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
        let p = LL_PACKED_64[ll as usize];
        return (p as u8, p >> 16, (p >> 8) as u8);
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
        let p = ML_PACKED_128[adj as usize];
        return (p as u8, p >> 16, (p >> 8) as u8);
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
#[allow(clippy::inline_always)]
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
#[repr(transparent)]
pub(crate) struct SeqSymbol(pub(crate) u64);

impl SeqSymbol {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    const fn from_parts(next_base: u16, nb_extra: u8, nb_bits: u8, base_val: u32) -> Self {
        let tot = ((nb_extra as u64) & 31) + ((nb_bits as u64) & 15);
        Self(
            ((nb_extra as u64) & 0xFF)
                | (((nb_bits as u64) & 15) << 8)
                | (tot << 16)
                | (((next_base as u64) & 511) << 23)
                | ((base_val as u64) << 32),
        )
    }

    #[inline]
    fn from_entry(entry: crate::fse::FseEntry, kind: SeqTableKind) -> Self {
        let code = usize::from(entry.symbol);
        let (nb_extra, base_val, flags) = match kind {
            SeqTableKind::Ll => {
                let c = code & 63;
                let eb = LL_EXTRA_64[c];
                let b = LL_BASE_64[c];
                let f = (u8::from(b > 15) << 5) | (u8::from(b > 28) << 6) | (u8::from(b > 48) << 7);
                (eb, b, f)
            }
            SeqTableKind::Of => {
                let f = if entry.symbol > 24 {
                    0xE0
                } else if entry.symbol > 22 {
                    0x80
                } else {
                    0
                };
                (entry.symbol, 1u32 << (code & 31), f)
            }
            SeqTableKind::Ml => {
                let c = code & 63;
                let eb = ML_EXTRA_64[c];
                let b = ML_BASE_64[c];
                let f = (if b > 32 { 0x60 } else { 0 }) | (u8::from(b > 51) << 7);
                (eb, b, f)
            }
        };
        let nb_bits = entry.nb_bits.min(9);
        Self::from_parts(entry.next_base, (nb_extra & 31) | flags, nb_bits, base_val)
    }

    #[cfg(test)]
    #[inline]
    const fn from_meta(meta: u32, base_val: u32) -> Self {
        Self::from_parts(
            (meta & 511) as u16,
            ((meta >> 13) & 31) as u8,
            ((meta >> 9) & 15) as u8,
            base_val,
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn next_base(self) -> usize {
        ((self.0 >> 23) & 511) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn nb_bits_u8(self) -> u8 {
        ((self.0 >> 8) & 15) as u8
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn nb_extra(self) -> u8 {
        (self.0 & 31) as u8
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn base_val(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[cfg(test)]
    #[inline]
    fn set_base_val(&mut self, v: u32) {
        self.0 = (self.0 & 0xFFFF_FFFF) | (u64::from(v) << 32);
    }

    #[cfg(test)]
    #[inline]
    fn set_nb_extra(&mut self, v: u8) {
        let nb = (self.0 >> 8) & 15;
        let eb = u64::from(v & 31);
        let tot = eb + nb;
        self.0 = (self.0 & !31 & !(0x7F << 16)) | eb | (tot << 16);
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

const fn make_kind_packed_64<const KIND: u8>() -> [u64; 64] {
    let mut out = [0u64; 64];
    let mut c = 0usize;
    while c < 64 {
        let (nb_extra, base_val, flags) = if KIND == 0 {
            let eb = LL_EXTRA_64[c];
            let b = LL_BASE_64[c];
            let f = (((b > 15) as u64) << 5) | (((b > 28) as u64) << 6) | (((b > 48) as u64) << 7);
            (eb, b, f)
        } else if KIND == 1 {
            let f = if c > 24 {
                0xE0u64
            } else if c > 22 {
                0x80u64
            } else {
                0
            };
            (c as u8, 1u32 << (c & 31), f)
        } else {
            let eb = ML_EXTRA_64[c];
            let b = ML_BASE_64[c];
            let f = (if b > 32 { 0x60u64 } else { 0 }) | (((b > 51) as u64) << 7);
            (eb, b, f)
        };
        let eb5 = (nb_extra as u64) & 31;
        out[c] = eb5 | flags | (eb5 << 16) | ((base_val as u64) << 32);
        c += 1;
    }
    out
}

#[inline]
fn ll_wide_counts(norm: &[i16], table_log: u8) -> (bool, bool) {
    let total = 1u32 << (table_log & 15);
    let mut wide = 0u32;
    for &c in norm.get(16..).unwrap_or(&[]) {
        wide += u32::from(c == -1) | (c.max(0) as u32);
    }
    (
        total >= 32 && wide * 12 >= total,
        total >= 32 && wide * 6 >= total,
    )
}

trait SeqSlotPolicy {
    const TABLE_KIND: SeqTableKind;
    const PACKED_64: [u64; 64];
    fn set_of_branchless(of_branchless: &mut bool, val: bool);
    fn clear_ll_wide(slot_flags: &mut u8);
    fn set_rle_flags(slot_flags: &mut u8, sym: u8);
}

struct SlotLl;
impl SlotLl {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_ll_wide(slot_flags: &mut u8, norm: &[i16], table_log: u8) {
        let (wide12, wide6) = ll_wide_counts(norm, table_log);
        let mut f = u8::from(wide12);
        let tl = table_log & 15;
        let total = 1u32 << tl;
        let start = if (f & 1) != 0 { 23 } else { 20 };
        let mut hi_pos = 0u32;
        let mut hi_m1 = 0u32;
        let mut hi49_pos = 0u32;
        let mut hi49_m1 = 0u32;
        for (idx, &c) in norm.iter().enumerate().skip(start) {
            let p = c.max(0) as u32;
            let m = u32::from(c == -1);
            hi_pos += p;
            hi_m1 += m;
            if idx >= 25 {
                hi49_pos += p;
                hi49_m1 += m;
            }
        }
        let hi32 = hi_pos + (hi_m1 >> 2);
        if total >= 32 && hi32 * 5 >= total {
            f |= 2;
        }
        let hi49 = hi49_pos + (hi49_m1 >> 2);
        if total >= 32 && hi49 * 4 >= total {
            f |= 8;
        }
        let c0 = norm.first().copied().unwrap_or(0);
        let z0 = u32::from(c0 == -1) | (c0.max(0) as u32);
        if total >= 32 && wide6 && z0 * 9 <= total * 4 {
            f |= 4;
        }
        if total >= 32 {
            let q = (((hi32 << 5) + (total >> 1)) >> tl).min(15) as u8;
            f |= q << 4;
        }
        *slot_flags = f;
    }
}
impl SeqSlotPolicy for SlotLl {
    const TABLE_KIND: SeqTableKind = SeqTableKind::Ll;
    const PACKED_64: [u64; 64] = make_kind_packed_64::<0>();
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_of_branchless(_of_branchless: &mut bool, _val: bool) {}
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clear_ll_wide(slot_flags: &mut u8) {
        *slot_flags = 0;
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_rle_flags(slot_flags: &mut u8, sym: u8) {
        *slot_flags = u8::from(sym == 0) << 2;
    }
}

struct SlotOf;
impl SeqSlotPolicy for SlotOf {
    const TABLE_KIND: SeqTableKind = SeqTableKind::Of;
    const PACKED_64: [u64; 64] = make_kind_packed_64::<1>();
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_of_branchless(of_branchless: &mut bool, val: bool) {
        *of_branchless = val;
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clear_ll_wide(_slot_flags: &mut u8) {}
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_rle_flags(_slot_flags: &mut u8, _sym: u8) {}
}

struct SlotMl;
impl SlotMl {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_ll_wide(slot_flags: &mut u8, norm: &[i16], table_log: u8) {
        let tl = table_log & 15;
        let total = 1u32 << tl;
        let mut hi_pos = 0u32;
        let mut hi_m1 = 0u32;
        let mut hi58_pos = 0u32;
        let mut hi58_m1 = 0u32;
        let mut hi35_pos = 0u32;
        let mut hi35_m1 = 0u32;
        for (idx, &c) in norm.iter().enumerate().skip(30) {
            let p = c.max(0) as u32;
            let m = u32::from(c == -1);
            hi_pos += p;
            hi_m1 += m;
            if idx >= 35 {
                hi35_pos += p;
                hi35_m1 += m;
            }
            if idx >= 39 {
                hi58_pos += p;
                hi58_m1 += m;
            }
        }
        let hi_ml = hi_pos + (hi_m1 >> 2);
        let hi_ml33 = hi35_pos + (hi35_m1 >> 2);
        let hi_ml58 = hi58_pos + (hi58_m1 >> 2);
        let mid = hi_ml.saturating_sub(hi_ml58);
        let mut f = if total >= 32 && (hi_ml * 9 >= total || (mid >= hi_ml58 && mid * 10 >= total))
        {
            4u8
        } else {
            0u8
        };
        if total >= 32 && hi_ml33 * 8 >= total {
            f |= 1u8;
        }
        if total >= 32 && ((hi_ml58 * 32 >= total && hi_ml * 18 >= total) || hi_ml * 16 >= total) {
            f |= 2u8;
        }
        if total >= 32 && hi_ml58 * 10 >= total {
            f |= 8u8;
        }
        if total >= 32 {
            let q = (((hi_ml << 5) + (total >> 1)) >> tl).min(15) as u8;
            f |= q << 4;
        }
        *slot_flags = f;
    }
}
impl SeqSlotPolicy for SlotMl {
    const TABLE_KIND: SeqTableKind = SeqTableKind::Ml;
    const PACKED_64: [u64; 64] = make_kind_packed_64::<2>();
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_of_branchless(_of_branchless: &mut bool, _val: bool) {}
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clear_ll_wide(slot_flags: &mut u8) {
        *slot_flags = 0;
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn set_rle_flags(slot_flags: &mut u8, _sym: u8) {
        *slot_flags = 0;
    }
}

#[cfg(test)]
#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_slice_from_normalized_core<K: SeqSlotPolicy>(
    dst: &mut [SeqSymbol; 512],
    norm: &[i16],
    table_log: u8,
) -> Result<(), Error> {
    let mut syms = [0u8; 512];
    fill_slice_from_normalized_with_packed_core(dst, &mut syms, norm, table_log, &K::PACKED_64)
}

#[allow(clippy::inline_always)]
#[inline(always)]
#[allow(clippy::cast_lossless)]
const fn build_fse_sb_lut() -> [u32; 2048] {
    let mut lut = [0u32; 2048];
    let mut tlog = 5u32;
    while tlog <= 9 {
        let base = 2048usize - (4usize << tlog);
        let table_size = 1u32 << tlog;
        let mask32 = table_size - 1;
        let lim = 2 * table_size;
        let mut ns = 0u32;
        while ns < lim {
            let nb = tlog - (ns | 1).ilog2();
            let sb = ((nb & 15) * 0x0001_0100) | (((ns << nb) & mask32) << 23);
            lut[base + (ns as usize)] = sb;
            ns += 1;
        }
        tlog += 1;
    }
    lut
}

static FSE_SB_LUT: [u32; 2048] = build_fse_sb_lut();

#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_slice_from_normalized_with_packed_core(
    dst: &mut [SeqSymbol; 512],
    syms: &mut [u8; 512],
    norm: &[i16],
    table_log: u8,
    packed_tbl: &[u64; 64],
) -> Result<(), Error> {
    if !(5..=9).contains(&table_log) || norm.len() > 64 {
        return Err(Error::Corruption("FSE tableLog out of bounds"));
    }
    let table_size = 1usize << table_log;
    let mut next_state = [0u16; 64];
    let mut high_threshold = table_size;
    let tl64 = u64::from(table_log & 15);
    let low_prob_add = (tl64 << 8) + (tl64 << 16);

    for (sym_idx, &c) in norm.iter().enumerate() {
        if c == -1 {
            high_threshold -= 1;
            let p = packed_tbl[sym_idx & 63];
            dst[high_threshold] = SeqSymbol(p + low_prob_add);
            next_state[sym_idx & 63] = 1;
        } else if c > 0 {
            next_state[sym_idx & 63] = c as u16;
        } else if c < -1 {
            return Err(Error::Corruption("invalid negative FSE normalized count"));
        }
    }

    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mask = (table_size - 1) & 511;
    let mut pos = 0usize;
    if high_threshold == table_size {
        let step2 = (step * 2) & mask;
        let step3 = (step * 3) & mask;
        let step4 = (step * 4) & mask;
        for (sym_idx, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            let s = sym_idx as u8;
            let mut rem = c as usize;
            while rem >= 4 {
                syms[pos & mask] = s;
                syms[(pos + step) & mask] = s;
                syms[(pos + step2) & mask] = s;
                syms[(pos + step3) & mask] = s;
                pos = (pos + step4) & mask;
                rem -= 4;
            }
            while rem > 0 {
                syms[pos & mask] = s;
                pos = (pos + step) & mask;
                rem -= 1;
            }
        }
    } else if high_threshold >= step {
        for (sym_idx, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            let s = sym_idx as u8;
            let mut rem = c as usize;
            while rem >= 4 {
                syms[pos & mask] = s;
                let n1 = (pos + step) & mask;
                let p1 = if n1 >= high_threshold {
                    (n1 + step) & mask
                } else {
                    n1
                };
                syms[p1 & mask] = s;
                let n2 = (p1 + step) & mask;
                let p2 = if n2 >= high_threshold {
                    (n2 + step) & mask
                } else {
                    n2
                };
                syms[p2 & mask] = s;
                let n3 = (p2 + step) & mask;
                let p3 = if n3 >= high_threshold {
                    (n3 + step) & mask
                } else {
                    n3
                };
                syms[p3 & mask] = s;
                let n4 = (p3 + step) & mask;
                pos = if n4 >= high_threshold {
                    (n4 + step) & mask
                } else {
                    n4
                };
                rem -= 4;
            }
            while rem > 0 {
                syms[pos & mask] = s;
                let n1 = (pos + step) & mask;
                pos = if n1 >= high_threshold {
                    (n1 + step) & mask
                } else {
                    n1
                };
                rem -= 1;
            }
        }
    } else {
        for (sym_idx, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            let s = sym_idx as u8;
            for _ in 0..c {
                syms[pos & mask] = s;
                pos = (pos + step) & mask;
                while pos >= high_threshold {
                    pos = (pos + step) & mask;
                }
            }
        }
    }

    let ht = high_threshold.min(table_size);
    let mut d_chunks = dst[..ht].chunks_exact_mut(4);
    let mut s_chunks = syms[..ht].chunks_exact(4);
    let tlog32 = u32::from(table_log);
    let lut_base = 2048usize - (4usize << tlog32);
    let lut_mask = (2usize << tlog32) - 1;
    for (dc, sc) in d_chunks.by_ref().zip(s_chunks.by_ref()) {
        let c0 = usize::from(sc[0]) & 63;
        let c1 = usize::from(sc[1]) & 63;
        let c2 = usize::from(sc[2]) & 63;
        let c3 = usize::from(sc[3]) & 63;
        let b0 = usize::from(next_state[c0]);
        let b1 = usize::from(next_state[c1]);
        let b2 = usize::from(next_state[c2]);
        let b3 = usize::from(next_state[c3]);
        let d01 = usize::from(c0 == c1);
        let d02 = usize::from(c0 == c2);
        let d12 = usize::from(c1 == c2);
        let d03 = usize::from(c0 == c3);
        let d13 = usize::from(c1 == c3);
        let d23 = usize::from(c2 == c3);
        let ns0 = b0;
        let ns1 = b1 + d01;
        let ns2 = b2 + d02 + d12;
        let ns3 = b3 + d03 + d13 + d23;
        next_state[c0] = (ns0 + 1) as u16;
        next_state[c1] = (ns1 + 1) as u16;
        next_state[c2] = (ns2 + 1) as u16;
        next_state[c3] = (ns3 + 1) as u16;
        dc[0] =
            SeqSymbol(packed_tbl[c0] + u64::from(FSE_SB_LUT[(lut_base + (ns0 & lut_mask)) & 2047]));
        dc[1] =
            SeqSymbol(packed_tbl[c1] + u64::from(FSE_SB_LUT[(lut_base + (ns1 & lut_mask)) & 2047]));
        dc[2] =
            SeqSymbol(packed_tbl[c2] + u64::from(FSE_SB_LUT[(lut_base + (ns2 & lut_mask)) & 2047]));
        dc[3] =
            SeqSymbol(packed_tbl[c3] + u64::from(FSE_SB_LUT[(lut_base + (ns3 & lut_mask)) & 2047]));
    }
    for (d, &sym) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
    {
        let code = usize::from(sym) & 63;
        let ns = usize::from(next_state[code]);
        next_state[code] = (ns + 1) as u16;
        *d = SeqSymbol(
            packed_tbl[code] + u64::from(FSE_SB_LUT[(lut_base + (ns & lut_mask)) & 2047]),
        );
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

#[inline]
fn of_branchless_from_norm(norm: &[i16], table_log: u8) -> bool {
    let total = 1u32 << (table_log & 15);
    let c0 = norm.first().copied().unwrap_or(0);
    let c1 = norm.get(1).copied().unwrap_or(0);
    let n0 = u32::from(c0 == -1) | (c0.max(0) as u32);
    let n1 = u32::from(c1 == -1) | (c1.max(0) as u32);
    let rep = n0 + n1;
    total >= 16 && rep * 7 >= total * 2 && rep * 5 <= total * 4
}

fn of_branchless_from_slice(slice: &[SeqSymbol], table_log: u8) -> bool {
    let n = 1usize << table_log.min(8);
    let mut rep = 0u32;
    for sym in &slice[..n] {
        if sym.base_val() <= 2 {
            rep += 1;
        }
    }
    let total = n as u32;
    n >= 16 && rep * 3 >= total && rep * 3 <= total * 2
}

/// Allocation-free sequence decoding table holder across blocks in a frame.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct FastSeqTables {
    ll_contents: SlotContents,
    of_contents: SlotContents,
    ml_contents: SlotContents,
    ll_valid: bool,
    of_valid: bool,
    ml_valid: bool,
    of_branchless: bool,
    ll_flags: u8,
    ml_flags: u8,
    ll_tlog: u8,
    of_tlog: u8,
    ml_tlog: u8,
    table: Box<[SeqSymbol; 1536]>,
    syms_scratch: [u8; 512],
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
            of_branchless: false,
            ll_flags: 0,
            ml_flags: 0,
            ll_tlog: 0,
            of_tlog: 0,
            ml_tlog: 0,
            table: Box::new([SeqSymbol::default(); 1536]),
            syms_scratch: [0u8; 512],
            fse_scratch: FseTable::empty(),
        }
    }

    pub(crate) fn reset(&mut self, dict_tables: Option<&SequenceTables>) {
        self.ll_valid = false;
        self.of_valid = false;
        self.ml_valid = false;
        self.of_branchless = false;
        self.ll_flags = 0;
        self.ml_flags = 0;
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
                self.of_branchless = of_branchless_from_slice(slice, self.of_tlog);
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
fn update_all_fast_slots_core(
    src: &[u8],
    pos: &mut usize,
    ll_mode: SeqMode,
    of_mode: SeqMode,
    ml_mode: SeqMode,
    tables: &mut FastSeqTables,
) -> Result<(u8, u8, u8), Error> {
    let modes = [ll_mode, of_mode, ml_mode];
    let max_syms = [LL_MAX_CODE, OF_MAX_CODE, ML_MAX_CODE];
    let max_tlogs = [LL_ML_MAX_TABLELOG, OF_MAX_TABLELOG, LL_ML_MAX_TABLELOG];
    let packed_tbls = [&SlotLl::PACKED_64, &SlotOf::PACKED_64, &SlotMl::PACKED_64];
    let table_kinds = [SeqTableKind::Ll, SeqTableKind::Of, SeqTableKind::Ml];
    let mut out_tlogs = [0u8; 3];

    for idx in 0..3usize {
        let mode = modes[idx];
        let base = idx * 512;
        let slot_slice: &mut [SeqSymbol; 512] =
            (&mut tables.table[base..base + 512]).try_into().unwrap();
        let (contents, valid, tlog) = match idx {
            0 => (
                &mut tables.ll_contents,
                &mut tables.ll_valid,
                &mut tables.ll_tlog,
            ),
            1 => (
                &mut tables.of_contents,
                &mut tables.of_valid,
                &mut tables.of_tlog,
            ),
            _ => (
                &mut tables.ml_contents,
                &mut tables.ml_valid,
                &mut tables.ml_tlog,
            ),
        };
        match mode {
            SeqMode::Repeat => {
                if !*valid {
                    return Err(Error::Corruption(
                        "repeat FSE sequence mode with no previous table",
                    ));
                }
                out_tlogs[idx] = *tlog;
            }
            SeqMode::Predefined => {
                let p = match idx {
                    0 => predefined_ll_seq_ref(),
                    1 => predefined_of_seq_ref(),
                    _ => predefined_ml_seq_ref(),
                };
                if *contents != SlotContents::Predef {
                    let n = 1usize << p.table_log;
                    slot_slice[..n].copy_from_slice(&p.entries[..n]);
                    *contents = SlotContents::Predef;
                }
                if idx == 0 {
                    tables.ll_flags = 0;
                } else if idx == 1 {
                    tables.of_branchless = false;
                } else {
                    tables.ml_flags = 0;
                }
                *tlog = p.table_log;
                *valid = true;
                out_tlogs[idx] = *tlog;
            }
            SeqMode::Rle => {
                let &sym = src.get(*pos).ok_or(Error::UnexpectedEof)?;
                *pos += 1;
                if usize::from(sym) > max_syms[idx] {
                    return Err(Error::Corruption("RLE sequence symbol exceeds max code"));
                }
                slot_slice[0] = SeqSymbol::from_entry(
                    crate::fse::FseEntry {
                        next_base: 0,
                        symbol: sym,
                        nb_bits: 0,
                    },
                    table_kinds[idx],
                );
                if idx == 0 {
                    SlotLl::set_rle_flags(&mut tables.ll_flags, sym);
                } else if idx == 1 {
                    tables.of_branchless = false;
                } else {
                    SlotMl::set_rle_flags(&mut tables.ml_flags, sym);
                }
                *contents = SlotContents::Custom;
                *tlog = 0;
                *valid = true;
                out_tlogs[idx] = 0;
            }
            SeqMode::FseCompressed => {
                let mut norm = [0i16; 64];
                let (used, norm_len, table_log) = crate::fse::decode_ncount_core_prezeroed_active(
                    &src[*pos..],
                    max_syms[idx],
                    max_tlogs[idx],
                    &mut norm,
                )?;
                *pos += used;
                fill_slice_from_normalized_with_packed_core(
                    slot_slice,
                    &mut tables.syms_scratch,
                    &norm[..norm_len],
                    table_log,
                    packed_tbls[idx],
                )?;
                if idx == 0 {
                    SlotLl::set_ll_wide(&mut tables.ll_flags, &norm[..norm_len], table_log);
                } else if idx == 1 {
                    tables.of_branchless = of_branchless_from_norm(&norm[..norm_len], table_log);
                } else {
                    SlotMl::set_ll_wide(&mut tables.ml_flags, &norm[..norm_len], table_log);
                }
                *contents = SlotContents::Custom;
                *tlog = table_log;
                *valid = true;
                out_tlogs[idx] = table_log;
            }
        }
    }
    Ok((out_tlogs[0], out_tlogs[1], out_tlogs[2]))
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn update_all_fast_slots_non_fse(
    src: &[u8],
    pos: &mut usize,
    ll_mode: SeqMode,
    of_mode: SeqMode,
    ml_mode: SeqMode,
    tables: &mut FastSeqTables,
) -> Result<(u8, u8, u8), Error> {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn slot_non_fse<K: SeqSlotPolicy>(
        src: &[u8],
        pos: &mut usize,
        mode: SeqMode,
        max_sym: usize,
        predef: fn() -> &'static SeqFastTable,
        slot_slice: &mut [SeqSymbol; 512],
        contents: &mut SlotContents,
        valid: &mut bool,
        tlog: &mut u8,
        of_branchless: &mut bool,
        slot_flags: &mut u8,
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
                K::set_of_branchless(of_branchless, false);
                K::clear_ll_wide(slot_flags);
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
                slot_slice[0] = SeqSymbol::from_entry(
                    crate::fse::FseEntry {
                        next_base: 0,
                        symbol: sym,
                        nb_bits: 0,
                    },
                    K::TABLE_KIND,
                );
                K::set_of_branchless(of_branchless, false);
                K::set_rle_flags(slot_flags, sym);
                *contents = SlotContents::Custom;
                *tlog = 0;
                *valid = true;
                Ok(0)
            }
            SeqMode::FseCompressed => unreachable!(),
        }
    }
    let mut dummy_b = false;
    let mut dummy_f = 0u8;
    let ll_tlog = slot_non_fse::<SlotLl>(
        src,
        pos,
        ll_mode,
        LL_MAX_CODE,
        predefined_ll_seq_ref,
        (&mut tables.table[0..512]).try_into().unwrap(),
        &mut tables.ll_contents,
        &mut tables.ll_valid,
        &mut tables.ll_tlog,
        &mut dummy_b,
        &mut tables.ll_flags,
    )?;
    let of_tlog = slot_non_fse::<SlotOf>(
        src,
        pos,
        of_mode,
        OF_MAX_CODE,
        predefined_of_seq_ref,
        (&mut tables.table[512..1024]).try_into().unwrap(),
        &mut tables.of_contents,
        &mut tables.of_valid,
        &mut tables.of_tlog,
        &mut tables.of_branchless,
        &mut dummy_f,
    )?;
    let ml_tlog = slot_non_fse::<SlotMl>(
        src,
        pos,
        ml_mode,
        ML_MAX_CODE,
        predefined_ml_seq_ref,
        (&mut tables.table[1024..1536]).try_into().unwrap(),
        &mut tables.ml_contents,
        &mut tables.ml_valid,
        &mut tables.ml_tlog,
        &mut dummy_b,
        &mut tables.ml_flags,
    )?;
    Ok((ll_tlog, of_tlog, ml_tlog))
}

#[cold]
#[inline(never)]
fn update_all_fast_slots_scalar(
    src: &[u8],
    pos: &mut usize,
    ll_mode: SeqMode,
    of_mode: SeqMode,
    ml_mode: SeqMode,
    tables: &mut FastSeqTables,
) -> Result<(u8, u8, u8), Error> {
    update_all_fast_slots_core(src, pos, ll_mode, of_mode, ml_mode, tables)
}

#[inline(never)]
fn update_all_fast_slots_at(
    level: tiff_simd::SimdLevel,
    src: &[u8],
    pos: &mut usize,
    ll_mode: SeqMode,
    of_mode: SeqMode,
    ml_mode: SeqMode,
    tables: &mut FastSeqTables,
) -> Result<(u8, u8, u8), Error> {
    if matches!(ll_mode, SeqMode::Repeat)
        && matches!(of_mode, SeqMode::Repeat)
        && matches!(ml_mode, SeqMode::Repeat)
        && tables.ll_valid
        && tables.of_valid
        && tables.ml_valid
    {
        return Ok((tables.ll_tlog, tables.of_tlog, tables.ml_tlog));
    }
    if matches!(ll_mode, SeqMode::FseCompressed)
        || matches!(of_mode, SeqMode::FseCompressed)
        || matches!(ml_mode, SeqMode::FseCompressed)
    {
        tiff_simd::dispatch_fast_ctx_with_level(
            level,
            (src, pos, ll_mode, of_mode, ml_mode, tables),
            |(src, pos, ll_mode, of_mode, ml_mode, tables)| {
                update_all_fast_slots_core(src, pos, ll_mode, of_mode, ml_mode, tables)
            },
            |(src, pos, ll_mode, of_mode, ml_mode, tables)| {
                update_all_fast_slots_scalar(src, pos, ll_mode, of_mode, ml_mode, tables)
            },
        )
    } else {
        update_all_fast_slots_non_fse(src, pos, ll_mode, of_mode, ml_mode, tables)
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

#[inline]
fn check_decode_write_limit(
    new_total: usize,
    dst_len: usize,
    limit: OutputLimit,
) -> Result<(), Error> {
    check_output_limit(new_total, limit)?;
    if new_total > dst_len {
        return Err(Error::DstTooSmall {
            needed: new_total,
            available: dst_len,
        });
    }
    Ok(())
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
fn copy_match_exact(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    if offset == 0 || offset > pos || pos + ml > dst.len() {
        return;
    }
    let src = pos - offset;
    if offset >= ml {
        dst.copy_within(src..src + ml, pos);
    } else if offset == 1 {
        let b = dst[src];
        dst[pos..pos + ml].fill(b);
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
    branchless_rep: bool,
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

#[cfg(test)]
#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_lt8_inline(dst: &mut [u8], new_out: usize, offset: usize, ml: usize) {
    debug_assert!(offset > 0 && offset < 8);
    let w: &mut [u8; 40] = (&mut dst[new_out - 8..new_out + 32]).try_into().unwrap();
    let o = offset;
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
        let p = usize::from([8u8, 8, 8, 9, 8, 10, 12, 14][o]);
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

#[cfg(test)]
#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_match_lt16(w: &mut [u8], new_out: usize, offset: usize, ml_s: usize) {
    if offset >= 8 {
        let (past, cur) = w.split_at_mut(new_out);
        let q0 = u64::from_le_bytes(past[past.len() - offset..][..8].try_into().unwrap());
        cur[..8].copy_from_slice(&q0.to_le_bytes());
        if ml_s > 8 {
            let tail8 = u64::from_le_bytes(past[past.len() - 8..].try_into().unwrap());
            let sh = (16 - offset) << 3;
            let q1 = ((u128::from(tail8) | (u128::from(q0) << 64)) >> sh) as u64;
            cur[8..16].copy_from_slice(&q1.to_le_bytes());
            if ml_s > 16 {
                let w01 = u128::from(q0) | (u128::from(q1) << 64);
                let q2 = (w01 >> sh) as u64;
                cur[16..24].copy_from_slice(&q2.to_le_bytes());
                if ml_s > 24 {
                    let w12 = u128::from(q1) | (u128::from(q2) << 64);
                    let q3 = (w12 >> sh) as u64;
                    cur[24..32].copy_from_slice(&q3.to_le_bytes());
                }
            }
        }
    } else {
        copy_lt8_inline(w, new_out, offset, ml_s.min(32));
    }
}

#[cold]
#[inline(never)]
fn err_seq_offset() -> Error {
    err_corrupt("sequence offset out of range")
}

trait WinPolicy {
    fn window_oob(offset: usize, window_usize: usize) -> bool;
    fn max_off(new_out: usize, window_usize: usize) -> usize;
}

struct WinBounded;
impl WinPolicy for WinBounded {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn window_oob(offset: usize, window_usize: usize) -> bool {
        offset.wrapping_sub(1) >= window_usize
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_off(new_out: usize, window_usize: usize) -> usize {
        window_usize.min(new_out)
    }
}

struct WinUnbounded;
impl WinPolicy for WinUnbounded {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn window_oob(offset: usize, _window_usize: usize) -> bool {
        offset == 0
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_off(new_out: usize, _window_usize: usize) -> usize {
        new_out
    }
}

trait RepModePolicy {
    fn resolve_and_update(offset_val: u32, ll_m: usize, r0: u32, r12: u64) -> (u32, u64);
}

struct RepBranchless;
impl RepModePolicy for RepBranchless {
    #[allow(clippy::inline_always, clippy::needless_bitwise_bool)]
    #[inline(always)]
    fn resolve_and_update(offset_val: u32, ll_m: usize, r0: u32, r12: u64) -> (u32, u64) {
        let is_new = offset_val > 3;
        let rep_idx = offset_val
            .wrapping_sub(1)
            .wrapping_add(u32::from(ll_m == 0))
            & 3;
        let r1 = r12 as u32;
        let r2 = (r12 >> 32) as u32;
        let o01 = core::hint::select_unpredictable((rep_idx & 1) == 0, r0, r1);
        let o23 = core::hint::select_unpredictable(rep_idx == 2, r2, r0.wrapping_sub(1));
        let rep_off = core::hint::select_unpredictable(rep_idx < 2, o01, o23);
        let off = core::hint::select_unpredictable(is_new, offset_val.wrapping_sub(3), rep_off);
        let nr1 = core::hint::select_unpredictable((!is_new) & (rep_idx == 0), r1, r0);
        let nr2 = core::hint::select_unpredictable((!is_new) & (rep_idx <= 1), r2, r1);
        (off, u64::from(nr1) | (u64::from(nr2) << 32))
    }
}

struct RepBranched;
impl RepModePolicy for RepBranched {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn resolve_and_update(offset_val: u32, ll_m: usize, r0: u32, r12: u64) -> (u32, u64) {
        if offset_val > 3 {
            (offset_val.wrapping_sub(3), (r12 << 32) | u64::from(r0))
        } else {
            core::hint::cold_path();
            let rep_idx = offset_val
                .wrapping_sub(1)
                .wrapping_add(u32::from(ll_m == 0))
                & 3;
            let r1 = r12 as u32;
            let r2 = (r12 >> 32) as u32;
            let o01 = core::hint::select_unpredictable((rep_idx & 1) == 0, r0, r1);
            let o23 = core::hint::select_unpredictable(rep_idx == 2, r2, r0.wrapping_sub(1));
            let off = core::hint::select_unpredictable(rep_idx < 2, o01, o23);
            let pushed = (r12 << 32) | u64::from(r0);
            let swap12 = r12 ^ u64::from((r12 as u32) ^ r0);
            let rep12 = core::hint::select_unpredictable(rep_idx == 1, swap12, pushed);
            let nr12 = core::hint::select_unpredictable(rep_idx == 0, r12, rep12);
            (off, nr12)
        }
    }
}

#[cfg(test)]
trait SlowResumePolicy {
    fn can_resume(
        tbl: &[SeqSymbol; 1536],
        ll_state: usize,
        ml_state: usize,
        of_state: usize,
        bslice_len: usize,
        rem_dst: usize,
        lits_len: usize,
    ) -> bool;
}

#[cfg(test)]
struct SlowForGeneral;
#[cfg(test)]
impl SlowResumePolicy for SlowForGeneral {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn can_resume(
        _tbl: &[SeqSymbol; 1536],
        _ll_state: usize,
        _ml_state: usize,
        _of_state: usize,
        bslice_len: usize,
        rem_dst: usize,
        lits_len: usize,
    ) -> bool {
        bslice_len >= 22 && rem_dst >= 48 && lits_len >= 32
    }
}

#[cfg(test)]
struct SlowForSmall<const WIDE_LL: bool>;
#[cfg(test)]
impl<const WIDE_LL: bool> SlowResumePolicy for SlowForSmall<WIDE_LL> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn can_resume(
        tbl: &[SeqSymbol; 1536],
        ll_state: usize,
        ml_state: usize,
        of_state: usize,
        bslice_len: usize,
        rem_dst: usize,
        lits_len: usize,
    ) -> bool {
        let ll_next = tbl[ll_state & 511].base_val() as usize;
        let ml_next = tbl[1024 + (ml_state & 511)].base_val();
        let of_next_eb = tbl[512 + (of_state & 511)].nb_extra();
        let max_ll = if WIDE_LL { 28 } else { 15 };
        let min_lits = if WIDE_LL { 64 } else { 48 };
        ll_next <= max_ll
            && ml_next <= 32
            && of_next_eb <= 24
            && bslice_len >= 16
            && rem_dst >= 64
            && (lits_len >= min_lits || (ll_next == 0 && lits_len >= 32))
    }
}

#[cfg(test)]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_small_scalar<W: WinPolicy, R: RepModePolicy, const WIDE_LL: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    exec_fast_arm_small_core::<W, R, WIDE_LL>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
}

#[cfg(test)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_small_at<W: WinPolicy, R: RepModePolicy, const WIDE_LL: bool>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (dst, lits_ref, bslice_ref, tbl, window_usize, st),
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_small_core::<W, R, WIDE_LL>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_arm_small_scalar::<W, R, WIDE_LL>(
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

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_arm_small_loop<W: WinPolicy, R: RepModePolicy, const WIDE_LL: bool>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    let mut short_runs = 0u32;
    loop {
        let before = st.rem_seq;
        let rc = exec_fast_arm_small_at::<W, R, WIDE_LL>(
            level,
            dst,
            lits_ref,
            bslice_ref,
            tbl,
            window_usize,
            st,
        );

        if rc == 0 {
            return Ok(st.rem_seq >= 2
                && bslice_ref.len() >= 22
                && lits_ref.len() >= 32
                && dst.len().saturating_sub(st.out_p) >= 48);
        }
        if rc == 2 {
            return Err(err_seq_offset());
        }
        let consumed = before - st.rem_seq;
        if consumed >= 8 {
            short_runs = short_runs.saturating_sub(4);
        } else if !WIDE_LL && lits_ref.len() < 48 {
            // Near end of literals, keep ll==0 batches in SMALL instead of falling back to general.
        } else if consumed <= 1 {
            short_runs = short_runs.saturating_add(4);
        } else {
            short_runs = short_runs.saturating_add(2);
        }
        if short_runs >= 64 {
            return Ok(true);
        }
        let ok = exec_slow_step_no_dict_step::<W, SlowForSmall<WIDE_LL>>(
            dst,
            lits_ref,
            bslice_ref,
            tbl,
            window_usize,
            st,
        )?;
        if !ok {
            return Ok(false);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::inline_always,
    clippy::needless_bitwise_bool,
    clippy::too_many_arguments
)]
#[inline(always)]
fn exec_fast_arm_small_core<W: WinPolicy, R: RepModePolicy, const WIDE_LL: bool>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    let mut bs = *bslice_ref;
    let lits = *lits_ref;
    let lits_len = lits.len();
    let dst_len = dst.len();
    let max_lits = if WIDE_LL { 64usize } else { 48usize };
    let max_lit_step = if WIDE_LL { 32usize } else { 16usize };
    let max_dst_slack = 64usize;
    let out_sh = 6usize;
    if st.out_p < 16
        || !(max_dst_slack..=(1usize << 28)).contains(&dst_len)
        || st.out_p > dst_len - max_dst_slack
        || !(16..=(1usize << 20)).contains(&bs.len())
        || lits_len > (1usize << 20)
        || st.rem_seq <= 1
        || st.rem_seq > 131_072
    {
        return 0;
    }
    let max_out_p = dst_len - max_dst_slack;
    let mut rem_seq = st.rem_seq;
    let mut s_ll = st.ll_state & 511;
    let mut s_ml = st.ml_state & 511;
    let mut s_of = st.of_state & 511;
    let mut bcons = st.bcons & 7;
    let mut bc = st.bc;
    let mut out_p = st.out_p;
    let mut lit_pos = 0usize;
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut exit_reason = 0u8;
    let mask_bad: u64 = if WIDE_LL { 0x40 } else { 0x20 };
    let ll_bad_bit: u64 = mask_bad;

    while rem_seq >= 2 && bs.len() >= 16 && lits_len - lit_pos >= 32 && out_p <= max_out_p {
        let fast_lits = lits_len - lit_pos >= max_lits;
        let ll_mask: u64 = if fast_lits {
            ll_bad_bit
        } else {
            ll_bad_bit | 0xFFFF_FFFF_0000_0000
        };
        let iters = if fast_lits {
            (rem_seq - 1)
                .min((bs.len() - 8) >> 3)
                .min((lits_len - lit_pos - (max_lits - max_lit_step)) / max_lit_step)
                .min(((max_out_p - out_p) >> out_sh) + 1)
        } else {
            (rem_seq - 1)
                .min((bs.len() - 8) >> 3)
                .min(((max_out_p - out_p) >> out_sh) + 1)
        };
        let mut left = iters;
        while left > 0 {
            let ll_u = tbl[s_ll & 511].0;
            let ml_u = tbl[1024 + (s_ml & 511)].0;
            let of_u = tbl[512 + (s_of & 511)].0;
            if ((ll_u & ll_mask) | ((ml_u | of_u) & mask_bad)) != 0 {
                core::hint::cold_path();
                exit_reason = 1;
                break;
            }
            let of_eb = (of_u & 31) as u32;
            let ll_eb = if WIDE_LL { (ll_u & 7) as u32 } else { 0 };
            let ll = (ll_u >> 32) as usize;
            let w_bc = bc.wrapping_shl(bcons);
            let offset_val = ((of_u >> 32) as u32) | (((w_bc >> 1) >> (63 - of_eb)) as u32);
            let (ml_m, s_eb) = ((((ml_u >> 32) as usize).wrapping_sub(1) & 31) + 1, of_eb);
            let (ll_m, ll_nonzero, q0_rel) = if WIDE_LL {
                let ll_extra = ((w_bc.wrapping_shl(s_eb) >> 1) >> (63 - ll_eb)) as usize;
                let ll_m = (ll + ll_extra) & 31;
                (ll_m, usize::from(ll != 0), s_eb + ll_eb)
            } else {
                let ll_m = ll & 15;
                (ll_m, usize::from(ll_m != 0), s_eb)
            };

            let ll_nb = ((ll_u >> 8) & 15) as u32;
            let ml_nb = ((ml_u >> 8) & 15) as u32;
            let of_nb = ((of_u >> 8) & 15) as u32;
            let w_fse = w_bc.wrapping_shl(q0_rel);
            let nb_01 = ll_nb + ml_nb;
            s_ll = ((((ll_u >> 23) & 511) + ((w_fse >> 1) >> (63 - ll_nb))) as usize) & 511;
            s_ml = ((((ml_u >> 23) & 511) + ((w_fse.wrapping_shl(ll_nb) >> 1) >> (63 - ml_nb)))
                as usize)
                & 511;
            s_of = ((((of_u >> 23) & 511) + ((w_fse.wrapping_shl(nb_01) >> 1) >> (63 - of_nb)))
                as usize)
                & 511;
            let tot = ((ll_u.wrapping_add(ml_u).wrapping_add(of_u) >> 16) & 0x7F) as u32;
            let q3 = bcons + tot;
            bcons = q3 & 7;
            let step = (q3 >> 3) & 7;
            let nbs = bs.len() - (step as usize);
            bs = &bs[..nbs];
            let bc_bytes: [u8; 8] = bs[nbs - 8..].try_into().unwrap();
            bc = u64::from_le_bytes(bc_bytes);

            let out_u = out_p;
            let new_out = out_u + ll_m;
            let (offset32, nr12) = R::resolve_and_update(offset_val, ll_nonzero, r0, r12);
            let offset = offset32 as usize;
            let Some(m_off) = new_out.checked_sub(offset) else {
                core::hint::cold_path();
                exit_reason = 2;
                break;
            };
            if W::window_oob(offset, window_usize) {
                core::hint::cold_path();
                exit_reason = 2;
                break;
            }
            r0 = offset32;
            r12 = nr12;

            let next_out_p = new_out + ml_m;
            if WIDE_LL {
                let lc0: [u8; 32] = lits[lit_pos..lit_pos + 32].try_into().unwrap();
                let d0: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                *d0 = lc0;
            } else {
                let lc0: [u8; 16] = lits[lit_pos..lit_pos + 16].try_into().unwrap();
                let d0: &mut [u8; 16] = (&mut dst[out_u..out_u + 16]).try_into().unwrap();
                *d0 = lc0;
            }
            if offset >= 32 {
                let (past, cur) = dst.split_at_mut(new_out);
                let c0: [u8; 32] = past[m_off..m_off + 32].try_into().unwrap();
                let d0: &mut [u8; 32] = (&mut cur[..32]).try_into().unwrap();
                *d0 = c0;
            } else if offset >= 16 {
                let (past, cur) = dst.split_at_mut(new_out);
                let c0: [u8; 16] = past[m_off..m_off + 16].try_into().unwrap();
                let d0: &mut [u8; 16] = (&mut cur[..16]).try_into().unwrap();
                *d0 = c0;
                if ml_m > 16 {
                    let (past2, cur2) = dst.split_at_mut(new_out + 16);
                    let c1: [u8; 16] = past2[m_off + 16..m_off + 32].try_into().unwrap();
                    let d1: &mut [u8; 16] = (&mut cur2[..16]).try_into().unwrap();
                    *d1 = c1;
                }
            } else {
                let win48: &mut [u8; 48] =
                    (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
                copy_match_lt16_win48(win48, offset, ml_m > 16);
            }
            lit_pos += ll_m;
            out_p = next_out_p;
            left -= 1;
        }
        let done = iters - left;
        rem_seq -= done;
        if exit_reason != 1 {
            if done < iters {
                break;
            }
            continue;
        }
        break;
    }

    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = s_ll & 511;
    st.ml_state = s_ml & 511;
    st.of_state = s_of & 511;
    st.bcons = bcons & 7;
    st.bc = bc;
    st.r0 = r0;
    st.r12 = r12;
    *bslice_ref = bs;
    *lits_ref = lits.get(lit_pos..).unwrap_or_default();
    exit_reason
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

#[cfg(test)]
#[cold]
#[inline(never)]
fn copy_match_slow(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    copy_match_fast(dst, pos, offset, ml);
}

#[cfg(test)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_slow_step_no_dict_step<W: WinPolicy, S: SlowResumePolicy>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
    exec_slow_step_no_dict_inner::<W, S>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
}

#[cfg(test)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn exec_slow_step_no_dict_inner<W: WinPolicy, S: SlowResumePolicy>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> Result<bool, Error> {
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

    while rem_seq > 0
        && bslice.len() >= 16
        && out_p <= dst.len()
        && dst.len() - out_p >= 48
        && lits.len() >= 32
    {
        let ll_sym = tbl[ll_state & 511];
        let of_sym = tbl[512 + (of_state & 511)];
        let ml_sym = tbl[1024 + (ml_state & 511)];
        let of_eb = u32::from(of_sym.nb_extra());
        if of_eb > 24 {
            break;
        }
        let ll = ll_sym.base_val() as usize;
        let ml = ml_sym.base_val() as usize;
        let ll_eb = u32::from(ll_sym.nb_extra());
        let ml_eb = u32::from(ml_sym.nb_extra());
        let p_of = bcons + of_eb;
        let of_base = of_sym.base_val();
        let of_extra = (bc.rotate_left(p_of) as u32) & of_base.wrapping_sub(1);
        let p_ml = p_of + ml_eb;
        let ml_extra = (bc.rotate_left(p_ml) as u32) & ((1u32 << (ml_eb & 31)) - 1);
        let p_ll = p_ml + ll_eb;
        let ll_extra = (bc.rotate_left(p_ll) as u32) & ((1u32 << (ll_eb & 31)) - 1);

        let ll_real = ll + (ll_extra as usize);
        let ml_real = ml + (ml_extra as usize);
        let new_out = out_p + ll_real;
        if lits.len() < ll_real + 32 || new_out > dst.len() || dst.len() - new_out < ml_real.max(48)
        {
            break;
        }
        let offset_val = of_base | of_extra;
        let (offset32, next_r12) = RepBranched::resolve_and_update(offset_val, ll_real, r0, r12);
        let offset = offset32 as usize;
        let next_r0 = offset32;

        let max_offset = W::max_off(new_out, window_usize);
        if offset == 0 || offset > max_offset {
            return Err(err_seq_offset());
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

        let ll_nb = u32::from(ll_sym.nb_bits_u8());
        let ml_nb = u32::from(ml_sym.nb_bits_u8());
        let of_nb = u32::from(of_sym.nb_bits_u8());
        let q1 = q0 + ll_nb;
        let q2 = q1 + ml_nb;
        let q3 = q2 + of_nb;
        let next_ll_state =
            ll_sym.next_base() + ((bc.rotate_left(q1) as usize) & ((1usize << ll_nb) - 1));
        let next_ml_state =
            ml_sym.next_base() + ((bc.rotate_left(q2) as usize) & ((1usize << ml_nb) - 1));
        let next_of_state =
            of_sym.next_base() + ((bc.rotate_left(q3) as usize) & ((1usize << of_nb) - 1));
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

        if ll_real > 16 {
            let lc: [u8; 32] = lits[..32].try_into().unwrap();
            dst[out_p..out_p + 32].copy_from_slice(&lc);
            if ll_real > 32 {
                dst[out_p + 32..out_p + ll_real].copy_from_slice(&lits[32..ll_real]);
            }
        } else {
            let lc0: [u8; 16] = lits[..16].try_into().unwrap();
            dst[out_p..out_p + 16].copy_from_slice(&lc0);
        }
        lits = &lits[ll_real..];
        if new_out + ml_real + 32 <= dst.len() {
            let limit = new_out + ml_real;
            let w = &mut dst[..limit + 32];
            if offset >= 32 {
                let (past, cur) = w.split_at_mut(new_out);
                let c0: [u8; 32] = past[past.len() - offset..][..32].try_into().unwrap();
                cur[..32].copy_from_slice(&c0);
                if ml_real > 32 {
                    let (past2, cur2) = w.split_at_mut(new_out + 32);
                    let c1: [u8; 32] = past2[past2.len() - offset..][..32].try_into().unwrap();
                    cur2[..32].copy_from_slice(&c1);
                    if ml_real > 64 {
                        if offset >= ml_real {
                            w.copy_within(
                                new_out + 64 - offset..new_out + ml_real - offset,
                                new_out + 64,
                            );
                        } else {
                            let mut dp = new_out + 64;
                            while dp < limit {
                                let (past, cur) = w.split_at_mut(dp);
                                let c: [u8; 32] =
                                    past[past.len() - offset..][..32].try_into().unwrap();
                                cur[..32].copy_from_slice(&c);
                                dp += 32;
                            }
                        }
                    }
                }
            } else {
                let (mut dp, back) = if offset >= 16 {
                    let (past, cur) = w.split_at_mut(new_out);
                    let c0: [u8; 16] = past[past.len() - offset..][..16].try_into().unwrap();
                    cur[..16].copy_from_slice(&c0);
                    (new_out + 16, offset)
                } else if new_out >= 8 {
                    copy_match_lt16(w, new_out, offset, ml_real.min(32));
                    (new_out + 32, usize::from(PERIOD_LT32[offset & 15]).max(16))
                } else {
                    copy_match_slow(w, new_out, offset, ml_real);
                    (limit, 16)
                };
                while dp < limit {
                    let (past, cur) = w.split_at_mut(dp);
                    let c: [u8; 16] = past[past.len() - back..][..16].try_into().unwrap();
                    cur[..16].copy_from_slice(&c);
                    dp += 16;
                }
            }
        } else {
            copy_match_slow(dst, new_out, offset, ml_real);
        }
        out_p = new_out + ml_real;
        if rem_seq > 1
            && out_p <= dst.len()
            && S::can_resume(
                tbl,
                ll_state,
                ml_state,
                of_state,
                bslice.len(),
                dst.len() - out_p,
                lits.len(),
            )
        {
            resume_fast = true;
            break;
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
    Ok(resume_fast)
}

#[inline(never)]
fn exec_fast_sequences_no_dict<W: WinPolicy>(
    prefer_mode: u8,
    dst: &mut [u8],
    lits_in: &[u8],
    ctx: &FastCtx<'_>,
    st: &mut FastLoopState,
) -> Result<(), Error> {
    exec_fast_sequences_no_dict_inner::<W>(
        tiff_simd::SimdLevel::detect(),
        prefer_mode,
        dst,
        lits_in,
        ctx,
        st,
    )
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_match_lt16_win48(w: &mut [u8; 48], offset: usize, ml_gt16: bool) {
    const LT8_MUL: [u64; 8] = [
        0,
        0x0101_0101_0101_0101,
        0x0001_0001_0001_0001,
        0x0001_0000_0100_0001,
        0x0000_0001_0000_0001,
        0x0000_0100_0000_0001,
        0x0001_0000_0000_0001,
        0x0100_0000_0000_0001,
    ];
    const PERIOD_24: [u8; 16] = [0, 8, 8, 9, 8, 10, 12, 14, 8, 9, 10, 11, 12, 13, 14, 15];
    let off = offset & 15;
    if off > 0 {
        let hi = u64::from_le_bytes(w[8..16].try_into().unwrap());
        let q0 = if off >= 8 {
            let lo = u64::from_le_bytes(w[0..8].try_into().unwrap());
            ((u128::from(lo) | (u128::from(hi) << 64)) >> ((16 - off) << 3)) as u64
        } else {
            (hi >> ((8 - off) << 3)).wrapping_mul(LT8_MUL[off])
        };
        let sh = (16 - usize::from(PERIOD_24[off])) << 3;
        let q1 = ((u128::from(hi) | (u128::from(q0) << 64)) >> sh) as u64;
        w[16..32].copy_from_slice(&(u128::from(q0) | (u128::from(q1) << 64)).to_le_bytes());
        if ml_gt16 {
            let q2 = ((u128::from(q0) | (u128::from(q1) << 64)) >> sh) as u64;
            let q3 = ((u128::from(q1) | (u128::from(q2) << 64)) >> sh) as u64;
            w[32..48].copy_from_slice(&(u128::from(q2) | (u128::from(q3) << 64)).to_le_bytes());
        }
    }
}

#[inline(never)]
fn copy_match_general_long(dst: &mut [u8], pos: usize, offset: usize, ml: usize) {
    copy_match_exact(dst, pos, offset, ml);
}

#[inline(never)]
fn copy_match_general_ge64_tail(
    dst: &mut [u8],
    new_out: usize,
    offset: usize,
    ml_m: usize,
    limit: usize,
) {
    let src_off = new_out - offset;
    if ml_m <= offset {
        dst.copy_within(src_off..src_off + ml_m, new_out);
    } else if ml_m > 256 {
        copy_match_general_long(dst, new_out, offset, ml_m);
    } else {
        let mut mp = 0usize;
        while mp < ml_m {
            let (past2, cur2) = dst[..limit + 32].split_at_mut(new_out + mp);
            let mc: [u8; 32] = past2[src_off + mp..src_off + mp + 32].try_into().unwrap();
            let md: &mut [u8; 32] = (&mut cur2[..32]).try_into().unwrap();
            *md = mc;
            mp += 32;
        }
    }
}

#[inline(never)]
fn copy_match_ge16_tail(
    dst: &mut [u8],
    new_out: usize,
    offset: usize,
    start_mp: usize,
    ml_m: usize,
    limit: usize,
) {
    let src_off = new_out - offset;
    let _ = limit;
    let mut mp = start_mp;
    while mp < ml_m {
        let c: [u8; 16] = dst[src_off + mp..src_off + mp + 16].try_into().unwrap();
        let d: &mut [u8; 16] = (&mut dst[new_out + mp..new_out + mp + 16])
            .try_into()
            .unwrap();
        *d = c;
        mp += 16;
    }
}

#[inline(never)]
fn copy_match_lt16_ge32_tail(dst: &mut [u8], new_out: usize, offset: usize, limit: usize) {
    let back = usize::from(PERIOD_LT32[offset & 15]).max(16);
    let mut dp = new_out + 32;
    while dp < limit {
        let c: [u8; 16] = dst[dp - back..dp - back + 16].try_into().unwrap();
        let d: &mut [u8; 16] = (&mut dst[dp..dp + 16]).try_into().unwrap();
        *d = c;
        dp += 16;
    }
}

#[cold]
#[inline(never)]
fn copy_lits_gt64_cold(dst: &mut [u8], out_u: usize, lits: &[u8], ll_m: usize) {
    dst[out_u..out_u + ll_m].copy_from_slice(&lits[..ll_m]);
}

#[cold]
#[inline(never)]
fn copy_match_lt16_gt32_le64_cold(dst: &mut [u8], new_out: usize, offset: usize, ml_m: usize) {
    let back = usize::from(PERIOD_LT32[offset & 15]).max(16);
    let (p3, c3) = dst.split_at_mut(new_out + 32);
    let t0: [u8; 16] = p3[p3.len() - back..][..16].try_into().unwrap();
    c3[..16].copy_from_slice(&t0);
    if ml_m > 48 {
        let (p4, c4) = dst.split_at_mut(new_out + 48);
        let t1: [u8; 16] = p4[p4.len() - back..][..16].try_into().unwrap();
        c4[..16].copy_from_slice(&t1);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn exec_fast_ml64_leaf<
    W: WinPolicy,
    R: RepModePolicy,
    const COPY32: bool,
    const BRANCHLESS_LL: bool,
>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    let orig_lits = *lits_ref;
    let dst_len = dst.len();
    let lits_len = orig_lits.len();
    let mut lits = orig_lits;
    let mut bslice = *bslice_ref;
    let mut rem_seq = st.rem_seq;
    let mut out_p = st.out_p;
    let mut ll_state = st.ll_state & 511;
    let mut of_state = st.of_state & 511;
    let mut ml_state = st.ml_state & 511;
    let mut bc = st.bc;
    let mut bcons = st.bcons & 7;
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut rc = 0u8;

    if out_p < 16 || dst_len > (1 << 28) || lits_len > (1 << 28) || out_p > dst_len {
        return 0;
    }

    let min_lits = if BRANCHLESS_LL { 64 } else { 32 };
    while rem_seq >= 1 && bslice.len() >= 22 {
        if rem_seq >= 4
            && dst.len() >= 128
            && out_p >= 16
            && out_p <= dst.len() - 128
            && lits.len() >= min_lits
        {
            while rem_seq >= 1
                && bslice.len() >= 22
                && out_p <= dst.len() - 128
                && lits.len() >= min_lits
            {
                let ll_u = tbl[ll_state & 511].0;
                let ml_u = tbl[1024 + (ml_state & 511)].0;
                let of_u = tbl[512 + (of_state & 511)].0;
                if ((ll_u | ml_u | of_u) & 0x80) != 0 {
                    let tot = ((ll_u.wrapping_add(ml_u).wrapping_add(of_u) >> 16) & 0x7F) as u32;
                    let q3 = bcons + tot;
                    if (of_u & 0x20) != 0 || q3 > 63 {
                        core::hint::cold_path();
                        break;
                    }
                    let of_eb = (of_u & 31) as u32;
                    let ml_eb = (ml_u & 31) as u32;
                    let ll_eb = (ll_u & 31) as u32;
                    let p_of = bcons + of_eb;
                    let p_ml = p_of + ml_eb;
                    let q0 = p_ml + ll_eb;
                    let of_extra = (bc.rotate_left(p_of) & ((1u64 << of_eb) - 1)) as u32;
                    let ml_extra = (bc.rotate_left(p_ml) & ((1u64 << ml_eb) - 1)) as usize;
                    let ll = (ll_u >> 32) as usize;
                    let ll_extra = (bc.rotate_left(q0) & ((1u64 << ll_eb) - 1)) as usize;
                    let offset_val = ((of_u >> 32) as u32) | of_extra;
                    let ml_m = (((ml_u >> 32) as usize) + ml_extra) & 0x3_FFFF;
                    let ll_m = (ll + ll_extra) & 0x3_FFFF;
                    let out_u = out_p;
                    let new_out = out_u + ll_m;
                    let limit = new_out + ml_m;
                    if limit + 32 > dst_len || ll_m + 32 > lits.len() {
                        core::hint::cold_path();
                        break;
                    }
                    let (offset32, nr12) = R::resolve_and_update(offset_val, ll, r0, r12);
                    let offset = offset32 as usize;
                    if offset == 0 || offset > W::max_off(new_out, window_usize) {
                        core::hint::cold_path();
                        rc = 1;
                        break;
                    }
                    let ll_nb = ((ll_u >> 8) & 15) as u32;
                    let ml_nb = ((ml_u >> 8) & 15) as u32;
                    let of_nb = ((of_u >> 8) & 15) as u32;
                    let p_ll_fse = q0 + ll_nb;
                    let p_ml_fse = p_ll_fse + ml_nb;
                    let p_of_fse = p_ml_fse + of_nb;
                    ll_state = ((((ll_u >> 23) & 511) as usize)
                        + ((bc.rotate_left(p_ll_fse) & ((1u64 << ll_nb) - 1)) as usize))
                        & 511;
                    ml_state = ((((ml_u >> 23) & 511) as usize)
                        + ((bc.rotate_left(p_ml_fse) & ((1u64 << ml_nb) - 1)) as usize))
                        & 511;
                    of_state = ((((of_u >> 23) & 511) as usize)
                        + ((bc.rotate_left(p_of_fse) & ((1u64 << of_nb) - 1)) as usize))
                        & 511;
                    let step = (q3 >> 3) & 7;
                    let nbs_len = bslice.len() - (step as usize);
                    bslice = &bslice[..nbs_len];
                    let bc_bytes: [u8; 8] = bslice[nbs_len - 8..].try_into().unwrap();
                    bc = u64::from_le_bytes(bc_bytes);
                    bcons = q3 & 7;
                    r0 = offset32;
                    r12 = nr12;
                    if ll_m > 0 {
                        if ll_m <= 16 {
                            dst[out_u..out_u + 16].copy_from_slice(&lits[..16]);
                        } else if ll_m <= 64 {
                            dst[out_u..out_u + 32].copy_from_slice(&lits[..32]);
                            if ll_m > 32 {
                                dst[out_u + 32..out_u + 64].copy_from_slice(&lits[32..64]);
                            }
                        } else if BRANCHLESS_LL {
                            dst[out_u..new_out].copy_from_slice(&lits[..ll_m]);
                        } else {
                            copy_lits_gt64_cold(dst, out_u, lits, ll_m);
                        }
                        lits = &lits[ll_m..];
                    }
                    if offset >= 32 {
                        if ml_m > 64 {
                            copy_match_general_ge64_tail(dst, new_out, offset, ml_m, limit);
                        } else {
                            let m_off = new_out - offset;
                            let mc0: [u8; 32] = dst[m_off..m_off + 32].try_into().unwrap();
                            let md0: &mut [u8; 32] =
                                (&mut dst[new_out..new_out + 32]).try_into().unwrap();
                            *md0 = mc0;
                            if ml_m > 32 {
                                let mc1: [u8; 32] = dst[m_off + 32..m_off + 64].try_into().unwrap();
                                let md1: &mut [u8; 32] =
                                    (&mut dst[new_out + 32..new_out + 64]).try_into().unwrap();
                                *md1 = mc1;
                            }
                        }
                    } else if offset >= 16 {
                        let m_off = new_out - offset;
                        let mc0: [u8; 16] = dst[m_off..m_off + 16].try_into().unwrap();
                        let md0: &mut [u8; 16] =
                            (&mut dst[new_out..new_out + 16]).try_into().unwrap();
                        *md0 = mc0;
                        if ml_m > 16 {
                            copy_match_ge16_tail(dst, new_out, offset, 16, ml_m, limit);
                        }
                    } else {
                        let win48: &mut [u8; 48] =
                            (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
                        copy_match_lt16_win48(win48, offset, ml_m > 16);
                        if ml_m > 32 {
                            copy_match_lt16_ge32_tail(dst, new_out, offset, limit);
                        }
                    }
                    out_p = limit;
                    rem_seq -= 1;
                    continue;
                }
                let of_eb = (of_u & 31) as u32;
                let ml_eb = (ml_u & 7) as u32;
                let ll_nb = ((ll_u >> 8) & 15) as u32;
                let ml_nb = ((ml_u >> 8) & 15) as u32;
                let of_nb = ((of_u >> 8) & 15) as u32;
                let p_of = bcons + of_eb;
                let p_ml = p_of + ml_eb;
                let of_extra = (bc.rotate_left(p_of) & ((1u64 << of_eb) - 1)) as u32;
                let ml_extra = (bc.rotate_left(p_ml) & ((1u64 << ml_eb) - 1)) as usize;
                let (ll_m, p_ll) = if BRANCHLESS_LL {
                    let ll_eb = (ll_u & 7) as u32;
                    let p_ll = p_ml + ll_eb;
                    let ll_extra = (bc.rotate_left(p_ll) & ((1u64 << ll_eb) - 1)) as usize;
                    let ll_m = (((ll_u >> 32) as usize) + ll_extra) & 63;
                    (ll_m, p_ll)
                } else if (ll_u & 0x20) == 0 {
                    (((ll_u >> 32) as usize) & 15, p_ml)
                } else {
                    let ll_eb = (ll_u & 7) as u32;
                    let p_ll = p_ml + ll_eb;
                    let ll_extra = (bc.rotate_left(p_ll) & ((1u64 << ll_eb) - 1)) as usize;
                    let ll_m = (((ll_u >> 32) as usize) + ll_extra) & 63;
                    if lits.len() < 64 {
                        core::hint::cold_path();
                        break;
                    }
                    (ll_m, p_ll)
                };
                let p_ll_fse = p_ll + ll_nb;
                let p_ml_fse = p_ll_fse + ml_nb;
                let p_of_fse = p_ml_fse + of_nb;
                let offset_val = ((of_u >> 32) as u32) | of_extra;
                let ml_m = (((ml_u >> 32) as usize) + ml_extra) & 63;
                ll_state = ((((ll_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(p_ll_fse) & ((1u64 << ll_nb) - 1)) as usize))
                    & 511;
                ml_state = ((((ml_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(p_ml_fse) & ((1u64 << ml_nb) - 1)) as usize))
                    & 511;
                of_state = ((((of_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(p_of_fse) & ((1u64 << of_nb) - 1)) as usize))
                    & 511;
                let step = (p_of_fse >> 3) & 7;
                let nbs_len = bslice.len() - (step as usize);
                bslice = &bslice[..nbs_len];
                let bc_bytes: [u8; 8] = bslice[nbs_len - 8..].try_into().unwrap();
                bc = u64::from_le_bytes(bc_bytes);
                bcons = p_of_fse & 7;

                let out_u = out_p;
                let new_out = out_u + ll_m;
                let (offset32, nr12) = R::resolve_and_update(offset_val, ll_m, r0, r12);
                let offset = offset32 as usize;
                if offset.wrapping_sub(1) >= W::max_off(new_out, window_usize) {
                    core::hint::cold_path();
                    rc = 1;
                    break;
                }
                r0 = offset32;
                r12 = nr12;

                if !BRANCHLESS_LL && (ll_u & 0x20) == 0 {
                    let lc0: [u8; 16] = lits[..16].try_into().unwrap();
                    let ld0: &mut [u8; 16] = (&mut dst[out_u..out_u + 16]).try_into().unwrap();
                    *ld0 = lc0;
                } else {
                    let lc0: [u8; 32] = lits[..32].try_into().unwrap();
                    let ld0: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                    *ld0 = lc0;
                    if ll_m > 32 {
                        let lc1: [u8; 32] = lits[32..64].try_into().unwrap();
                        let ld1: &mut [u8; 32] =
                            (&mut dst[out_u + 32..out_u + 64]).try_into().unwrap();
                        *ld1 = lc1;
                    }
                }
                lits = &lits[ll_m..];
                if COPY32 && offset >= 32 {
                    let m_off = new_out - offset;
                    let mc0: [u8; 32] = dst[m_off..m_off + 32].try_into().unwrap();
                    let md0: &mut [u8; 32] = (&mut dst[new_out..new_out + 32]).try_into().unwrap();
                    *md0 = mc0;
                    if ml_m > 32 {
                        let mc1: [u8; 32] = dst[m_off + 32..m_off + 64].try_into().unwrap();
                        let md1: &mut [u8; 32] =
                            (&mut dst[new_out + 32..new_out + 64]).try_into().unwrap();
                        *md1 = mc1;
                    }
                } else if offset >= 16 {
                    let m_off = new_out - offset;
                    let c0: [u8; 16] = dst[m_off..m_off + 16].try_into().unwrap();
                    let d0: &mut [u8; 16] = (&mut dst[new_out..new_out + 16]).try_into().unwrap();
                    *d0 = c0;
                    if ml_m > 16 {
                        let c1: [u8; 16] = dst[m_off + 16..m_off + 32].try_into().unwrap();
                        let d1: &mut [u8; 16] =
                            (&mut dst[new_out + 16..new_out + 32]).try_into().unwrap();
                        *d1 = c1;
                        if ml_m > 32 {
                            if offset >= 32 {
                                let c2: [u8; 32] = dst[m_off + 32..m_off + 64].try_into().unwrap();
                                let d2: &mut [u8; 32] =
                                    (&mut dst[new_out + 32..new_out + 64]).try_into().unwrap();
                                *d2 = c2;
                            } else {
                                let t0: [u8; 16] =
                                    dst[new_out + 32 - offset..][..16].try_into().unwrap();
                                let d0: &mut [u8; 16] =
                                    (&mut dst[new_out + 32..new_out + 48]).try_into().unwrap();
                                *d0 = t0;
                                if ml_m > 48 {
                                    let t1: [u8; 16] =
                                        dst[new_out + 48 - offset..][..16].try_into().unwrap();
                                    let d1: &mut [u8; 16] =
                                        (&mut dst[new_out + 48..new_out + 64]).try_into().unwrap();
                                    *d1 = t1;
                                }
                            }
                        }
                    }
                } else {
                    let win48: &mut [u8; 48] =
                        (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
                    copy_match_lt16_win48(win48, offset, ml_m > 16);
                    if ml_m > 32 {
                        copy_match_lt16_gt32_le64_cold(dst, new_out, offset, ml_m);
                    }
                }
                out_p = new_out + ml_m;
                rem_seq -= 1;
            }
            if rc != 0 || rem_seq == 0 || bslice.len() < 22 {
                break;
            }
        }

        let ll_sym = tbl[ll_state & 511];
        let ml_sym = tbl[1024 + (ml_state & 511)];
        let of_sym = tbl[512 + (of_state & 511)];
        let of_eb = (of_sym.0 as u32) & 31;
        let ml_eb = (ml_sym.0 as u32) & 31;
        let ll_eb = (ll_sym.0 as u32) & 31;
        if (of_sym.0 & 0x20) != 0 || ll_eb + ml_eb > 32 {
            core::hint::cold_path();
            break;
        }
        let w_bc = bc.wrapping_shl(bcons);
        let of_extra = (w_bc >> 1) >> (!of_eb & 63);
        let ml_extra = ((w_bc.wrapping_shl(of_eb) >> 1) >> (!ml_eb & 63)) as usize;
        let s_eb = of_eb + ml_eb;
        let ll = (ll_sym.0 >> 32) as usize;
        let ll_extra = ((w_bc.wrapping_shl(s_eb) >> 1) >> (!ll_eb & 63)) as usize;
        let offset_val = ((of_sym.0 >> 32) as u32) | (of_extra as u32);
        let ml_m = (((ml_sym.0 >> 32) as usize) + ml_extra) & 0x3_FFFF;
        let ll_m = (ll + ll_extra) & 0x3_FFFF;

        let out_u = out_p;
        let new_out = out_u + ll_m;
        let limit = new_out + ml_m;
        if limit + 32 > dst_len || ll_m + 32 > lits.len() {
            core::hint::cold_path();
            break;
        }

        let (offset32, next_r12) = R::resolve_and_update(offset_val, ll, r0, r12);
        let offset = offset32 as usize;
        let Some(src_off) = new_out.checked_sub(offset) else {
            core::hint::cold_path();
            rc = 1;
            break;
        };
        if W::window_oob(offset, window_usize) {
            core::hint::cold_path();
            rc = 1;
            break;
        }

        let q0 = bcons + s_eb + ll_eb;
        let tot = ((ll_sym.0.wrapping_add(ml_sym.0).wrapping_add(of_sym.0) >> 16) & 0x7F) as u32;
        let q3 = bcons + tot;
        let w_fse = if q3 <= 64 {
            bc.wrapping_shl(q0)
        } else {
            core::hint::cold_path();
            let step1 = ((q0 >> 3) & 7) as usize;
            let b1 = &bslice[..bslice.len() - step1];
            let bf_bytes: [u8; 8] = b1[b1.len() - 8..].try_into().unwrap();
            u64::from_le_bytes(bf_bytes).wrapping_shl(q0 & 7)
        };
        let ll_nb = ((ll_sym.0 >> 8) as u32) & 15;
        let ml_nb = ((ml_sym.0 >> 8) as u32) & 15;
        let of_nb = ((of_sym.0 >> 8) as u32) & 15;
        let nb_01 = ll_nb + ml_nb;
        ll_state = (ll_sym.next_base() + (((w_fse >> 1) >> (!ll_nb & 63)) as usize)) & 511;
        ml_state = (ml_sym.next_base()
            + ((((w_fse.wrapping_shl(ll_nb)) >> 1) >> (!ml_nb & 63)) as usize))
            & 511;
        of_state = (of_sym.next_base()
            + ((((w_fse.wrapping_shl(nb_01)) >> 1) >> (!of_nb & 63)) as usize))
            & 511;
        let step_tot = ((q3 >> 3) & 15).min(14) as usize;
        bslice = &bslice[..bslice.len() - step_tot];
        let bc_bytes: [u8; 8] = bslice[bslice.len() - 8..].try_into().unwrap();
        bc = u64::from_le_bytes(bc_bytes);
        bcons = q3 & 7;
        r0 = offset32;
        r12 = next_r12;

        if ll_m > 0 {
            if ll_m <= 16 {
                let lc: [u8; 16] = lits[..16].try_into().unwrap();
                let ld: &mut [u8; 16] = (&mut dst[out_u..out_u + 16]).try_into().unwrap();
                *ld = lc;
            } else if ll_m <= 32 {
                let lc: [u8; 32] = lits[..32].try_into().unwrap();
                let ld: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                *ld = lc;
            } else if ll_m <= 64 {
                let lc0: [u8; 32] = lits[..32].try_into().unwrap();
                let lc1: [u8; 32] = lits[32..64].try_into().unwrap();
                let ld0: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                *ld0 = lc0;
                let ld1: &mut [u8; 32] = (&mut dst[out_u + 32..out_u + 64]).try_into().unwrap();
                *ld1 = lc1;
            } else {
                dst[out_u..out_u + ll_m].copy_from_slice(&lits[..ll_m]);
            }
            lits = &lits[ll_m..];
        }
        rem_seq -= 1;

        if offset >= 32 {
            if ml_m > 64 {
                copy_match_general_ge64_tail(dst, new_out, offset, ml_m, limit);
            } else {
                let mc0: [u8; 32] = dst[src_off..src_off + 32].try_into().unwrap();
                let md0: &mut [u8; 32] = (&mut dst[new_out..new_out + 32]).try_into().unwrap();
                *md0 = mc0;
                if ml_m > 32 {
                    let mc1: [u8; 32] = dst[src_off + 32..src_off + 64].try_into().unwrap();
                    let md1: &mut [u8; 32] =
                        (&mut dst[new_out + 32..new_out + 64]).try_into().unwrap();
                    *md1 = mc1;
                }
            }
        } else if offset >= 16 {
            let mc0: [u8; 16] = dst[src_off..src_off + 16].try_into().unwrap();
            let md0: &mut [u8; 16] = (&mut dst[new_out..new_out + 16]).try_into().unwrap();
            *md0 = mc0;
            if ml_m > 16 {
                let mut mp = 16usize;
                while mp < ml_m {
                    let c: [u8; 16] = dst[src_off + mp..src_off + mp + 16].try_into().unwrap();
                    let d: &mut [u8; 16] = (&mut dst[new_out + mp..new_out + mp + 16])
                        .try_into()
                        .unwrap();
                    *d = c;
                    mp += 16;
                }
            }
        } else {
            let w48: &mut [u8; 48] = (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
            copy_match_lt16_win48(w48, offset, ml_m > 16);
            if ml_m > 32 {
                let back = usize::from(PERIOD_LT32[offset & 15]).max(16);
                let mut dp = new_out + 32;
                while dp < limit {
                    let (p3, c3) = dst[..limit + 32].split_at_mut(dp);
                    let s_off = p3.len() - back;
                    c3[..16].copy_from_slice(&p3[s_off..s_off + 16]);
                    dp += 16;
                }
            }
        }
        out_p = limit;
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
    rc
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_ml64_scalar<
    W: WinPolicy,
    R: RepModePolicy,
    const COPY32: bool,
    const BRANCHLESS_LL: bool,
>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    exec_fast_ml64_leaf::<W, R, COPY32, BRANCHLESS_LL>(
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
fn exec_fast_ml64_at<
    W: WinPolicy,
    R: RepModePolicy,
    const COPY32: bool,
    const BRANCHLESS_LL: bool,
>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (dst, lits_ref, bslice_ref, tbl, window_usize, st),
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_ml64_leaf::<W, R, COPY32, BRANCHLESS_LL>(
                dst,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                st,
            )
        },
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_ml64_scalar::<W, R, COPY32, BRANCHLESS_LL>(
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

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn exec_fast_small_leaf<W: WinPolicy>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    let mut bs = *bslice_ref;
    let mut lits = *lits_ref;
    let dst_len = dst.len();
    if st.out_p < 16 || dst_len > (1 << 28) || lits.len() > (1 << 28) || st.out_p > dst_len {
        return 0;
    }
    let mut rem_seq = st.rem_seq;
    let mut s_ll = st.ll_state & 511;
    let mut s_ml = st.ml_state & 511;
    let mut s_of = st.of_state & 511;
    let mut bcons = st.bcons & 7;
    let mut bc = st.bc;
    let mut out_p = st.out_p;
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut exit_reason = 0u8;

    while rem_seq >= 1 && bs.len() >= 22 {
        if rem_seq >= 4 && dst_len >= 64 && out_p >= 16 && out_p <= dst_len - 64 && lits.len() >= 32
        {
            while rem_seq >= 1 && bs.len() >= 22 && out_p <= dst_len - 64 && lits.len() >= 32 {
                let ll_u = tbl[s_ll & 511].0;
                let ml_u = tbl[1024 + (s_ml & 511)].0;
                let of_u = tbl[512 + (s_of & 511)].0;
                if ((ll_u & 0x20) | (ml_u & 0x20) | (of_u & 0x80)) != 0 {
                    break;
                }
                let of_eb = (of_u & 31) as u32;
                let ll_nb = ((ll_u >> 8) & 15) as u32;
                let ml_nb = ((ml_u >> 8) & 15) as u32;
                let of_nb = ((of_u >> 8) & 15) as u32;
                let q0 = bcons + of_eb;
                let q1 = q0 + ll_nb;
                let q2 = q1 + ml_nb;
                let q3 = q2 + of_nb;
                let offset_val =
                    ((of_u >> 32) as u32) | ((bc.rotate_left(q0) & ((1u64 << of_eb) - 1)) as u32);
                let ml_m = ((ml_u >> 32) as usize) & 63;
                let ll_m = ((ll_u >> 32) as usize) & 15;
                s_ll = ((((ll_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(q1) as usize) & ((1usize << ll_nb) - 1)))
                    & 511;
                s_ml = ((((ml_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(q2) as usize) & ((1usize << ml_nb) - 1)))
                    & 511;
                s_of = ((((of_u >> 23) & 511) as usize)
                    + ((bc.rotate_left(q3) as usize) & ((1usize << of_nb) - 1)))
                    & 511;
                bcons = q3 & 7;
                let step = (q3 >> 3) & 7;
                let nbs = bs.len() - (step as usize);
                bs = &bs[..nbs];
                let bc_bytes: [u8; 8] = bs[nbs - 8..].try_into().unwrap();
                bc = u64::from_le_bytes(bc_bytes);

                let out_u = out_p;
                let new_out = out_u + ll_m;
                let (offset32, nr12) =
                    RepBranched::resolve_and_update(offset_val, usize::from(ll_m != 0), r0, r12);
                let offset = offset32 as usize;
                if offset.wrapping_sub(1) >= W::max_off(new_out, window_usize) {
                    core::hint::cold_path();
                    exit_reason = 2;
                    break;
                }
                r0 = offset32;
                r12 = nr12;

                let lc0: [u8; 16] = lits[..16].try_into().unwrap();
                let d0: &mut [u8; 16] = (&mut dst[out_u..out_u + 16]).try_into().unwrap();
                *d0 = lc0;
                lits = &lits[ll_m..];
                if offset >= 32 {
                    let m_off = new_out - offset;
                    let mc: [u8; 32] = dst[m_off..m_off + 32].try_into().unwrap();
                    let md: &mut [u8; 32] = (&mut dst[new_out..new_out + 32]).try_into().unwrap();
                    *md = mc;
                } else if offset >= 16 {
                    let m_off = new_out - offset;
                    let c0: [u8; 16] = dst[m_off..m_off + 16].try_into().unwrap();
                    let d0: &mut [u8; 16] = (&mut dst[new_out..new_out + 16]).try_into().unwrap();
                    *d0 = c0;
                    if ml_m > 16 {
                        let c1: [u8; 16] = dst[m_off + 16..m_off + 32].try_into().unwrap();
                        let d1: &mut [u8; 16] =
                            (&mut dst[new_out + 16..new_out + 32]).try_into().unwrap();
                        *d1 = c1;
                    }
                } else {
                    let w48: &mut [u8; 48] =
                        (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
                    copy_match_lt16_win48(w48, offset, ml_m > 16);
                }
                out_p = new_out + ml_m;
                rem_seq -= 1;
            }
            if exit_reason != 0 || rem_seq == 0 || bs.len() < 22 {
                break;
            }
        }

        let ll_sym = tbl[s_ll & 511];
        let ml_sym = tbl[1024 + (s_ml & 511)];
        let of_sym = tbl[512 + (s_of & 511)];
        let of_eb = (of_sym.0 as u32) & 31;
        let ml_eb = (ml_sym.0 as u32) & 31;
        let ll_eb = (ll_sym.0 as u32) & 31;
        if (of_sym.0 & 0x20) != 0 || ll_eb + ml_eb > 32 {
            core::hint::cold_path();
            break;
        }
        let p_of = bcons + of_eb;
        let p_ml = p_of + ml_eb;
        let q0 = p_ml + ll_eb;
        let of_extra = bc.rotate_left(p_of) & ((1u64 << of_eb) - 1);
        let ml_extra = (bc.rotate_left(p_ml) & ((1u64 << ml_eb) - 1)) as usize;
        let ll = (ll_sym.0 >> 32) as usize;
        let ll_extra = (bc.rotate_left(q0) & ((1u64 << ll_eb) - 1)) as usize;
        let offset_val = ((of_sym.0 >> 32) as u32) | (of_extra as u32);
        let ml_m = (((ml_sym.0 >> 32) as usize) + ml_extra) & 0x3_FFFF;
        let ll_m = (ll + ll_extra) & 0x3_FFFF;

        let out_u = out_p;
        let new_out = out_u + ll_m;
        let limit = new_out + ml_m;
        if limit + 32 > dst_len || ll_m + 32 > lits.len() {
            core::hint::cold_path();
            break;
        }

        let (offset32, next_r12) = RepBranched::resolve_and_update(offset_val, ll, r0, r12);
        let offset = offset32 as usize;
        if offset.wrapping_sub(1) >= W::max_off(new_out, window_usize) {
            core::hint::cold_path();
            exit_reason = 2;
            break;
        }
        let src_off = new_out - offset;

        let tot = ((ll_sym.0.wrapping_add(ml_sym.0).wrapping_add(of_sym.0) >> 16) & 0x7F) as u32;
        let q3 = bcons + tot;
        let ll_nb = ((ll_sym.0 >> 8) as u32) & 15;
        let ml_nb = ((ml_sym.0 >> 8) as u32) & 15;
        let of_nb = ((of_sym.0 >> 8) as u32) & 15;
        if q3 <= 64 {
            let p_ll = q0 + ll_nb;
            let p_ml2 = p_ll + ml_nb;
            s_ll = ll_sym.next_base() + ((bc.rotate_left(p_ll) & ((1u64 << ll_nb) - 1)) as usize);
            s_ml = ml_sym.next_base() + ((bc.rotate_left(p_ml2) & ((1u64 << ml_nb) - 1)) as usize);
            s_of = of_sym.next_base() + ((bc.rotate_left(q3) & ((1u64 << of_nb) - 1)) as usize);
        } else {
            core::hint::cold_path();
            let step1 = ((q0 >> 3) & 7) as usize;
            let b1 = &bs[..bs.len() - step1];
            let bf_bytes: [u8; 8] = b1[b1.len() - 8..].try_into().unwrap();
            let bf = u64::from_le_bytes(bf_bytes);
            let p_ll = (q0 & 7) + ll_nb;
            let p_ml2 = p_ll + ml_nb;
            let p_of2 = p_ml2 + of_nb;
            s_ll = ll_sym.next_base() + ((bf.rotate_left(p_ll) & ((1u64 << ll_nb) - 1)) as usize);
            s_ml = ml_sym.next_base() + ((bf.rotate_left(p_ml2) & ((1u64 << ml_nb) - 1)) as usize);
            s_of = of_sym.next_base() + ((bf.rotate_left(p_of2) & ((1u64 << of_nb) - 1)) as usize);
        }
        let step_tot = ((q3 >> 3) & 15).min(14) as usize;
        bs = &bs[..bs.len() - step_tot];
        let bc_bytes: [u8; 8] = bs[bs.len() - 8..].try_into().unwrap();
        bc = u64::from_le_bytes(bc_bytes);
        bcons = q3 & 7;
        r0 = offset32;
        r12 = next_r12;

        if ll_m > 0 {
            if ll_m <= 16 {
                let lc: [u8; 16] = lits[..16].try_into().unwrap();
                let ld: &mut [u8; 16] = (&mut dst[out_u..out_u + 16]).try_into().unwrap();
                *ld = lc;
            } else if ll_m <= 32 {
                let lc: [u8; 32] = lits[..32].try_into().unwrap();
                let ld: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                *ld = lc;
            } else if ll_m <= 64 {
                let lc0: [u8; 32] = lits[..32].try_into().unwrap();
                let lc1: [u8; 32] = lits[32..64].try_into().unwrap();
                let ld0: &mut [u8; 32] = (&mut dst[out_u..out_u + 32]).try_into().unwrap();
                *ld0 = lc0;
                let ld1: &mut [u8; 32] = (&mut dst[out_u + 32..out_u + 64]).try_into().unwrap();
                *ld1 = lc1;
            } else {
                dst[out_u..out_u + ll_m].copy_from_slice(&lits[..ll_m]);
            }
            lits = &lits[ll_m..];
        }
        rem_seq -= 1;

        if offset >= 32 {
            if ml_m > 64 {
                copy_match_general_ge64_tail(dst, new_out, offset, ml_m, limit);
            } else {
                let mc0: [u8; 32] = dst[src_off..src_off + 32].try_into().unwrap();
                let md0: &mut [u8; 32] = (&mut dst[new_out..new_out + 32]).try_into().unwrap();
                *md0 = mc0;
                if ml_m > 32 {
                    let mc1: [u8; 32] = dst[src_off + 32..src_off + 64].try_into().unwrap();
                    let md1: &mut [u8; 32] =
                        (&mut dst[new_out + 32..new_out + 64]).try_into().unwrap();
                    *md1 = mc1;
                }
            }
        } else if offset >= 16 {
            let mc0: [u8; 16] = dst[src_off..src_off + 16].try_into().unwrap();
            let md0: &mut [u8; 16] = (&mut dst[new_out..new_out + 16]).try_into().unwrap();
            *md0 = mc0;
            if ml_m > 16 {
                let mut mp = 16usize;
                while mp < ml_m {
                    let c: [u8; 16] = dst[src_off + mp..src_off + mp + 16].try_into().unwrap();
                    let d: &mut [u8; 16] = (&mut dst[new_out + mp..new_out + mp + 16])
                        .try_into()
                        .unwrap();
                    *d = c;
                    mp += 16;
                }
            }
        } else {
            let w48: &mut [u8; 48] = (&mut dst[new_out - 16..new_out + 32]).try_into().unwrap();
            copy_match_lt16_win48(w48, offset, ml_m > 16);
            if ml_m > 32 {
                let back = usize::from(PERIOD_LT32[offset & 15]).max(16);
                let mut dp = new_out + 32;
                while dp < limit {
                    let (p3, c3) = dst[..limit + 32].split_at_mut(dp);
                    let s_off = p3.len() - back;
                    c3[..16].copy_from_slice(&p3[s_off..s_off + 16]);
                    dp += 16;
                }
            }
        }
        out_p = limit;
    }

    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = s_ll & 511;
    st.ml_state = s_ml & 511;
    st.of_state = s_of & 511;
    st.bcons = bcons & 7;
    st.bc = bc;
    st.r0 = r0;
    st.r12 = r12;
    *bslice_ref = bs;
    *lits_ref = lits;
    exit_reason
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_small_scalar<W: WinPolicy>(
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    exec_fast_small_leaf::<W>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_small_at<W: WinPolicy>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    st: &mut FastArmRegs,
) -> u8 {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (dst, lits_ref, bslice_ref, tbl, window_usize, st),
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_small_leaf::<W>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
        },
        |(dst, lits_ref, bslice_ref, tbl, window_usize, st)| {
            exec_fast_small_scalar::<W>(dst, lits_ref, bslice_ref, tbl, window_usize, st)
        },
    )
}

#[cfg(test)]
fn exec_fast_sequences_no_dict_at<W: WinPolicy>(
    level: tiff_simd::SimdLevel,
    dst: &mut [u8],
    lits_in: &[u8],
    ctx: &FastCtx<'_>,
    st: &mut FastLoopState,
) -> Result<(), Error> {
    exec_fast_sequences_no_dict_inner::<W>(level, 0, dst, lits_in, ctx, st)
}

fn exec_fast_sequences_no_dict_inner<W: WinPolicy>(
    level: tiff_simd::SimdLevel,
    prefer_mode: u8,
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

    if regs.out_p >= 16 && bytes.len() >= 16 && st.ptr <= bytes.len() - 8 && dst.len() >= 96 {
        if prefer_mode == 7 {
            let rc = if ctx.branchless_rep {
                exec_fast_ml64_at::<W, RepBranchless, true, false>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )
            } else {
                exec_fast_ml64_at::<W, RepBranched, true, false>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )
            };
            if rc == 1 {
                return Err(err_seq_offset());
            }
        } else if prefer_mode == 8 {
            let rc = if ctx.branchless_rep {
                exec_fast_ml64_at::<W, RepBranchless, true, true>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )
            } else {
                exec_fast_ml64_at::<W, RepBranched, true, true>(
                    level,
                    dst,
                    &mut lits,
                    &mut bslice,
                    tbl,
                    window_usize,
                    &mut regs,
                )
            };
            if rc == 1 {
                return Err(err_seq_offset());
            }
        } else {
            let rc = exec_fast_small_at::<W>(
                level,
                dst,
                &mut lits,
                &mut bslice,
                tbl,
                window_usize,
                &mut regs,
            );
            if rc == 2 {
                return Err(err_seq_offset());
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

/// Returns `nb_seq` from the start of a Zstandard sequence section if parseable.
#[inline]
pub(crate) fn parse_nb_seq_count(seq_src: &[u8]) -> Option<usize> {
    parse_nb_seq(seq_src).ok().map(|(n, _)| n)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_match_vec_within(out: &mut Vec<u8>, offset: usize, ml: usize) {
    if offset >= ml {
        let s = out.len() - offset;
        out.extend_from_within(s..s + ml);
    } else if offset == 1 {
        let b = out[out.len() - 1];
        out.resize(out.len() + ml, b);
    } else {
        let s = out.len() - offset;
        let mut rem = ml;
        let mut avail = offset;
        while rem > 0 {
            let take = avail.min(rem);
            out.extend_from_within(s..s + take);
            avail += take;
            rem -= take;
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn exec_fast_vec_leaf<W: WinPolicy, R: RepModePolicy>(
    out: &mut Vec<u8>,
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    frame_base: usize,
    max_out_abs: usize,
    st: &mut FastArmRegs,
) -> u8 {
    let mut bs = *bslice_ref;
    let mut lits = *lits_ref;
    let mut rem_seq = st.rem_seq;
    let mut s_ll = st.ll_state & 511;
    let mut s_ml = st.ml_state & 511;
    let mut s_of = st.of_state & 511;
    let mut bcons = st.bcons & 7;
    let mut bc = st.bc;
    let mut out_p = st.out_p;
    let mut r0 = st.r0;
    let mut r12 = st.r12;
    let mut exit_reason = 0u8;

    while rem_seq >= 1 && bs.len() >= 22 {
        let ll_sym = tbl[s_ll & 511];
        let ml_sym = tbl[1024 + (s_ml & 511)];
        let of_sym = tbl[512 + (s_of & 511)];
        let of_eb = (of_sym.0 as u32) & 31;
        let ml_eb = (ml_sym.0 as u32) & 31;
        let ll_eb = (ll_sym.0 as u32) & 31;
        let p_of = bcons + of_eb;
        let p_ml = p_of + ml_eb;
        let q0 = p_ml + ll_eb;
        if (of_sym.0 & 0x20) != 0 || ll_eb + ml_eb > 32 || q0 > 63 {
            core::hint::cold_path();
            break;
        }
        let of_extra = bc.rotate_left(p_of) & ((1u64 << of_eb) - 1);
        let ml_extra = (bc.rotate_left(p_ml) & ((1u64 << ml_eb) - 1)) as usize;
        let ll = (ll_sym.0 >> 32) as usize;
        let ll_extra = (bc.rotate_left(q0) & ((1u64 << ll_eb) - 1)) as usize;
        let offset_val = ((of_sym.0 >> 32) as u32) | (of_extra as u32);
        let ml_m = (((ml_sym.0 >> 32) as usize) + ml_extra) & 0x3_FFFF;
        let ll_m = (ll + ll_extra) & 0x3_FFFF;

        let new_out_rel = out_p + ll_m;
        let limit_rel = new_out_rel + ml_m;
        let limit_abs = frame_base + limit_rel;
        if ll_m > lits.len() || limit_abs > max_out_abs {
            core::hint::cold_path();
            break;
        }

        let (offset32, next_r12) = R::resolve_and_update(offset_val, ll, r0, r12);
        let offset = offset32 as usize;
        if offset.wrapping_sub(1) >= W::max_off(new_out_rel, window_usize) {
            core::hint::cold_path();
            exit_reason = 2;
            break;
        }

        let tot = ((ll_sym.0.wrapping_add(ml_sym.0).wrapping_add(of_sym.0) >> 16) & 0x7F) as u32;
        let q3 = bcons + tot;
        let (fse_bc, fse_off) = if q3 <= 64 {
            (bc, q0)
        } else {
            core::hint::cold_path();
            let step1 = ((q0 >> 3) & 7) as usize;
            let b1 = &bs[..bs.len() - step1];
            let bf_bytes: [u8; 8] = b1[b1.len() - 8..].try_into().unwrap();
            (u64::from_le_bytes(bf_bytes), q0 & 7)
        };
        let ll_nb = ((ll_sym.0 >> 8) as u32) & 15;
        let ml_nb = ((ml_sym.0 >> 8) as u32) & 15;
        let of_nb = ((of_sym.0 >> 8) as u32) & 15;
        let p_ll_fse = fse_off + ll_nb;
        let p_ml_fse = p_ll_fse + ml_nb;
        let p_of_fse = p_ml_fse + of_nb;
        s_ll =
            ll_sym.next_base() + ((fse_bc.rotate_left(p_ll_fse) & ((1u64 << ll_nb) - 1)) as usize);
        s_ml =
            ml_sym.next_base() + ((fse_bc.rotate_left(p_ml_fse) & ((1u64 << ml_nb) - 1)) as usize);
        s_of =
            of_sym.next_base() + ((fse_bc.rotate_left(p_of_fse) & ((1u64 << of_nb) - 1)) as usize);
        let step_tot = ((q3 >> 3) & 15).min(14) as usize;
        bs = &bs[..bs.len() - step_tot];
        let bc_bytes: [u8; 8] = bs[bs.len() - 8..].try_into().unwrap();
        bc = u64::from_le_bytes(bc_bytes);
        bcons = q3 & 7;
        r0 = offset32;
        r12 = next_r12;

        if ll_m > 0 {
            out.extend_from_slice(&lits[..ll_m]);
            lits = &lits[ll_m..];
        }
        if offset >= ml_m {
            let s = out.len() - offset;
            out.extend_from_within(s..s + ml_m);
        } else if ml_m > 0 {
            copy_match_vec_within(out, offset, ml_m);
        }
        out_p = limit_rel;
        rem_seq -= 1;
    }

    st.rem_seq = rem_seq;
    st.out_p = out_p;
    st.ll_state = s_ll & 511;
    st.ml_state = s_ml & 511;
    st.of_state = s_of & 511;
    st.bcons = bcons & 7;
    st.bc = bc;
    st.r0 = r0;
    st.r12 = r12;
    *bslice_ref = bs;
    *lits_ref = lits;
    exit_reason
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_vec_scalar<W: WinPolicy, R: RepModePolicy>(
    out: &mut Vec<u8>,
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    frame_base: usize,
    max_out_abs: usize,
    st: &mut FastArmRegs,
) -> u8 {
    exec_fast_vec_leaf::<W, R>(
        out,
        lits_ref,
        bslice_ref,
        tbl,
        window_usize,
        frame_base,
        max_out_abs,
        st,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_fast_vec_at<W: WinPolicy, R: RepModePolicy>(
    level: tiff_simd::SimdLevel,
    out: &mut Vec<u8>,
    lits_ref: &mut &[u8],
    bslice_ref: &mut &[u8],
    tbl: &[SeqSymbol; 1536],
    window_usize: usize,
    frame_base: usize,
    max_out_abs: usize,
    st: &mut FastArmRegs,
) -> u8 {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (
            out,
            (lits_ref, bslice_ref),
            tbl,
            (window_usize, frame_base, max_out_abs),
            st,
        ),
        |(out, (lits_ref, bslice_ref), tbl, (window_usize, frame_base, max_out_abs), st)| {
            exec_fast_vec_leaf::<W, R>(
                out,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                frame_base,
                max_out_abs,
                st,
            )
        },
        |(out, (lits_ref, bslice_ref), tbl, (window_usize, frame_base, max_out_abs), st)| {
            exec_fast_vec_scalar::<W, R>(
                out,
                lits_ref,
                bslice_ref,
                tbl,
                window_usize,
                frame_base,
                max_out_abs,
                st,
            )
        },
    )
}

struct PreparedSeqExec<'a> {
    nb_seq: usize,
    bitstream: &'a [u8],
    reader: BitReaderRev<'a>,
    ll_state: usize,
    of_state: usize,
    ml_state: usize,
}

fn prepare_seq_exec<'a>(
    seq_src: &'a [u8],
    tables: &mut FastSeqTables,
) -> Result<Option<PreparedSeqExec<'a>>, Error> {
    let (nb_seq, mut pos) = parse_nb_seq(seq_src)?;
    if nb_seq == 0 {
        return Ok(None);
    }
    let &modes_byte = seq_src.get(pos).ok_or(Error::UnexpectedEof)?;
    pos += 1;
    if (modes_byte & 0x03) != 0 {
        return Err(err_corrupt("reserved bits set in Symbol_Compression_Modes"));
    }

    let ll_mode = SeqMode::from_bits(modes_byte >> 6);
    let of_mode = SeqMode::from_bits(modes_byte >> 4);
    let ml_mode = SeqMode::from_bits(modes_byte >> 2);

    let (ll_tlog, of_tlog, ml_tlog) = update_all_fast_slots_at(
        tiff_simd::SimdLevel::detect(),
        seq_src,
        &mut pos,
        ll_mode,
        of_mode,
        ml_mode,
        tables,
    )?;
    let _ = &tables.fse_scratch;

    let bitstream = &seq_src[pos..];
    let mut reader = BitReaderRev::new(bitstream)?;
    let ll_state = reader.read_bits(ll_tlog)? as usize;
    let of_state = reader.read_bits(of_tlog)? as usize;
    let ml_state = reader.read_bits(ml_tlog)? as usize;
    Ok(Some(PreparedSeqExec {
        nb_seq,
        bitstream,
        reader,
        ll_state,
        of_state,
        ml_state,
    }))
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn decode_scalar_seq_params(
    reader: &mut BitReaderRev<'_>,
    tbl: &[SeqSymbol; 1536],
    ll_state: &mut usize,
    of_state: &mut usize,
    ml_state: &mut usize,
    seq_idx: usize,
    nb_seq: usize,
    rep: &mut [u32; 3],
) -> Result<(usize, usize, usize), Error> {
    let ll_sym = tbl[*ll_state & 511];
    let of_sym = tbl[512 + (*of_state & 511)];
    let ml_sym = tbl[1024 + (*ml_state & 511)];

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

    let offset_value = of_sym.base_val().wrapping_add(of_extra);
    let ml = (ml_sym.base_val() + ml_extra) as usize;
    let ll = (ll_sym.base_val() + ll_extra) as usize;
    let offset = resolve_offset(offset_value, ll as u32, rep)? as usize;

    if seq_idx + 1 < nb_seq {
        if reader.ptr_ge_8() {
            reader.reload_fast();
            *ll_state =
                ll_sym.next_base() + (reader.read_bits_unchecked(ll_sym.nb_bits_u8()) as usize);
            *ml_state =
                ml_sym.next_base() + (reader.read_bits_unchecked(ml_sym.nb_bits_u8()) as usize);
            *of_state =
                of_sym.next_base() + (reader.read_bits_unchecked(of_sym.nb_bits_u8()) as usize);
        } else {
            *ll_state = ll_sym.next_base() + (reader.read_bits(ll_sym.nb_bits_u8())? as usize);
            *ml_state = ml_sym.next_base() + (reader.read_bits(ml_sym.nb_bits_u8())? as usize);
            *of_state = of_sym.next_base() + (reader.read_bits(of_sym.nb_bits_u8())? as usize);
        }
    }
    Ok((ll, ml, offset))
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn validated_seq_bounds(
    ll: usize,
    ml: usize,
    lit_cursor: usize,
    lits_len: usize,
    out_p: usize,
    block_start: usize,
    block_max: usize,
    safe_limit: usize,
    dst_len: usize,
    output_limit: OutputLimit,
) -> Result<(usize, usize), Error> {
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
        check_decode_write_limit(next_pos, dst_len, output_limit)?;
    }
    Ok((next_lit, next_pos))
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn validated_max_offset(
    offset: usize,
    out_p: usize,
    frame_base: usize,
    total_before_window: u64,
    window_size: u64,
    has_dict: bool,
    dict_len: usize,
) -> Result<(usize, bool), Error> {
    let in_frame = out_p - frame_base;
    let total_produced = total_before_window + (in_frame as u64);
    let dict_reachable = has_dict && total_before_window == 0 && total_produced <= window_size;
    let max_offset = if dict_reachable {
        in_frame.saturating_add(dict_len)
    } else {
        window_size.min(total_produced) as usize
    };
    if offset == 0 || offset > max_offset {
        return Err(err_corrupt("match offset exceeds available history/window"));
    }
    Ok((in_frame, has_dict && offset > in_frame))
}

/// Fused sequence decoding + literal/match execution directly into `dst[out_pos..]`.
#[cfg(test)]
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
    decode_and_execute_sequences_with_opts(
        seq_src,
        tables,
        rep,
        lits,
        lits_len,
        false,
        dst,
        out_pos,
        frame_base,
        total_before_window,
        window_size,
        dict_content,
        block_max,
        output_limit,
    )
}

/// Fused sequence decoding + literal/match execution supporting strict non-overshooting writes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_execute_sequences_with_opts(
    seq_src: &[u8],
    tables: &mut FastSeqTables,
    rep: &mut [u32; 3],
    lits: &[u8],
    lits_len: usize,
    strict_no_overshoot: bool,
    dst: &mut [u8],
    out_pos: &mut usize,
    frame_base: usize,
    total_before_window: u64,
    window_size: u64,
    dict_content: &[u8],
    block_max: usize,
    output_limit: OutputLimit,
) -> Result<(), Error> {
    let dst_len = dst.len();
    let mut out_p = *out_pos;
    let block_start = out_p;

    let Some(prep) = prepare_seq_exec(seq_src, tables)? else {
        let next_pos = out_p.saturating_add(lits_len);
        debug_assert!(next_pos - block_start <= block_max);
        check_decode_write_limit(next_pos, dst_len, output_limit)?;
        if lits_len > 0 {
            dst[out_p..next_pos].copy_from_slice(&lits[..lits_len]);
        }
        *out_pos = next_pos;
        return Ok(());
    };
    let nb_seq = prep.nb_seq;
    let bitstream = prep.bitstream;
    let mut reader = prep.reader;
    let mut ll_state = prep.ll_state;
    let mut of_state = prep.of_state;
    let mut ml_state = prep.ml_state;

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
    let mut tried_tail = false;
    while seq_idx < nb_seq {
        if !strict_no_overshoot
            && !has_dict
            && total_before_window == 0
            && seq_idx < fast_end
            && bitstream.len() >= 16
            && out_p >= frame_base + 16
            && out_p <= dst_cap.saturating_sub(48)
        {
            let padded = lits.len() >= lits_len + 32;
            let use_main = !tried_fast && (padded || lits_len - lit_cursor > 256);
            let use_tail =
                !padded && !tried_tail && fast_end - seq_idx >= 4 && lits_len - lit_cursor <= 256;
            if use_main || use_tail {
                if reader.ptr_ge_8() {
                    reader.reload_fast();
                }
                if reader.ptr() >= 16 {
                    let (bc, bcons, ptr, bytes) = reader.raw_parts();
                    let before = fast_end - seq_idx;
                    let ll_f = tables.ll_flags;
                    let ml_f = tables.ml_flags;
                    let use_ml64 = (ml_f >= 0x80 && (ll_f & 2) == 0)
                        || (ml_f >= 0x20 && (ll_f & 1) != 0 && tables.of_branchless);
                    let prefer_mode = if (ll_f & 8) != 0 || ((ll_f & 0x20) != 0 && use_ml64) {
                        8
                    } else if use_ml64 {
                        7
                    } else {
                        0
                    };
                    let mut st = FastLoopState {
                        rem_seq: before,
                        out_p: out_p - frame_base,
                        lit_cursor: if use_main { lit_cursor } else { 0 },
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
                    let mut tail_lits = [0u8; 288];
                    let lits_slice: &[u8] = if use_main {
                        tried_fast = true;
                        if padded {
                            &lits[..lits_len + 32]
                        } else {
                            &lits[..lits_len]
                        }
                    } else {
                        tried_tail = true;
                        let rem = lits_len - lit_cursor;
                        tail_lits[..rem].copy_from_slice(&lits[lit_cursor..lits_len]);
                        &tail_lits[..rem + 32]
                    };
                    let ctx_use = FastCtx {
                        bytes,
                        tbl,
                        branchless_rep: if prefer_mode == 0 {
                            false
                        } else {
                            tables.of_branchless
                        },
                    };
                    if win_bounded {
                        exec_fast_sequences_no_dict::<WinBounded>(
                            prefer_mode,
                            dst_slice,
                            lits_slice,
                            &ctx_use,
                            &mut st,
                        )?;
                    } else {
                        exec_fast_sequences_no_dict::<WinUnbounded>(
                            prefer_mode,
                            dst_slice,
                            lits_slice,
                            &ctx_use,
                            &mut st,
                        )?;
                    }
                    let done = before - st.rem_seq;
                    if done > 0 {
                        *rep = st.rep;
                        seq_idx += done;
                        out_p = frame_base + st.out_p;
                        lit_cursor = if use_main {
                            st.lit_cursor
                        } else {
                            lit_cursor + st.lit_cursor
                        };
                        if lit_cursor > lits_len {
                            return Err(err_corrupt(
                                "sequence literal length exceeds decoded literals",
                            ));
                        }
                        ll_state = st.ll_state;
                        of_state = st.of_state;
                        ml_state = st.ml_state;
                        reader.set_raw_parts(st.bc, st.bcons, st.ptr);
                    }
                    continue;
                }
            }
        }
        let (ll, ml, offset) = decode_scalar_seq_params(
            &mut reader,
            tbl,
            &mut ll_state,
            &mut of_state,
            &mut ml_state,
            seq_idx,
            nb_seq,
            rep,
        )?;
        let (next_lit, _) = validated_seq_bounds(
            ll,
            ml,
            lit_cursor,
            lits_len,
            out_p,
            block_start,
            block_max,
            safe_limit,
            dst_len,
            output_limit,
        )?;
        if ll > 0 {
            if !strict_no_overshoot
                && ll <= 16
                && out_p + 16 <= dst_len
                && lit_cursor + 16 <= lits.len()
            {
                let chunk: [u8; 16] = lits[lit_cursor..lit_cursor + 16].try_into().unwrap();
                dst[out_p..out_p + 16].copy_from_slice(&chunk);
            } else {
                dst[out_p..out_p + ll].copy_from_slice(&lits[lit_cursor..next_lit]);
            }
            out_p += ll;
            lit_cursor = next_lit;
        }
        let (_, from_dict) = validated_max_offset(
            offset,
            out_p,
            frame_base,
            total_before_window,
            window_size,
            has_dict,
            dict_content.len(),
        )?;
        if from_dict {
            copy_from_dict_and_frame(dst, frame_base, out_p, dict_content, offset, ml);
        } else if strict_no_overshoot {
            copy_match_exact(dst, out_p, offset, ml);
        } else {
            copy_match_fast(dst, out_p, offset, ml);
        }
        out_p += ml;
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
    check_decode_write_limit(final_pos, dst_len, output_limit)?;
    if trailing > 0 {
        dst[out_p..final_pos].copy_from_slice(&lits[lit_cursor..lits_len]);
    }
    *out_pos = final_pos;
    Ok(())
}

/// Fused sequence decoding + literal/match execution appending directly into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_and_execute_sequences_vec(
    seq_src: &[u8],
    tables: &mut FastSeqTables,
    rep: &mut [u32; 3],
    lits: &[u8],
    lits_len: usize,
    out: &mut Vec<u8>,
    out_pos: &mut usize,
    frame_base: usize,
    total_before_window: u64,
    window_size: u64,
    dict_content: &[u8],
    block_max: usize,
    output_limit: OutputLimit,
) -> Result<(), Error> {
    let mut out_p = *out_pos;
    let block_start = out_p;

    let Some(prep) = prepare_seq_exec(seq_src, tables)? else {
        let next_pos = out_p.saturating_add(lits_len);
        debug_assert!(next_pos - block_start <= block_max);
        check_decode_write_limit(next_pos, usize::MAX, output_limit)?;
        if lits_len > 0 {
            out.extend_from_slice(&lits[..lits_len]);
        }
        *out_pos = next_pos;
        return Ok(());
    };
    let nb_seq = prep.nb_seq;
    let bitstream = prep.bitstream;
    let mut reader = prep.reader;
    let mut ll_state = prep.ll_state;
    let mut of_state = prep.of_state;
    let mut ml_state = prep.ml_state;

    let tbl = &*tables.table;
    let has_dict = !dict_content.is_empty();
    let mut lit_cursor = 0usize;
    let mut seq_idx = 0usize;
    let safe_limit = match output_limit {
        OutputLimit::None => usize::MAX,
        OutputLimit::MaxOutput(lim) | OutputLimit::DstBuffer(lim) => lim,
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
            && out.len() == out_p
            && out.capacity() >= dst_cap
        {
            tried_fast = true;
            if reader.ptr_ge_8() {
                reader.reload_fast();
            }
            if reader.ptr() >= 16 {
                let (bc, bcons, ptr, bytes) = reader.raw_parts();
                let before = fast_end - seq_idx;
                let mut regs = FastArmRegs {
                    rem_seq: before,
                    out_p: out_p - frame_base,
                    ll_state: ll_state & 511,
                    of_state: of_state & 511,
                    ml_state: ml_state & 511,
                    bc,
                    bcons: bcons & 7,
                    r0: rep[0],
                    r12: u64::from(rep[1]) | (u64::from(rep[2]) << 32),
                };
                let mut bslice = &bytes[..(ptr + 8).min(bytes.len())];
                let mut lit_rem = &lits[lit_cursor..lits_len];
                let win_bounded = dst_cap - frame_base > window_usize;
                let level = tiff_simd::SimdLevel::detect();
                let rc = match (win_bounded, tables.of_branchless) {
                    (true, true) => exec_fast_vec_at::<WinBounded, RepBranchless>(
                        level,
                        out,
                        &mut lit_rem,
                        &mut bslice,
                        tbl,
                        window_usize,
                        frame_base,
                        dst_cap,
                        &mut regs,
                    ),
                    (true, false) => exec_fast_vec_at::<WinBounded, RepBranched>(
                        level,
                        out,
                        &mut lit_rem,
                        &mut bslice,
                        tbl,
                        window_usize,
                        frame_base,
                        dst_cap,
                        &mut regs,
                    ),
                    (false, true) => exec_fast_vec_at::<WinUnbounded, RepBranchless>(
                        level,
                        out,
                        &mut lit_rem,
                        &mut bslice,
                        tbl,
                        window_usize,
                        frame_base,
                        dst_cap,
                        &mut regs,
                    ),
                    (false, false) => exec_fast_vec_at::<WinUnbounded, RepBranched>(
                        level,
                        out,
                        &mut lit_rem,
                        &mut bslice,
                        tbl,
                        window_usize,
                        frame_base,
                        dst_cap,
                        &mut regs,
                    ),
                };
                if rc == 2 {
                    return Err(err_seq_offset());
                }
                let done = before - regs.rem_seq;
                if done > 0 {
                    *rep = [regs.r0, regs.r12 as u32, (regs.r12 >> 32) as u32];
                    seq_idx += done;
                    out_p = frame_base + regs.out_p;
                    lit_cursor = lits_len - lit_rem.len();
                    ll_state = regs.ll_state;
                    of_state = regs.of_state;
                    ml_state = regs.ml_state;
                    reader.set_raw_parts(regs.bc, regs.bcons, bslice.len().saturating_sub(8));
                }
                continue;
            }
        }
        let (ll, ml, offset) = decode_scalar_seq_params(
            &mut reader,
            tbl,
            &mut ll_state,
            &mut of_state,
            &mut ml_state,
            seq_idx,
            nb_seq,
            rep,
        )?;
        let (next_lit, _) = validated_seq_bounds(
            ll,
            ml,
            lit_cursor,
            lits_len,
            out_p,
            block_start,
            block_max,
            safe_limit,
            usize::MAX,
            output_limit,
        )?;
        if ll > 0 {
            out.extend_from_slice(&lits[lit_cursor..next_lit]);
            out_p += ll;
            lit_cursor = next_lit;
        }
        let (in_frame, from_dict) = validated_max_offset(
            offset,
            out_p,
            frame_base,
            total_before_window,
            window_size,
            has_dict,
            dict_content.len(),
        )?;
        if ml > 0 {
            if from_dict {
                let back_in_dict = offset - in_frame;
                let dict_start = dict_content.len() - back_in_dict;
                let from_dict_len = back_in_dict.min(ml);
                out.extend_from_slice(&dict_content[dict_start..dict_start + from_dict_len]);
                if from_dict_len < ml {
                    copy_match_vec_within(out, offset, ml - from_dict_len);
                }
            } else {
                copy_match_vec_within(out, offset, ml);
            }
        }
        out_p += ml;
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
    check_decode_write_limit(final_pos, usize::MAX, output_limit)?;
    if trailing > 0 {
        out.extend_from_slice(&lits[lit_cursor..lits_len]);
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
    extra_val: u64,
    ll_code: u8,
    of_code: u8,
    ml_code: u8,
    extra_nb: u8,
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
        let lm_bits = ll_bits + ml_bits;
        let extra_val = u64::from(ll_extra)
            | (u64::from(ml_extra) << ll_bits)
            | (u64::from(of_extra) << lm_bits);
        Self {
            extra_val,
            ll_code,
            of_code,
            ml_code,
            extra_nb: lm_bits + of_code,
        }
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

#[allow(clippy::inline_always)]
#[inline(always)]
fn fse_sym_bits_q8(norm_val: i16, table_log: u8) -> u32 {
    fse_sym_bits_q8_const(norm_val, table_log)
}

#[allow(clippy::inline_always)]
#[inline(always)]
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

#[allow(clippy::inline_always)]
#[inline(always)]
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

#[allow(clippy::too_many_arguments)]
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
    } else if total < 4096 {
        8
    } else {
        9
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
    // Approximate NCount header cost in bits (~5 bits per active symbol + 12 bits overhead).
    let custom_total_bits = custom_stream_bits.saturating_add((nonzero_syms as u32) * 5 + 12);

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

    if bit_scratch.len() < 4104 {
        bit_scratch.resize(4104, 0);
    }
    let local: &mut [u8; 4104] = (&mut bit_scratch[..4104]).try_into().unwrap();
    let mut wp = 0usize;
    let mut bit_buf: u64;
    let mut bit_count: u32;

    out.reserve(nb_seq * 11 + 64);

    let last = encoded[nb_seq - 1];
    let mut ll_state = ll_ct.init_state(last.ll_code);
    let mut of_state = of_ct.init_state(last.of_code);
    let mut ml_state = ml_ct.init_state(last.ml_code);

    let last_extra_nb = u32::from(last.extra_nb);
    if last_extra_nb <= 56 {
        bit_buf = last.extra_val;
        bit_count = last_extra_nb;
    } else {
        local[0..4].copy_from_slice(&(last.extra_val as u32).to_le_bytes());
        wp = 4;
        bit_buf = last.extra_val >> 32;
        bit_count = last_extra_nb - 32;
    }
    let wi0 = wp & 4095;
    local[wi0..wi0 + 8].copy_from_slice(&bit_buf.to_le_bytes());
    wp += (bit_count >> 3) as usize;
    bit_buf >>= bit_count & !7;
    bit_count &= 7;

    let of_d = of_ct.cdata();
    let ml_d = ml_ct.cdata();
    let ll_d = ll_ct.cdata();

    for chunk in encoded[..nb_seq - 1].rchunks(360) {
        if wp > 0 {
            out.extend_from_slice(&local[..wp & 4095]);
            wp = 0;
        }
        for seq in chunk.iter().rev() {
            let (ns_of, v_of, nb_of) = of_d.encode_raw(of_state, seq.of_code);
            of_state = ns_of;
            let (ns_ml, v_ml, nb_ml) = ml_d.encode_raw(ml_state, seq.ml_code);
            ml_state = ns_ml;
            let (ns_ll, v_ll, nb_ll) = ll_d.encode_raw(ll_state, seq.ll_code);
            ll_state = ns_ll;

            let m_of = u64::from(v_of) & ((1u64 << (nb_of & 15)) - 1);
            let m_ml = u64::from(v_ml) & ((1u64 << (nb_ml & 15)) - 1);
            let m_ll = u64::from(v_ll) & ((1u64 << (nb_ll & 15)) - 1);

            let extra_nb = u32::from(seq.extra_nb);
            if extra_nb <= 30 {
                let bc = bit_count;
                let packed =
                    m_of | ((m_ml | ((m_ll | (seq.extra_val << nb_ll)) << nb_ml)) << nb_of);
                bit_buf |= packed << bc;
                bit_count =
                    bc + (u32::from(nb_of) + u32::from(nb_ml)) + (u32::from(nb_ll) + extra_nb);
                let wi = wp & 4095;
                local[wi..wi + 8].copy_from_slice(&bit_buf.to_le_bytes());
                wp += (bit_count >> 3) as usize;
                bit_buf >>= bit_count & !7;
                bit_count &= 7;
            } else {
                let fse_bits = m_of | ((m_ml | (m_ll << nb_ml)) << nb_of);
                let fse_nb = u32::from(nb_of) + u32::from(nb_ml) + u32::from(nb_ll);
                bit_buf |= fse_bits << bit_count;
                bit_count += fse_nb;
                let wi1 = wp & 4095;
                local[wi1..wi1 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                wp += (bit_count >> 3) as usize;
                bit_buf >>= bit_count & !7;
                bit_count &= 7;
                if extra_nb <= 56 {
                    bit_buf |= seq.extra_val << bit_count;
                    bit_count += extra_nb;
                    let wi2 = wp & 4095;
                    local[wi2..wi2 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    wp += (bit_count >> 3) as usize;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                } else {
                    bit_buf |= (seq.extra_val & 0xFFFF_FFFF) << bit_count;
                    bit_count += 32;
                    let wi2 = wp & 4095;
                    local[wi2..wi2 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    wp += (bit_count >> 3) as usize;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                    bit_buf |= (seq.extra_val >> 32) << bit_count;
                    bit_count += extra_nb - 32;
                    let wi3 = wp & 4095;
                    local[wi3..wi3 + 8].copy_from_slice(&bit_buf.to_le_bytes());
                    wp += (bit_count >> 3) as usize;
                    bit_buf >>= bit_count & !7;
                    bit_count &= 7;
                }
            }
        }
    }

    let wif = wp & 4095;
    local[wif..wif + 8].copy_from_slice(&bit_buf.to_le_bytes());
    let nbf = (bit_count >> 3) as usize;
    wp += nbf;
    bit_buf >>= bit_count & !7;
    bit_count &= 7;

    // `bit_count <= 7`, `ml_tlog <= 9`, `of_tlog <= 8`, so `bit_count` stays `< 25` until `ll_tlog`.
    let ml_tlog = ml_ct.table_log();
    if ml_tlog > 0 {
        let masked = u64::from(ml_state - (1u32 << ml_tlog)) & ((1u64 << ml_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(ml_tlog);
    }
    let of_tlog = of_ct.table_log();
    if of_tlog > 0 {
        let masked = u64::from(of_state - (1u32 << of_tlog)) & ((1u64 << of_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(of_tlog);
    }
    let ll_tlog = ll_ct.table_log();
    if ll_tlog > 0 {
        let masked = u64::from(ll_state - (1u32 << ll_tlog)) & ((1u64 << ll_tlog) - 1);
        bit_buf |= masked << bit_count;
        bit_count += u32::from(ll_tlog);
        if bit_count >= 32 {
            let wi = wp & 4095;
            local[wi..wi + 4].copy_from_slice(&(bit_buf as u32).to_le_bytes());
            wp += 4;
            bit_buf >>= 32;
            bit_count -= 32;
        }
    }
    bit_buf |= 1u64 << bit_count;
    bit_count += 1;
    while bit_count > 0 {
        local[wp & 4095] = (bit_buf & 0xFF) as u8;
        wp += 1;
        bit_buf >>= 8;
        bit_count = bit_count.saturating_sub(8);
    }
    out.extend_from_slice(&local[..wp & 4095]);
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
fn prepare_encoded_sequences_resolved_at(
    level: tiff_simd::SimdLevel,
    seqs: &[Sequence],
    ov_slice: &[u32],
    encoded_buf: &mut [CompactSeq],
    ll_counts: &mut [u32; 64],
    of_counts: &mut [u32; 32],
    ml_counts: &mut [u32; 64],
) {
    crate::dispatch_v3!(
        level,
        (seqs, ov_slice, encoded_buf, ll_counts, of_counts, ml_counts),
        |(seqs, ov_slice, encoded_buf, ll_counts, of_counts, ml_counts)| {
            let nb_seq = seqs.len();
            let mut ll_c1 = [0u32; 64];
            let mut of_c1 = [0u32; 32];
            let mut ml_c1 = [0u32; 64];
            let pairs = nb_seq >> 1;
            let (seq_pairs, _) = seqs[..pairs << 1].as_chunks::<2>();
            let (ov_pairs, _) = ov_slice[..pairs << 1].as_chunks::<2>();
            let (dst_pairs, _) = encoded_buf[..pairs << 1].as_chunks_mut::<2>();
            for ((dp, sp), op) in dst_pairs.iter_mut().zip(seq_pairs).zip(ov_pairs) {
                let s0 = &sp[0];
                let ov0 = op[0];
                let ob0 = (ov0 | 1).ilog2();
                let of_c0 = ob0 as u8;
                let of_e0 = ov0 ^ (1u32 << ob0);
                of_counts[(ob0 as usize) & 31] += 1;
                if s0.lit_length < 16 && (3..=34).contains(&s0.match_length) {
                    let ll_c0 = s0.lit_length as u8;
                    let ml_c0 = (s0.match_length - 3) as u8;
                    ll_counts[usize::from(ll_c0)] += 1;
                    ml_counts[usize::from(ml_c0)] += 1;
                    dp[0] = CompactSeq {
                        extra_val: u64::from(of_e0),
                        ll_code: ll_c0,
                        of_code: of_c0,
                        ml_code: ml_c0,
                        extra_nb: of_c0,
                    };
                } else {
                    let (ll_c0, ll_e0, ll_b0) = if s0.lit_length < 16 {
                        (s0.lit_length as u8, 0, 0)
                    } else {
                        encode_ll(s0.lit_length)
                    };
                    let (ml_c0, ml_e0, ml_b0) = if (3..=34).contains(&s0.match_length) {
                        ((s0.match_length - 3) as u8, 0, 0)
                    } else {
                        encode_ml(s0.match_length)
                    };
                    ll_counts[usize::from(ll_c0) & 63] += 1;
                    ml_counts[usize::from(ml_c0) & 63] += 1;
                    dp[0] = CompactSeq::new(ll_c0, ll_e0, ll_b0, of_c0, of_e0, ml_c0, ml_e0, ml_b0);
                }

                let s1 = &sp[1];
                let ov1 = op[1];
                let ob1 = (ov1 | 1).ilog2();
                let of_c2 = ob1 as u8;
                let of_e1 = ov1 ^ (1u32 << ob1);
                of_c1[(ob1 as usize) & 31] += 1;
                if s1.lit_length < 16 && (3..=34).contains(&s1.match_length) {
                    let ll_c2 = s1.lit_length as u8;
                    let ml_c2 = (s1.match_length - 3) as u8;
                    ll_c1[usize::from(ll_c2)] += 1;
                    ml_c1[usize::from(ml_c2)] += 1;
                    dp[1] = CompactSeq {
                        extra_val: u64::from(of_e1),
                        ll_code: ll_c2,
                        of_code: of_c2,
                        ml_code: ml_c2,
                        extra_nb: of_c2,
                    };
                } else {
                    let (ll_c2, ll_e1, ll_b1) = if s1.lit_length < 16 {
                        (s1.lit_length as u8, 0, 0)
                    } else {
                        encode_ll(s1.lit_length)
                    };
                    let (ml_c2, ml_e1, ml_b1) = if (3..=34).contains(&s1.match_length) {
                        ((s1.match_length - 3) as u8, 0, 0)
                    } else {
                        encode_ml(s1.match_length)
                    };
                    ll_c1[usize::from(ll_c2) & 63] += 1;
                    ml_c1[usize::from(ml_c2) & 63] += 1;
                    dp[1] = CompactSeq::new(ll_c2, ll_e1, ll_b1, of_c2, of_e1, ml_c2, ml_e1, ml_b1);
                }
            }
            if (nb_seq & 1) != 0 {
                let s = &seqs[nb_seq - 1];
                let ov = ov_slice[nb_seq - 1];
                let (ll_c, ll_e, ll_b) = encode_ll(s.lit_length);
                let (ml_c, ml_e, ml_b) = encode_ml(s.match_length);
                let ob = (ov | 1).ilog2();
                let of_c = ob as u8;
                let of_e = ov ^ (1u32 << ob);
                ll_counts[usize::from(ll_c) & 63] += 1;
                of_counts[(ob as usize) & 31] += 1;
                ml_counts[usize::from(ml_c) & 63] += 1;
                encoded_buf[nb_seq - 1] =
                    CompactSeq::new(ll_c, ll_e, ll_b, of_c, of_e, ml_c, ml_e, ml_b);
            }
            for i in 0..64 {
                ll_counts[i] += ll_c1[i];
                ml_counts[i] += ml_c1[i];
            }
            for i in 0..32 {
                of_counts[i] += of_c1[i];
            }
        }
    );
}

#[inline(never)]
fn prepare_encoded_sequences_resolved(
    seqs: &[Sequence],
    ov_slice: &[u32],
    encoded_buf: &mut [CompactSeq],
    ll_counts: &mut [u32; 64],
    of_counts: &mut [u32; 32],
    ml_counts: &mut [u32; 64],
) {
    prepare_encoded_sequences_resolved_at(
        tiff_simd::SimdLevel::detect(),
        seqs,
        ov_slice,
        encoded_buf,
        ll_counts,
        of_counts,
        ml_counts,
    );
}

#[inline(never)]
fn prepare_encoded_sequences_checked(
    seqs: &[Sequence],
    rep: &mut [u32; 3],
    encoded_buf: &mut [CompactSeq],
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
        let (ll_code, ll_extra, ll_bits) = if seq.lit_length < 16 {
            (seq.lit_length as u8, 0, 0)
        } else {
            encode_ll(seq.lit_length)
        };
        let (ml_code, ml_extra, ml_bits) = if (3..=34).contains(&seq.match_length) {
            ((seq.match_length - 3) as u8, 0, 0)
        } else {
            encode_ml(seq.match_length)
        };
        let off_val = encode_offset_with_rep(seq.offset, seq.lit_length, rep);
        let ob = off_val.max(1).ilog2();
        let of_code = ob as u8;
        let of_extra = off_val ^ (1u32 << ob);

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
        prepare_encoded_sequences_checked(seqs, rep, encoded_buf, ll_counts, of_counts, ml_counts)?;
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
        &ll_counts[..=LL_MAX_CODE],
        &PREDEFINED_LL_NORM,
        6,
        LL_ML_MAX_TABLELOG,
        scratch.ll_slot.has_prev,
        &scratch.ll_slot.prev_norm[..scratch.ll_slot.prev_len],
        scratch.ll_slot.prev_tlog,
        &mut stage.ll.ctable,
        &mut stage.ll.norm[..=LL_MAX_CODE],
    );
    stage.of.choice = choose_seq_mode(
        &of_counts[..=OF_MAX_CODE],
        &PREDEFINED_OF_NORM,
        5,
        OF_MAX_TABLELOG,
        scratch.of_slot.has_prev,
        &scratch.of_slot.prev_norm[..scratch.of_slot.prev_len],
        scratch.of_slot.prev_tlog,
        &mut stage.of.ctable,
        &mut stage.of.norm[..=OF_MAX_CODE],
    );
    stage.ml.choice = choose_seq_mode(
        &ml_counts[..=ML_MAX_CODE],
        &PREDEFINED_ML_NORM,
        6,
        LL_ML_MAX_TABLELOG,
        scratch.ml_slot.has_prev,
        &scratch.ml_slot.prev_norm[..scratch.ml_slot.prev_len],
        scratch.ml_slot.prev_tlog,
        &mut stage.ml.ctable,
        &mut stage.ml.norm[..=ML_MAX_CODE],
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
        &stage.ll.norm[..=LL_MAX_CODE],
        &stage.of.norm[..=OF_MAX_CODE],
        &stage.ml.norm[..=ML_MAX_CODE],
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
            &ll_counts[..=LL_MAX_CODE],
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
            &of_counts[..=OF_MAX_CODE],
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
            &ml_counts[..=ML_MAX_CODE],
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

#[cfg(test)]
mod scalar_tests {
    use tiff_simd::SimdLevel;

    use super::*;

    fn init_fast_reader(
        slice: &[u8],
        lt: u8,
        ot: u8,
        mt: u8,
    ) -> (usize, usize, usize, u64, u32, usize, &[u8]) {
        let mut r = BitReaderRev::new(slice).unwrap();
        let l = r.read_bits(lt).unwrap() as usize;
        let o = r.read_bits(ot).unwrap() as usize;
        let m = r.read_bits(mt).unwrap() as usize;
        if r.ptr_ge_8() {
            r.reload_fast();
        }
        let (bc, bcons, ptr, bytes) = r.raw_parts();
        (l, o, m, bc, bcons, ptr, bytes)
    }

    #[test]
    fn scalar_sequences_paths_and_slot_modes() {
        assert!(fse_sym_bits_q8_const(0, 6) > 0);
        let seqs: Vec<Sequence> = (0..60)
            .map(|i| Sequence {
                lit_length: if i % 4 == 3 { 20 } else { 4 },
                match_length: if i % 6 == 5 { 36 } else { 8 },
                offset: if i % 3 == 0 { 1 } else { 12 + ((i as u32) & 7) },
            })
            .collect();

        // Hit prepare_encoded_sequences_resolved_at under Scalar.
        let mut ov_rep = INITIAL_REPCODES;
        let ovs: Vec<u32> = seqs
            .iter()
            .map(|s| encode_offset_with_rep(s.offset, s.lit_length, &mut ov_rep))
            .collect();
        let mut enc_buf = vec![CompactSeq::default(); seqs.len()];
        let mut ll_c = [0u32; 64];
        let mut of_c = [0u32; 32];
        let mut ml_c = [0u32; 64];
        prepare_encoded_sequences_resolved_at(
            SimdLevel::Scalar,
            &seqs,
            &ovs,
            &mut enc_buf,
            &mut ll_c,
            &mut of_c,
            &mut ml_c,
        );

        let mut enc_rep = INITIAL_REPCODES;
        let mut sec = Vec::new();
        encode_sequences(&seqs, &mut enc_rep, &mut sec).unwrap();

        let (nb_seq, mut pos) = parse_nb_seq(&sec).unwrap();
        assert_eq!(nb_seq, seqs.len());
        let mb = sec[pos];
        pos += 1;
        let ll_mode = SeqMode::from_bits(mb >> 6);
        let of_mode = SeqMode::from_bits(mb >> 4);
        let ml_mode = SeqMode::from_bits(mb >> 2);

        let mut tables = FastSeqTables::new();
        let (ll_tlog, of_tlog, ml_tlog) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &sec,
            &mut pos,
            ll_mode,
            of_mode,
            ml_mode,
            &mut tables,
        )
        .unwrap();

        // Execute sequences under Scalar (both WIN_BOUNDED=false/true & branchless=false/true).
        let (ll_state, of_state, ml_state, bc, bcons, ptr, bytes) =
            init_fast_reader(&sec[pos..], ll_tlog, of_tlog, ml_tlog);
        let lits = vec![b'X'; 4096];
        for &branchless_rep in &[false, true] {
            let ctx = FastCtx {
                bytes,
                tbl: &tables.table,
                branchless_rep,
            };
            let mut dst = vec![b'P'; 8192];
            let mut st = FastLoopState {
                rem_seq: nb_seq - 1,
                out_p: 64,
                lit_cursor: 0,
                ll_state,
                of_state,
                ml_state,
                bc,
                bcons,
                ptr,
                window_usize: 4096,
                rep: INITIAL_REPCODES,
            };
            exec_fast_sequences_no_dict_at::<WinUnbounded>(
                SimdLevel::Scalar,
                &mut dst,
                &lits,
                &ctx,
                &mut st,
            )
            .unwrap();
            assert!(st.out_p > 64);

            let mut dst_w = vec![b'P'; 8192];
            let mut st_w = FastLoopState {
                rem_seq: nb_seq - 1,
                out_p: 64,
                lit_cursor: 0,
                ll_state,
                of_state,
                ml_state,
                bc,
                bcons,
                ptr,
                window_usize: 4096,
                rep: INITIAL_REPCODES,
            };
            exec_fast_sequences_no_dict_at::<WinBounded>(
                SimdLevel::Scalar,
                &mut dst_w,
                &lits,
                &ctx,
                &mut st_w,
            )
            .unwrap();
            assert_eq!(dst_w[..st_w.out_p], dst[..st.out_p]);
        }

        // Also cover non-FSE update_all_fast_slots_at (Predefined + Rle + Repeat) under Scalar.
        let rle_stub = [3u8, 4u8, 5u8];
        let mut rle_pos = 0usize;
        let _ = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &rle_stub,
            &mut rle_pos,
            SeqMode::Predefined,
            SeqMode::Rle,
            SeqMode::Repeat,
            &mut tables,
        );
        let mut t_rle_of = FastSeqTables::new();
        let mut p_ro = 0usize;
        assert!(
            update_all_fast_slots_at(
                SimdLevel::Scalar,
                &[0u8],
                &mut p_ro,
                SeqMode::Predefined,
                SeqMode::Rle,
                SeqMode::Predefined,
                &mut t_rle_of,
            )
            .is_ok()
        );
        // RLE symbol > max_code & Repeat without prior valid slot in both FSE and non-FSE paths.
        for bad_mode in [SeqMode::Predefined, SeqMode::FseCompressed] {
            let mut tb_e = FastSeqTables::new();
            let mut pe = 0usize;
            assert!(
                update_all_fast_slots_at(
                    SimdLevel::Scalar,
                    &[],
                    &mut pe,
                    SeqMode::Repeat,
                    bad_mode,
                    SeqMode::Predefined,
                    &mut tb_e,
                )
                .is_err()
            );
            let mut pe2 = 0usize;
            assert!(
                update_all_fast_slots_at(
                    SimdLevel::Scalar,
                    &[99u8],
                    &mut pe2,
                    SeqMode::Rle,
                    bad_mode,
                    SeqMode::Predefined,
                    &mut tb_e,
                )
                .is_err()
            );
        }
        let mut norm_slot = [SeqSymbol::default(); 512];
        assert!(fill_slice_from_normalized_core::<SlotLl>(&mut norm_slot, &[8; 4], 4).is_err());
        assert!(fill_slice_from_normalized_core::<SlotLl>(&mut norm_slot, &[-2], 5).is_err());

        // Cover make_kind_packed_64, build_predef_costs, estimate_predef_bits, choose_seq_mode fallback.
        let p0 = make_kind_packed_64::<0>();
        let p1 = make_kind_packed_64::<1>();
        let p2 = make_kind_packed_64::<2>();
        assert_eq!(p0.len(), 64);
        assert_eq!(p1.len(), 64);
        assert_eq!(p2.len(), 64);
        let predef = build_predef_costs(&PREDEFINED_LL_NORM, 6);
        assert_ne!(predef[0], 0);
        let mut over_counts = vec![0u32; 40];
        over_counts[35] = 1;
        assert!(estimate_predef_bits(&over_counts, &PREDEF_OF_COSTS_Q8).is_none());
        let mut mode_ct = FseCTable::empty();
        let mut mode_norm = [0i16; 8];
        let _ = choose_seq_mode(
            &[8, 8],
            &[16, 16],
            5,
            6,
            false,
            &[],
            0,
            &mut mode_ct,
            &mut mode_norm,
        );

        // Alternate small/large ll 10 times so short_runs >= 64 switches cleanly to general_loop.
        let lits_big = vec![b'A'; 4096];
        let mut seqs_gen = Vec::new();
        for _ in 0..10 {
            seqs_gen.push(Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 8,
            });
            seqs_gen.push(Sequence {
                lit_length: 20,
                match_length: 4,
                offset: 8,
            });
        }
        for off in [1u32, 2, 3, 4, 5, 6, 7, 12, 20, 40] {
            seqs_gen.push(Sequence {
                lit_length: 20,
                match_length: 10,
                offset: off,
            });
            seqs_gen.push(Sequence {
                lit_length: 20,
                match_length: 20,
                offset: off,
            });
            seqs_gen.push(Sequence {
                lit_length: 20,
                match_length: 50,
                offset: off,
            });
        }
        seqs_gen.push(Sequence {
            lit_length: 40,
            match_length: 60,
            offset: 40,
        });
        for _ in 0..40 {
            seqs_gen.push(Sequence {
                lit_length: 1,
                match_length: 4,
                offset: 3,
            });
        }
        let mut rep_enc = INITIAL_REPCODES;
        let mut enc_gen = Vec::new();
        let mut sc_gen = SeqCompressScratch::new();
        encode_sequences_with_scratch(&seqs_gen, &mut rep_enc, &mut sc_gen, &mut enc_gen).unwrap();
        let (nb_seq_g, mut pos_g) = parse_nb_seq(&enc_gen).unwrap();
        let mb_g = enc_gen[pos_g];
        pos_g += 1;
        let m_ll = SeqMode::from_bits(mb_g >> 6);
        let m_of = SeqMode::from_bits((mb_g >> 4) & 3);
        let m_ml = SeqMode::from_bits((mb_g >> 2) & 3);
        let mut t_gen = FastSeqTables::new();
        let (lt_g, ot_g, mt_g) = update_all_fast_slots_at(
            tiff_simd::SimdLevel::Scalar,
            &enc_gen,
            &mut pos_g,
            m_ll,
            m_of,
            m_ml,
            &mut t_gen,
        )
        .unwrap();
        let (ll_s, of_s, ml_s, bc_g, bcons_g, ptr_g, bytes_g) =
            init_fast_reader(&enc_gen[pos_g..], lt_g, ot_g, mt_g);
        let ctx_g = FastCtx {
            bytes: bytes_g,
            tbl: &t_gen.table,
            branchless_rep: t_gen.of_branchless,
        };
        let expected_total: usize = seqs_gen
            .iter()
            .map(|s| (s.lit_length + s.match_length) as usize)
            .sum();
        for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
            let mut dst_g = vec![b'X'; 64 + expected_total + 128];
            let mut st_g = FastLoopState {
                rem_seq: nb_seq_g - 1,
                out_p: 64,
                lit_cursor: 0,
                ll_state: ll_s,
                of_state: of_s,
                ml_state: ml_s,
                bc: bc_g,
                bcons: bcons_g,
                ptr: ptr_g,
                window_usize: 8192,
                rep: INITIAL_REPCODES,
            };
            exec_fast_sequences_no_dict_at::<WinUnbounded>(
                lvl, &mut dst_g, &lits_big, &ctx_g, &mut st_g,
            )
            .unwrap();
            assert!(st_g.out_p > 64);

            // Exact-len dst without +128 slack hits < 32 tail / slow copy_match_slow path cleanly.
            let mut dst_exact = vec![b'X'; 64 + expected_total];
            let mut st_exact = FastLoopState {
                rem_seq: nb_seq_g - 1,
                out_p: 64,
                lit_cursor: 0,
                ll_state: ll_s,
                of_state: of_s,
                ml_state: ml_s,
                bc: bc_g,
                bcons: bcons_g,
                ptr: ptr_g,
                window_usize: 8192,
                rep: INITIAL_REPCODES,
            };
            exec_fast_sequences_no_dict_at::<WinUnbounded>(
                lvl,
                &mut dst_exact,
                &lits_big,
                &ctx_g,
                &mut st_exact,
            )
            .unwrap();
            assert!(st_exact.out_p >= 64);
        }

        // Fixture hitting p_ll > 37 and of_eb > 24 inside exec_fast_arm_general_core.
        let mut seqs_pll = Vec::new();
        for _ in 0..10 {
            seqs_pll.push(Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 8,
            });
            seqs_pll.push(Sequence {
                lit_length: 20,
                match_length: 4,
                offset: 8,
            });
        }
        seqs_pll.push(Sequence {
            lit_length: 40,
            match_length: 66_000,    // ml_eb = 16
            offset: (1 << 20) + 123, // of_eb = 20 => p_ll >= 41 > 37
        });
        seqs_pll.push(Sequence {
            lit_length: 20,
            match_length: 10,
            offset: (1 << 25) + 10, // of_eb = 25 > 24 => exit_reason = 1 in general_core
        });
        seqs_pll.push(Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 8,
        });
        for k in 0..120u32 {
            seqs_pll.push(Sequence {
                lit_length: 4 + (k % 9),
                match_length: 4 + (k % 11),
                offset: 5000 + (k * 31),
            });
        }
        let mut r_pll = INITIAL_REPCODES;
        let mut enc_pll = Vec::new();
        let mut sc_pll = SeqCompressScratch::new();
        encode_sequences_with_scratch(&seqs_pll, &mut r_pll, &mut sc_pll, &mut enc_pll).unwrap();
        let (nb_pll, mut p_pll) = parse_nb_seq(&enc_pll).unwrap();
        let mb_pll = enc_pll[p_pll];
        p_pll += 1;
        let mut t_pll = FastSeqTables::new();
        let (lt_p, ot_p, mt_p) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_pll,
            &mut p_pll,
            SeqMode::from_bits(mb_pll >> 6),
            SeqMode::from_bits((mb_pll >> 4) & 3),
            SeqMode::from_bits((mb_pll >> 2) & 3),
            &mut t_pll,
        )
        .unwrap();
        let (l_sp, o_sp, m_sp, bc_p, bcons_p, ptr_p, bytes_p) =
            init_fast_reader(&enc_pll[p_pll..], lt_p, ot_p, mt_p);
        let ctx_p = FastCtx {
            bytes: bytes_p,
            tbl: &t_pll.table,
            branchless_rep: t_pll.of_branchless,
        };
        let mut dst_p = vec![b'P'; 1_200_000];
        for &bd_p in &[false, true] {
            let mut st_p = FastLoopState {
                rem_seq: nb_pll - 1,
                out_p: 1_050_000,
                lit_cursor: 0,
                ll_state: l_sp,
                of_state: o_sp,
                ml_state: m_sp,
                bc: bc_p,
                bcons: bcons_p,
                ptr: ptr_p,
                window_usize: 2_000_000,
                rep: INITIAL_REPCODES,
            };
            if bd_p {
                exec_fast_sequences_no_dict_at::<WinBounded>(
                    SimdLevel::Scalar,
                    &mut dst_p,
                    &lits_big,
                    &ctx_p,
                    &mut st_p,
                )
                .unwrap();
            } else {
                exec_fast_sequences_no_dict_at::<WinUnbounded>(
                    SimdLevel::Scalar,
                    &mut dst_p,
                    &lits_big,
                    &ctx_p,
                    &mut st_p,
                )
                .unwrap();
            }
        }

        // Corrupt offset inside general_core (after alternating ll=4/20 x10) triggers exit_reason=2 & err_seq_offset.
        let mut seqs_bad = Vec::new();
        for _ in 0..10 {
            seqs_bad.push(Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 8,
            });
            seqs_bad.push(Sequence {
                lit_length: 20,
                match_length: 4,
                offset: 8,
            });
        }
        seqs_bad.push(Sequence {
            lit_length: 20,
            match_length: 4,
            offset: 50_000,
        });
        for k in 0..250u32 {
            seqs_bad.push(Sequence {
                lit_length: 1 + (k % 3),
                match_length: 4 + (k % 5),
                offset: 15 + (k % 12),
            });
        }
        let mut r_bad = INITIAL_REPCODES;
        let mut enc_bad = Vec::new();
        let mut sc_bad = SeqCompressScratch::new();
        encode_sequences_with_scratch(&seqs_bad, &mut r_bad, &mut sc_bad, &mut enc_bad).unwrap();
        let (nb_bad, mut pos_bad) = parse_nb_seq(&enc_bad).unwrap();
        let mb_bad = enc_bad[pos_bad];
        pos_bad += 1;
        let mut t_bad = FastSeqTables::new();
        let (lt_b, ot_b, mt_b) = update_all_fast_slots_at(
            tiff_simd::SimdLevel::Scalar,
            &enc_bad,
            &mut pos_bad,
            SeqMode::from_bits(mb_bad >> 6),
            SeqMode::from_bits((mb_bad >> 4) & 3),
            SeqMode::from_bits((mb_bad >> 2) & 3),
            &mut t_bad,
        )
        .unwrap();
        let (ll_sb, of_sb, ml_sb, bc_b, bcons_b, ptr_b, bytes_b) =
            init_fast_reader(&enc_bad[pos_bad..], lt_b, ot_b, mt_b);
        let ctx_b = FastCtx {
            bytes: bytes_b,
            tbl: &t_bad.table,
            branchless_rep: t_bad.of_branchless,
        };
        for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
            let mut dst_b = vec![b'X'; 4096];
            let mut st_oob = FastLoopState {
                rem_seq: nb_bad - 1,
                out_p: 64,
                lit_cursor: 0,
                ll_state: ll_sb,
                of_state: of_sb,
                ml_state: ml_sb,
                bc: bc_b,
                bcons: bcons_b,
                ptr: ptr_b,
                window_usize: 1024,
                rep: INITIAL_REPCODES,
            };
            assert!(
                exec_fast_sequences_no_dict_at::<WinBounded>(
                    lvl,
                    &mut dst_b,
                    &lits_big,
                    &ctx_b,
                    &mut st_oob
                )
                .is_err()
            );
        }

        // Encode bitstream 32-bit state flush & >56-bit extra flush paths (16+16+26 = 58 > 56).
        let big_seqs = [
            Sequence {
                lit_length: 100_000,
                match_length: 100_000,
                offset: 1 << 26,
            },
            Sequence {
                lit_length: 100_000,
                match_length: 100_000,
                offset: (1 << 26) + 1234,
            },
            Sequence {
                lit_length: 20,
                match_length: 10,
                offset: 8,
            },
        ];
        let mut r_big = INITIAL_REPCODES;
        let mut out_big = Vec::new();
        encode_sequences_with_scratch(&big_seqs, &mut r_big, &mut sc_gen, &mut out_big).unwrap();
        assert!(!out_big.is_empty());
        // Also cover last-sequence total_extra > 56 (1-seq and multi-seq ending in huge sequence).
        let big_last = [big_seqs[2], big_seqs[0]];
        let mut r_bl = INITIAL_REPCODES;
        let mut out_bl = Vec::new();
        encode_sequences_with_scratch(&big_last, &mut r_bl, &mut sc_gen, &mut out_bl).unwrap();
        assert!(!out_bl.is_empty());
        let mut r_b1 = INITIAL_REPCODES;
        let mut out_b1 = Vec::new();
        encode_sequences_with_scratch(&big_seqs[..1], &mut r_b1, &mut sc_gen, &mut out_b1).unwrap();
        assert!(!out_b1.is_empty());

        // Encode 5000 varied sequences so local staging chunks flush cleanly.
        let many_seqs: Vec<Sequence> = (0..5000u32)
            .map(|k| Sequence {
                lit_length: 1 + (k % 15),
                match_length: 4 + (k % 17),
                offset: 8 + ((k * 13) % 500),
            })
            .collect();
        let mut r_many = INITIAL_REPCODES;
        let mut out_many = Vec::new();
        encode_sequences_with_scratch(&many_seqs, &mut r_many, &mut sc_gen, &mut out_many).unwrap();
        assert!(!out_many.is_empty());

        // Exercise encode_sequences_staged, copy_match_slow, and copy_overlap_8/16/lt8_wild.
        let mut r_stg = INITIAL_REPCODES;
        let mut enc_stg = Vec::new();
        let mut stg = SeqStagingScratch::default();
        let mut out_stg = Vec::new();
        let _ = encode_sequences_staged(
            &seqs_gen[..8],
            &mut r_stg,
            &sc_gen,
            &mut enc_stg,
            &mut stg,
            &mut out_stg,
        );
        let mut cbuf = vec![b'M'; 128];
        copy_match_slow(&mut cbuf, 64, 12, 24);
        copy_match_fast(&mut cbuf[..64 + 32], 64, 12, 32);
        copy_match_fast(&mut cbuf[..64 + 12], 64, 12, 10);
        copy_match_fast(&mut cbuf, 64, 16, 40);
        copy_match_fast(&mut cbuf, 64, 3, 20);
        copy_match_fast(&mut cbuf, 64, 1, 20);

        // Run WIN_BOUNDED=true & false on pure-small (>=64) Predef and Custom offset streams across Avx2 & Scalar.
        let mut small_predef = Vec::new();
        for k in 0..80u32 {
            small_predef.push(Sequence {
                lit_length: 2 + (k % 3),
                match_length: 4 + (k % 5),
                offset: 3 + (k % 4),
            });
        }
        let mut small_custom = Vec::new();
        for k in 0..160u32 {
            small_custom.push(Sequence {
                lit_length: 1 + (k % 4),
                match_length: 4 + (k % 8),
                offset: 8 + (k * 17) % 1500,
            });
        }
        for batch in [&seqs_gen, &small_predef, &small_custom] {
            let mut r_b = INITIAL_REPCODES;
            let mut enc_b = Vec::new();
            let mut sc_b = SeqCompressScratch::new();
            encode_sequences_with_scratch(batch, &mut r_b, &mut sc_b, &mut enc_b).unwrap();
            let (nb_b, mut p_b) = parse_nb_seq(&enc_b).unwrap();
            let mb = enc_b[p_b];
            p_b += 1;
            let mut tb = FastSeqTables::new();
            let (lt, ot, mt) = update_all_fast_slots_at(
                tiff_simd::SimdLevel::Scalar,
                &enc_b,
                &mut p_b,
                SeqMode::from_bits(mb >> 6),
                SeqMode::from_bits((mb >> 4) & 3),
                SeqMode::from_bits((mb >> 2) & 3),
                &mut tb,
            )
            .unwrap();
            let (l_s, o_s, m_s, bc0, bcons0, ptr0, bytes0) =
                init_fast_reader(&enc_b[p_b..], lt, ot, mt);
            let ctx0 = FastCtx {
                bytes: bytes0,
                tbl: &tb.table,
                branchless_rep: tb.of_branchless,
            };
            let tot: usize = batch
                .iter()
                .map(|s| (s.lit_length + s.match_length) as usize)
                .sum();
            for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
                for &bounded in &[true, false] {
                    let mut d_bounded = vec![b'X'; 2048 + tot + 128];
                    let mut st_bd = FastLoopState {
                        rem_seq: nb_b - 1,
                        out_p: 2048,
                        lit_cursor: 0,
                        ll_state: l_s,
                        of_state: o_s,
                        ml_state: m_s,
                        bc: bc0,
                        bcons: bcons0,
                        ptr: ptr0,
                        window_usize: 65_536,
                        rep: INITIAL_REPCODES,
                    };
                    if bounded {
                        exec_fast_sequences_no_dict_at::<WinBounded>(
                            lvl,
                            &mut d_bounded,
                            &lits_big,
                            &ctx0,
                            &mut st_bd,
                        )
                        .unwrap();
                    } else {
                        exec_fast_sequences_no_dict_at::<WinUnbounded>(
                            lvl,
                            &mut d_bounded,
                            &lits_big,
                            &ctx0,
                            &mut st_bd,
                        )
                        .unwrap();
                    }
                    assert!(st_bd.out_p > 2048);
                }
            }
        }

        // Direct decode_and_execute_sequences error branches.
        let mut dtbl = FastSeqTables::new();
        let mut drep = INITIAL_REPCODES;
        let mut dout = vec![0u8; 128];
        let mut dop = 16usize;
        assert!(
            decode_and_execute_sequences(
                &[0u8],
                &mut dtbl,
                &mut drep,
                &[b'A'; 32],
                20,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                1024,
                OutputLimit::MaxOutput(10),
            )
            .is_err()
        );
        assert!(
            decode_and_execute_sequences(
                &[1u8, 0x03],
                &mut dtbl,
                &mut drep,
                &[b'A'; 32],
                20,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                1024,
                OutputLimit::None,
            )
            .is_err()
        );
        assert!(
            decode_and_execute_sequences(
                &[1u8, 0x00],
                &mut dtbl,
                &mut drep,
                &[b'A'; 32],
                20,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                1024,
                OutputLimit::None,
            )
            .is_err()
        );
        let mut single_enc = Vec::new();
        let mut sr = INITIAL_REPCODES;
        encode_sequences(
            &[Sequence {
                lit_length: 4,
                match_length: 8,
                offset: 4,
            }],
            &mut sr,
            &mut single_enc,
        )
        .unwrap();
        dop = 16;
        assert!(
            decode_and_execute_sequences(
                &single_enc,
                &mut dtbl,
                &mut INITIAL_REPCODES.clone(),
                &[b'A'; 32],
                2,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                1024,
                OutputLimit::None,
            )
            .is_err()
        );
        dop = 16;
        assert!(
            decode_and_execute_sequences(
                &single_enc,
                &mut dtbl,
                &mut INITIAL_REPCODES.clone(),
                &[b'A'; 32],
                8,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                10,
                OutputLimit::None,
            )
            .is_err()
        );
        dop = 16;
        assert!(
            decode_and_execute_sequences(
                &single_enc,
                &mut dtbl,
                &mut INITIAL_REPCODES.clone(),
                &[b'A'; 32],
                30,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                20,
                OutputLimit::None,
            )
            .is_err()
        );
        // Offset exceeds max_offset (out_p=0 -> max_offset=0, offset=4 > 0).
        dop = 4;
        assert!(
            decode_and_execute_sequences(
                &single_enc,
                &mut dtbl,
                &mut INITIAL_REPCODES.clone(),
                &[b'A'; 32],
                8,
                &mut dout,
                &mut dop,
                4,
                0,
                2,
                &[],
                1024,
                OutputLimit::None,
            )
            .is_err()
        );
        // Extra byte appended creates trailing unread bits error.
        let mut extra_trail = single_enc.clone();
        if let Some(last_b) = extra_trail.last_mut() {
            *last_b = 0x80;
        }
        extra_trail.push(0x80);
        dop = 16;
        assert!(
            decode_and_execute_sequences(
                &extra_trail,
                &mut dtbl,
                &mut INITIAL_REPCODES.clone(),
                &[b'A'; 32],
                8,
                &mut dout,
                &mut dop,
                0,
                0,
                1024,
                &[],
                1024,
                OutputLimit::None,
            )
            .is_err()
        );

        // update_all_fast_slots_at error paths.
        let mut err_p = 0usize;
        assert!(
            update_all_fast_slots_at(
                tiff_simd::SimdLevel::Scalar,
                &[],
                &mut err_p,
                SeqMode::FseCompressed,
                SeqMode::Predefined,
                SeqMode::Predefined,
                &mut t_gen,
            )
            .is_err()
        );
        assert!(
            update_all_fast_slots_at(
                tiff_simd::SimdLevel::Scalar,
                &[],
                &mut err_p,
                SeqMode::Rle,
                SeqMode::Predefined,
                SeqMode::Predefined,
                &mut t_gen,
            )
            .is_err()
        );

        // copy_match_lt16 (o=1..7, ml=28) + small_core/general_core rem_seq=1 early returns.
        let mut lt_buf = vec![b'Z'; 128];
        for off in [1usize, 2, 3, 5, 8] {
            copy_match_lt16(&mut lt_buf, 32, off, 28);
        }
        let dummy_tbl = [SeqSymbol::default(); 1536];
        let mut dummy_lits = &lits_big[..64];
        let mut dummy_bs = &[0u8; 24][..];
        let mut r_early = FastArmRegs {
            rem_seq: 1,
            out_p: 16,
            ll_state: 0,
            of_state: 0,
            ml_state: 0,
            bc: 0,
            bcons: 0,
            r0: 1,
            r12: 4 | (8u64 << 32),
        };
        assert_eq!(
            exec_fast_arm_small_core::<WinBounded, RepBranchless, false>(
                &mut lt_buf,
                &mut dummy_lits,
                &mut dummy_bs,
                &dummy_tbl,
                1024,
                &mut r_early,
            ),
            0
        );
        assert_eq!(
            exec_fast_arm_small_core::<WinBounded, RepBranchless, true>(
                &mut lt_buf,
                &mut dummy_lits,
                &mut dummy_bs,
                &dummy_tbl,
                1024,
                &mut r_early,
            ),
            0
        );
        assert_eq!(
            exec_fast_ml64_at::<WinBounded, RepBranchless, true, false>(
                SimdLevel::Scalar,
                &mut lt_buf,
                &mut dummy_lits,
                &mut dummy_bs,
                &dummy_tbl,
                1024,
                &mut r_early,
            ),
            0
        );

        // decode_and_execute_sequences fast win_bounded=true error propagation + slow p_ll>37 step1/bslice<17+copy_match_slow.
        let mut d_win = vec![0u8; 4096];
        let mut d_op = 64usize;
        let mut d_rep_w = INITIAL_REPCODES;
        assert!(
            decode_and_execute_sequences(
                &enc_bad,
                &mut dtbl,
                &mut d_rep_w,
                &lits_big,
                1500,
                &mut d_win,
                &mut d_op,
                0,
                0,
                1024,
                &[],
                4096,
                OutputLimit::None,
            )
            .is_err()
        );
        // Large-tablelog 8-phase sweep to exercise final ll_tlog bit_count >= 32 flush.
        for pad_bits in 0..=7u32 {
            let mut sweep: Vec<Sequence> = (0..2500usize)
                .map(|k| Sequence {
                    lit_length: LL_BASE[k % 36],
                    match_length: ML_BASE[k % 53],
                    offset: (1u32 << (k % 26)) + ((k as u32 * 13) & 31),
                })
                .collect();
            sweep[0].offset = (1 << (8 + pad_bits)) + 1;
            let mut rs = INITIAL_REPCODES;
            let mut enc_s = Vec::new();
            let mut sc_s = SeqCompressScratch::new();
            encode_sequences_with_scratch(&sweep, &mut rs, &mut sc_s, &mut enc_s).unwrap();
            assert!(!enc_s.is_empty());
        }
        // Trigger slow p_ll > 37 (bslice>=step1+12 and bslice<step1+12) + copy_match_slow in SlowForGeneral.
        let last_pll = [Sequence {
            lit_length: 40,
            match_length: 66_000,
            offset: (1 << 20) + 123,
        }];
        let mut r_sp = INITIAL_REPCODES;
        let mut enc_sp = Vec::new();
        let mut sc_sp = SeqCompressScratch::new();
        encode_sequences_with_scratch(&last_pll, &mut r_sp, &mut sc_sp, &mut enc_sp).unwrap();
        let (_nb_sp, mut pos_sp) = parse_nb_seq(&enc_sp).unwrap();
        let mb_sp = enc_sp[pos_sp];
        pos_sp += 1;
        let mut t_sp = FastSeqTables::new();
        let (lt_sp, ot_sp, mt_sp) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_sp,
            &mut pos_sp,
            SeqMode::from_bits(mb_sp >> 6),
            SeqMode::from_bits((mb_sp >> 4) & 3),
            SeqMode::from_bits((mb_sp >> 2) & 3),
            &mut t_sp,
        )
        .unwrap();
        let (l_sp, o_sp, m_sp, bc_sp, bcons_sp, ptr_sp, bytes_sp) =
            init_fast_reader(&enc_sp[pos_sp..], lt_sp, ot_sp, mt_sp);
        let mut r_slow_ok = FastArmRegs {
            rem_seq: 1,
            out_p: 1_100_000,
            ll_state: l_sp,
            of_state: o_sp,
            ml_state: m_sp,
            bc: bc_sp,
            bcons: bcons_sp,
            r0: 1,
            r12: 4 | (8u64 << 32),
        };
        let mut bs_short = &[0xFFu8; 16][..];
        let mut l_sref = &lits_big[..];
        let mut d_slow = vec![b'S'; 1_200_000];
        let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForGeneral>(
            &mut d_slow,
            &mut l_sref,
            &mut bs_short,
            &t_sp.table,
            2_000_000,
            &mut r_slow_ok,
        );
        let slice_sp = &bytes_sp[..(ptr_sp + 8).min(bytes_sp.len())];
        let mut padded_sp = [0u8; 24];
        let keep_sp = slice_sp.len().min(24);
        padded_sp[24 - keep_sp..].copy_from_slice(&slice_sp[slice_sp.len() - keep_sp..]);
        let mut bs_ok = &padded_sp[..];
        let mut l_sref2 = &lits_big[..];
        r_slow_ok.rem_seq = 1;
        r_slow_ok.out_p = 1_100_000;
        r_slow_ok.bc = bc_sp;
        r_slow_ok.bcons = bcons_sp;
        let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForGeneral>(
            &mut d_slow,
            &mut l_sref2,
            &mut bs_ok,
            &t_sp.table,
            2_000_000,
            &mut r_slow_ok,
        );
        // copy_match_slow inside exec_slow_step_no_dict_inner (new_out + ml + 32 > dst.len()).
        let tight_seq = [Sequence {
            lit_length: 4,
            match_length: 20,
            offset: 8,
        }];
        let mut rt = INITIAL_REPCODES;
        let mut enc_t = Vec::new();
        let mut sc_t = SeqCompressScratch::new();
        encode_sequences_with_scratch(&tight_seq, &mut rt, &mut sc_t, &mut enc_t).unwrap();
        let (_, mut pt) = parse_nb_seq(&enc_t).unwrap();
        let mbt = enc_t[pt];
        pt += 1;
        let mut t_tight = FastSeqTables::new();
        let (ltt, ott, mtt) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_t,
            &mut pt,
            SeqMode::from_bits(mbt >> 6),
            SeqMode::from_bits((mbt >> 4) & 3),
            SeqMode::from_bits((mbt >> 2) & 3),
            &mut t_tight,
        )
        .unwrap();
        let rem_t = &enc_t[pt..];
        let mut padded_t = [0u8; 24];
        padded_t[24 - rem_t.len()..].copy_from_slice(rem_t);
        let mut br_t = BitReaderRev::new(rem_t).unwrap();
        let lt_0 = br_t.read_bits(ltt).unwrap() as usize;
        let ot_0 = br_t.read_bits(ott).unwrap() as usize;
        let mt_0 = br_t.read_bits(mtt).unwrap() as usize;
        let (bc_t, bcons_t, _, _) = br_t.raw_parts();
        let mut r_tight = FastArmRegs {
            rem_seq: 1,
            out_p: 16,
            ll_state: lt_0,
            of_state: ot_0,
            ml_state: mt_0,
            bc: bc_t,
            bcons: bcons_t,
            r0: 1,
            r12: 4 | (8u64 << 32),
        };
        let mut bs_tight = &padded_t[..];
        let mut l_tight = &lits_big[..];
        let mut d_tight = vec![b'T'; 68]; // out_p=16, new_out=20, 68-20=48>=48, 20+20+32=72>68 => copy_match_slow!
        let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForGeneral>(
            &mut d_tight,
            &mut l_tight,
            &mut bs_tight,
            &t_tight.table,
            1024,
            &mut r_tight,
        );

        // Cover exit_reason=2 & early-exit across all small_core/general_core monomorphizations + RepBranchless Err.
        let mut tbl_oob = [SeqSymbol::default(); 1536];
        tbl_oob[0] = SeqSymbol::from_meta(0, 4);
        tbl_oob[512] = SeqSymbol::from_meta(0, 4096);
        tbl_oob[1024] = SeqSymbol::from_meta(0, 4);
        let mut oob_dst = vec![0u8; 128];
        let oob_bytes = [0u8; 32];
        let oob_ctx_bl = FastCtx {
            bytes: &oob_bytes,
            tbl: &tbl_oob,
            branchless_rep: true,
        };
        let mut oob_st = FastLoopState {
            rem_seq: 2,
            out_p: 16,
            lit_cursor: 0,
            ll_state: 0,
            of_state: 0,
            ml_state: 0,
            bc: 0,
            bcons: 0,
            ptr: 24,
            window_usize: 1024,
            rep: INITIAL_REPCODES,
        };
        assert!(
            exec_fast_sequences_no_dict_at::<WinBounded>(
                SimdLevel::Scalar,
                &mut oob_dst,
                &lits_big[..64],
                &oob_ctx_bl,
                &mut oob_st,
            )
            .is_err()
        );
        let oob_ctx_br = FastCtx {
            branchless_rep: false,
            ..oob_ctx_bl
        };
        oob_st.rem_seq = 2;
        oob_st.ptr = 24;
        assert!(
            exec_fast_sequences_no_dict_at::<WinUnbounded>(
                SimdLevel::Scalar,
                &mut oob_dst,
                &lits_big[..64],
                &oob_ctx_br,
                &mut oob_st,
            )
            .is_err()
        );
        let mut oob_dst2 = vec![0u8; 2048];
        let oob_bytes2 = [0u8; 160];
        for rem in [1usize, 17] {
            let mut reg_w = FastArmRegs {
                rem_seq: rem,
                out_p: 16,
                ll_state: 0,
                of_state: 0,
                ml_state: 0,
                bc: 0,
                bcons: 0,
                r0: 1,
                r12: 4 | (8u64 << 32),
            };
            let mut l1 = &lits_big[..600];
            let mut b1 = &oob_bytes2[..];
            let r_bb = exec_fast_arm_small_core::<WinBounded, RepBranchless, false>(
                &mut oob_dst2,
                &mut l1,
                &mut b1,
                &tbl_oob,
                1024,
                &mut reg_w,
            );
            assert_eq!(r_bb == 2, rem == 17);
            reg_w.rem_seq = rem;
            let mut l2 = &lits_big[..600];
            let mut b2 = &oob_bytes2[..];
            let r_br = exec_fast_arm_small_core::<WinBounded, RepBranched, false>(
                &mut oob_dst2,
                &mut l2,
                &mut b2,
                &tbl_oob,
                1024,
                &mut reg_w,
            );
            assert_eq!(r_br == 2, rem == 17);
            reg_w.rem_seq = rem;
            let mut l3 = &lits_big[..600];
            let mut b3 = &oob_bytes2[..];
            let r_ub = exec_fast_arm_small_core::<WinUnbounded, RepBranchless, true>(
                &mut oob_dst2,
                &mut l3,
                &mut b3,
                &tbl_oob,
                1024,
                &mut reg_w,
            );
            assert_eq!(r_ub == 2, rem == 17);
            reg_w.rem_seq = rem;
            let mut l4 = &lits_big[..600];
            let mut b4 = &oob_bytes2[..];
            let r_ur = exec_fast_arm_small_core::<WinUnbounded, RepBranched, true>(
                &mut oob_dst2,
                &mut l4,
                &mut b4,
                &tbl_oob,
                1024,
                &mut reg_w,
            );
            assert_eq!(r_ur == 2, rem == 17);
        }
        // Hit ll_m > lits.len() - 32 (exit_reason=1) in general_core under WinBounded & WinUnbounded.
        let mut tbl_ll20 = tbl_oob;
        tbl_ll20[0].set_base_val(20);
        let mut r_g1 = FastArmRegs {
            rem_seq: 2,
            out_p: 16,
            ll_state: 0,
            of_state: 0,
            ml_state: 0,
            bc: 0,
            bcons: 0,
            r0: 1,
            r12: 4 | (8u64 << 32),
        };
        let mut l_g1 = &lits_big[..40];
        let mut b_g1 = &oob_bytes[..24];
        assert_eq!(
            exec_fast_ml64_at::<WinBounded, RepBranched, true, false>(
                SimdLevel::Scalar,
                &mut oob_dst,
                &mut l_g1,
                &mut b_g1,
                &tbl_ll20,
                1024,
                &mut r_g1,
            ),
            0
        );
        r_g1.rem_seq = 2;
        r_g1.out_p = 16;
        let mut l_g2 = &lits_big[..40];
        let mut b_g2 = &oob_bytes[..24];
        assert_eq!(
            exec_fast_ml64_at::<WinUnbounded, RepBranchless, true, false>(
                SimdLevel::Scalar,
                &mut oob_dst,
                &mut l_g2,
                &mut b_g2,
                &tbl_ll20,
                1024,
                &mut r_g1,
            ),
            0
        );
        r_g1.rem_seq = 1;
        let mut l_g3 = &lits_big[..40];
        let mut b_g3 = &oob_bytes[..24];
        assert_eq!(
            exec_fast_ml64_at::<WinUnbounded, RepBranched, true, false>(
                SimdLevel::Scalar,
                &mut oob_dst,
                &mut l_g3,
                &mut b_g3,
                &tbl_ll20,
                1024,
                &mut r_g1,
            ),
            0
        );
        // Exercise all 4 <WinPolicy, SlowResumePolicy> monomorphizations of exec_slow_step_no_dict_step cleanly.
        let mut slow_tbl = [SeqSymbol::default(); 1536];
        slow_tbl[0] = SeqSymbol::from_meta(0, 40);
        slow_tbl[512] = SeqSymbol::from_meta(0, 16);
        slow_tbl[1024] = SeqSymbol::from_meta(0, 70);
        let mut slow_dst = vec![b'S'; 1024];
        let mut reg_sl = FastArmRegs {
            rem_seq: 1,
            out_p: 64,
            ll_state: 0,
            of_state: 0,
            ml_state: 0,
            bc: 0,
            bcons: 0,
            r0: 1,
            r12: 4 | (8u64 << 32),
        };
        let mut sl_l = &lits_big[..128];
        let mut sl_b = &oob_bytes[..24];
        let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForSmall<false>>(
            &mut slow_dst,
            &mut sl_l,
            &mut sl_b,
            &slow_tbl,
            512,
            &mut reg_sl,
        );
        reg_sl.rem_seq = 1;
        let mut sl_l2 = &lits_big[..128];
        let mut sl_b2 = &oob_bytes[..24];
        let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForSmall<true>>(
            &mut slow_dst,
            &mut sl_l2,
            &mut sl_b2,
            &slow_tbl,
            512,
            &mut reg_sl,
        );
        // Also cover offset < 16 & ml_real > 32 & ll_real <= 16 in slow step across SlowForSmall/SlowForGeneral.
        slow_tbl[0].set_base_val(4);
        slow_tbl[512].set_base_val(8); // offset = 5 < 16
        slow_tbl[1024].set_base_val(40); // ml = 40 > 32
        let big_bs_slow = [0u8; 64];
        for (l_len, off_lim) in [(128usize, 512usize), (40, 2)] {
            reg_sl.rem_seq = 2;
            reg_sl.out_p = 64;
            let mut l_s = &lits_big[..l_len];
            let mut b_s = &big_bs_slow[..];
            let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForSmall<false>>(
                &mut slow_dst,
                &mut l_s,
                &mut b_s,
                &slow_tbl,
                off_lim,
                &mut reg_sl,
            );
            reg_sl.rem_seq = 2;
            reg_sl.out_p = 64;
            let mut l_s2 = &lits_big[..l_len];
            let mut b_s2 = &big_bs_slow[..];
            let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForGeneral>(
                &mut slow_dst,
                &mut l_s2,
                &mut b_s2,
                &slow_tbl,
                off_lim,
                &mut reg_sl,
            );
        }

        // Hit SlowForGeneral::can_resume (rem_seq >= 2 after slow step) & general_core branches under WinBounded/WinUnbounded & Detect/Scalar.
        let mut tbl_gen_res = [SeqSymbol::default(); 1536];
        tbl_gen_res[0].set_base_val(4);
        tbl_gen_res[512].set_base_val(16);
        tbl_gen_res[1024].set_base_val(4);
        let gen_bs = [0u8; 48];
        let mut gen_dst = vec![b'G'; 256];
        for lvl in [SimdLevel::detect(), SimdLevel::Scalar] {
            for (of_eb, ml_eb, ll_eb, of_b, ml_v, off_win) in [
                (0u32, 0u32, 0u32, 16u32, 4u32, 1024usize), // normal step -> SlowForGeneral false
                (25, 0, 0, 16, 4, 1024), // of_eb > 24 exit_reason=1 -> SlowDirect/SlowScalar
                (20, 10, 10, 16, 4, 1024), // p_ll > 37 reload
                (0, 0, 0, 13, 40, 1024), // offset=10 (8..16) + ml_m=40 loop
                (0, 0, 0, 4, 40, 1024),  // offset=1 + ml_m=40 loop
                (0, 0, 0, 16, 4, 2),     // WinBounded::offset_oob exit_reason=2 -> Err
                (0, 0, 0, 128, 4, 1024), // WinBounded & WinUnbounded::offset_oob exit_reason=2 -> Err
            ] {
                let mut t_case = tbl_gen_res;
                t_case[0].set_nb_extra((ll_eb & 31) as u8);
                t_case[512].set_nb_extra((of_eb & 31) as u8);
                if of_eb > 24 {
                    t_case[512].0 |= 0x20;
                }
                t_case[512].set_base_val(of_b);
                t_case[1024].set_nb_extra((ml_eb & 31) as u8);
                t_case[1024].set_base_val(ml_v);
                for branchless in [false, true] {
                    for bounded in [true, false] {
                        let mut r_gr = FastArmRegs {
                            rem_seq: 3,
                            out_p: 64,
                            ll_state: 0,
                            of_state: 0,
                            ml_state: 0,
                            bc: 0,
                            bcons: 0,
                            r0: 1,
                            r12: 4 | (8u64 << 32),
                        };
                        let mut l_gr = &lits_big[..128];
                        let mut b_gr = &gen_bs[..];
                        let res = match (bounded, branchless) {
                            (true, false) => {
                                exec_fast_ml64_at::<WinBounded, RepBranched, true, false>(
                                    lvl,
                                    &mut gen_dst,
                                    &mut l_gr,
                                    &mut b_gr,
                                    &t_case,
                                    off_win,
                                    &mut r_gr,
                                )
                            }
                            (true, true) => {
                                exec_fast_ml64_at::<WinBounded, RepBranchless, true, false>(
                                    lvl,
                                    &mut gen_dst,
                                    &mut l_gr,
                                    &mut b_gr,
                                    &t_case,
                                    off_win,
                                    &mut r_gr,
                                )
                            }
                            (false, false) => {
                                exec_fast_ml64_at::<WinUnbounded, RepBranched, true, false>(
                                    lvl,
                                    &mut gen_dst,
                                    &mut l_gr,
                                    &mut b_gr,
                                    &t_case,
                                    off_win,
                                    &mut r_gr,
                                )
                            }
                            (false, true) => {
                                exec_fast_ml64_at::<WinUnbounded, RepBranchless, true, false>(
                                    lvl,
                                    &mut gen_dst,
                                    &mut l_gr,
                                    &mut b_gr,
                                    &t_case,
                                    off_win,
                                    &mut r_gr,
                                )
                            }
                        };
                        assert_eq!(res != 0, of_b == 128 || (bounded && off_win == 2));
                    }
                }
            }
        }

        // RepBranchless fast-arm batch covering offset=1,2,3,5,10,20,40 x ml=4,20 under WinBounded/WinUnbounded.
        let br_pattern: [(u32, u32); 24] = [
            (1, 4),
            (2, 4),
            (1, 20),
            (3, 4),
            (1, 34),
            (5, 4),
            (1, 20),
            (10, 4),
            (1, 4),
            (20, 4),
            (1, 20),
            (40, 4),
            (1, 4),
            (2, 20),
            (1, 20),
            (3, 20),
            (1, 4),
            (5, 20),
            (1, 20),
            (10, 34),
            (1, 4),
            (20, 34),
            (1, 20),
            (40, 34),
        ];
        let mut br_seqs = Vec::with_capacity(240);
        for _ in 0..10 {
            for &(offset, ml) in &br_pattern {
                br_seqs.push(Sequence {
                    lit_length: 4,
                    match_length: ml,
                    offset,
                });
            }
        }
        let mut r_br = INITIAL_REPCODES;
        let mut enc_br = Vec::new();
        let mut sc_br = SeqCompressScratch::new();
        encode_sequences_with_scratch(&br_seqs, &mut r_br, &mut sc_br, &mut enc_br).unwrap();
        let (nb_br, mut pos_br) = parse_nb_seq(&enc_br).unwrap();
        let mb_br = enc_br[pos_br];
        pos_br += 1;
        let mut t_br = FastSeqTables::new();
        let (lt_br, ot_br, mt_br) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_br,
            &mut pos_br,
            SeqMode::from_bits(mb_br >> 6),
            SeqMode::from_bits((mb_br >> 4) & 3),
            SeqMode::from_bits((mb_br >> 2) & 3),
            &mut t_br,
        )
        .unwrap();
        assert!(t_br.of_branchless);
        let (l0_br, o0_br, m0_br, bc_br, bcons_br, ptr_br, bytes_br) =
            init_fast_reader(&enc_br[pos_br..], lt_br, ot_br, mt_br);
        let br_ctx = FastCtx {
            bytes: bytes_br,
            tbl: &t_br.table,
            branchless_rep: true,
        };
        let br_lits = vec![b'L'; 4096];
        let mut br_dst1 = vec![b'B'; 8192];
        let mut st_br1 = FastLoopState {
            rem_seq: nb_br - 1,
            out_p: 64,
            lit_cursor: 0,
            ll_state: l0_br,
            of_state: o0_br,
            ml_state: m0_br,
            bc: bc_br,
            bcons: bcons_br,
            ptr: ptr_br,
            window_usize: 4096,
            rep: INITIAL_REPCODES,
        };
        exec_fast_sequences_no_dict_at::<WinBounded>(
            SimdLevel::Scalar,
            &mut br_dst1,
            &br_lits,
            &br_ctx,
            &mut st_br1,
        )
        .unwrap();
        let mut br_dst2 = vec![b'B'; 8192];
        let mut st_br2 = FastLoopState {
            rem_seq: nb_br - 1,
            out_p: 64,
            lit_cursor: 0,
            ll_state: l0_br,
            of_state: o0_br,
            ml_state: m0_br,
            bc: bc_br,
            bcons: bcons_br,
            ptr: ptr_br,
            window_usize: 16384,
            rep: INITIAL_REPCODES,
        };
        exec_fast_sequences_no_dict_at::<WinUnbounded>(
            SimdLevel::Scalar,
            &mut br_dst2,
            &br_lits,
            &br_ctx,
            &mut st_br2,
        )
        .unwrap();

        // Direct small_core entry/exit guards under RepBranchless + SlowScalar small_loop_at.
        let mut tbl_eb23 = tbl_gen_res;
        tbl_eb23[512].set_nb_extra(23);
        let mut sm_dst = [b'M'; 96];
        for (out_p, d_len, b_len, use_eb23) in [
            (4usize, 80usize, 24usize, false),
            (8, 48, 24, false),
            (8, 80, 8, false),
            (16, 80, 24, true),
            (16, 80, 24, false),
        ] {
            let mut reg_sm = FastArmRegs {
                rem_seq: 4,
                out_p,
                ll_state: 0,
                of_state: 0,
                ml_state: 0,
                bc: 0,
                bcons: 0,
                r0: 1,
                r12: 4 | (8u64 << 32),
            };
            let mut ls = &lits_big[..64];
            let mut bs = &gen_bs[..b_len];
            let cur_tbl = if use_eb23 { &tbl_eb23 } else { &tbl_gen_res };
            let _ = exec_fast_arm_small_core::<WinBounded, RepBranchless, false>(
                &mut sm_dst[..d_len],
                &mut ls,
                &mut bs,
                cur_tbl,
                1024,
                &mut reg_sm,
            );
            reg_sm.rem_seq = 4;
            reg_sm.out_p = out_p;
            let mut ls_w = &lits_big[..64];
            let mut bs_w = &gen_bs[..b_len];
            let sm_len = d_len.min(sm_dst.len());
            let _ = exec_fast_arm_small_core::<WinBounded, RepBranchless, true>(
                &mut sm_dst[..sm_len],
                &mut ls_w,
                &mut bs_w,
                cur_tbl,
                1024,
                &mut reg_sm,
            );
        }
        for lvl in [SimdLevel::detect(), SimdLevel::Scalar] {
            let mut reg_ss = FastArmRegs {
                rem_seq: 2,
                out_p: 16,
                ll_state: 0,
                of_state: 0,
                ml_state: 0,
                bc: 0,
                bcons: 0,
                r0: 1,
                r12: 4 | (8u64 << 32),
            };
            let mut ss_dst = [b'M'; 96];
            let mut ls_ss = &lits_big[..64];
            let mut bs_ss = &gen_bs[..48];
            let _ = exec_fast_arm_small_loop::<WinBounded, RepBranched, false>(
                lvl,
                &mut ss_dst,
                &mut ls_ss,
                &mut bs_ss,
                &tbl_eb23,
                1024,
                &mut reg_ss,
            );
            reg_ss.rem_seq = 2;
            reg_ss.out_p = 16;
            let mut ls_ss_w = &lits_big[..64];
            let mut bs_ss_w = &gen_bs[..48];
            let _ = exec_fast_arm_small_loop::<WinBounded, RepBranched, true>(
                lvl,
                &mut ss_dst,
                &mut ls_ss_w,
                &mut bs_ss_w,
                &tbl_eb23,
                1024,
                &mut reg_ss,
            );
        }

        // Direct encode_sequences_bitstream_inner with tlog=9/8/9 to trigger line 3457 bit_count >= 32 flush.
        let ct_ll9 = FseCTable::from_normalized(&[256, 256], 9).unwrap();
        let ct_of8 = FseCTable::from_normalized(&[128, 128], 8).unwrap();
        let mut bs_scratch = Vec::new();
        let mut bs_out = Vec::new();
        for extra_b in 0..=7u8 {
            let pair = [
                CompactSeq::new(0, 0, 0, 0, 0, 0, 0, 0),
                CompactSeq::new(0, 0, extra_b, 0, 0, 0, 0, 0),
            ];
            bs_out.clear();
            encode_sequences_bitstream_inner(
                &pair,
                ChosenMode::Repeat,
                ChosenMode::Repeat,
                ChosenMode::Repeat,
                &[],
                &[],
                &[],
                &ct_ll9,
                &ct_of8,
                &ct_ll9,
                &mut bs_scratch,
                &mut bs_out,
            );
            assert!(!bs_out.is_empty());
        }

        // Full 4-combo (WinBounded/WinUnbounded) x (SlowForSmall/SlowForGeneral) slow_step matrix.
        for &ll_v in &[4u32, 20, 40] {
            for &ml_v in &[4u32, 12, 20, 40, 70] {
                for &off_b in &[4u32, 5, 6, 8, 13, 23, 43] {
                    slow_tbl[0] = SeqSymbol::from_meta(0, ll_v);
                    slow_tbl[512] = SeqSymbol::from_meta(0, off_b);
                    slow_tbl[1024] = SeqSymbol::from_meta(0, ml_v);
                    let mut r_mat = FastArmRegs {
                        rem_seq: 2,
                        out_p: 64,
                        ll_state: 0,
                        of_state: 0,
                        ml_state: 0,
                        bc: 0,
                        bcons: 0,
                        r0: 1,
                        r12: 4 | (8u64 << 32),
                    };
                    for &(rem_s, off_l) in &[(2usize, 512usize), (3, 512)] {
                        r_mat.rem_seq = rem_s;
                        r_mat.out_p = 64;
                        let mut ls1 = &lits_big[..160];
                        let mut bs1 = &big_bs_slow[..];
                        let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForSmall<false>>(
                            &mut slow_dst,
                            &mut ls1,
                            &mut bs1,
                            &slow_tbl,
                            off_l,
                            &mut r_mat,
                        );
                        r_mat.rem_seq = rem_s;
                        r_mat.out_p = 64;
                        let mut ls2 = &lits_big[..160];
                        let mut bs2 = &big_bs_slow[..];
                        let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForGeneral>(
                            &mut slow_dst,
                            &mut ls2,
                            &mut bs2,
                            &slow_tbl,
                            off_l,
                            &mut r_mat,
                        );
                        r_mat.rem_seq = rem_s;
                        r_mat.out_p = 64;
                        let mut ls3 = &lits_big[..160];
                        let mut bs3 = &big_bs_slow[..];
                        let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForSmall<true>>(
                            &mut slow_dst,
                            &mut ls3,
                            &mut bs3,
                            &slow_tbl,
                            off_l,
                            &mut r_mat,
                        );
                        r_mat.rem_seq = rem_s;
                        r_mat.out_p = 64;
                        let mut ls4 = &lits_big[..160];
                        let mut bs4 = &big_bs_slow[..];
                        let _ = exec_slow_step_no_dict_step::<WinUnbounded, SlowForGeneral>(
                            &mut slow_dst,
                            &mut ls4,
                            &mut bs4,
                            &slow_tbl,
                            off_l,
                            &mut r_mat,
                        );
                    }
                }
            }
        }

        // Slow-step exit/break guards: while bounds, of_eb > 24, dst/lits short, offset == 0, step1/step2 short, can_resume false.
        let mut r_sg = FastArmRegs {
            rem_seq: 2,
            out_p: 64,
            ll_state: 0,
            of_state: 0,
            ml_state: 0,
            bc: 0,
            bcons: 0,
            r0: 1,
            r12: 0,
        };
        let mut sg_dst = vec![b'E'; 128];
        for (out_p, l_len, b_len, meta_ll, meta_of, meta_ml, ll_b, of_b) in [
            (129usize, 64usize, 32usize, 0u32, 0u32, 0u32, 4u32, 16u32), // out_p > dst.len()
            (96, 64, 32, 0, 0, 0, 4, 16),                                // dst.len() - out_p < 48
            (64, 8, 32, 0, 0, 0, 4, 16),                                 // lits.len() < 16
            (64, 64, 8, 0, 0, 0, 4, 16),                                 // bslice.len() < 16
            (64, 64, 32, 0, 25 << 13, 0, 4, 16),                         // of_eb > 24
            (80, 64, 32, 0, 0, 0, 60, 16),                               // new_out > dst.len()
            (68, 64, 32, 0, 0, 0, 20, 16),                               // dst.len() - new_out < 48
            (64, 64, 32, 0, 0, 0, 4, 3),                                 // offset == 0 (r12 == 0)
            (64, 64, 16, 10 << 13, (20 << 13), 10 << 13, 4, 16),         // p_ll=40 -> step1+12 > 16
            (
                64,
                64,
                16,
                (10 << 13) | (15 << 9),
                (19 << 13) | (10 << 9),
                (10 << 13) | (15 << 9),
                4,
                16,
            ), // p_ll=39, step1=4 -> step2+8=13 > 12
        ] {
            slow_tbl[0] = SeqSymbol::from_meta(meta_ll, ll_b);
            slow_tbl[512] = SeqSymbol::from_meta(meta_of, of_b);
            slow_tbl[1024] = SeqSymbol::from_meta(meta_ml, 4);
            r_sg.rem_seq = 2;
            r_sg.out_p = out_p;
            let mut l_x = &lits_big[..l_len];
            let mut b_x = &gen_bs[..b_len];
            let _ = exec_slow_step_no_dict_step::<WinBounded, SlowForSmall<false>>(
                &mut sg_dst,
                &mut l_x,
                &mut b_x,
                &slow_tbl,
                512,
                &mut r_sg,
            );
        }
        // SlowForSmall::can_resume false after executing 1 sequence (rem_dst < 64 on dst.len()=84).
        slow_tbl[0] = SeqSymbol::from_meta(0, 20);
        slow_tbl[512] = SeqSymbol::from_meta(0, 16);
        slow_tbl[1024] = SeqSymbol::from_meta(0, 4);
        r_sg.rem_seq = 3;
        r_sg.out_p = 16;
        let mut l_cf = &lits_big[..128];
        let mut b_cf = &gen_bs[..48];
        assert!(
            !exec_slow_step_no_dict_step::<WinBounded, SlowForSmall<false>>(
                &mut sg_dst[..84],
                &mut l_cf,
                &mut b_cf,
                &slow_tbl,
                512,
                &mut r_sg,
            )
            .unwrap()
        );

        // Exercise WIDE_LL=true end-to-end across all (WinPolicy, RepModePolicy, SimdLevel) arms + slow/OOB/general exits.
        let mut wide_seqs = Vec::new();
        for k in 0..160u32 {
            let (ll, ml, off) = match k % 8 {
                0 => (20, 34, 8),
                1 => (24, 34, 20),
                2 => (28, 34, 48),
                3 => (40, 40, 24), // triggers slow exit & short_runs
                _ => (4 + (k % 5), 4 + (k % 6), 8 + (k * 13) % 400),
            };
            wide_seqs.push(Sequence {
                lit_length: ll,
                match_length: ml,
                offset: off,
            });
        }
        let mut rw = INITIAL_REPCODES;
        let mut enc_w = Vec::new();
        let mut sc_w = SeqCompressScratch::new();
        encode_sequences_with_scratch(&wide_seqs, &mut rw, &mut sc_w, &mut enc_w).unwrap();
        let (nb_w, mut pw) = parse_nb_seq(&enc_w).unwrap();
        let mbw = enc_w[pw];
        pw += 1;
        let mut tw = FastSeqTables::new();
        let (ltw, otw, mtw) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_w,
            &mut pw,
            SeqMode::from_bits(mbw >> 6),
            SeqMode::from_bits((mbw >> 4) & 3),
            SeqMode::from_bits((mbw >> 2) & 3),
            &mut tw,
        )
        .unwrap();
        assert!((tw.ll_flags & 1) != 0);
        let (lw0, ow0, mw0, bcw, bconsw, ptrw, bytesw) =
            init_fast_reader(&enc_w[pw..], ltw, otw, mtw);
        let mut tw_oob = tw.table.clone();
        for s in &mut tw_oob[512..1024] {
            *s = SeqSymbol::from_meta(0, 2048);
        }
        for lvl in [SimdLevel::detect(), SimdLevel::Scalar] {
            for br_flag in [false, true] {
                let ctx_w = FastCtx {
                    bytes: bytesw,
                    tbl: &tw.table,
                    branchless_rep: br_flag,
                };
                let mut dw_u = vec![b'W'; 8192];
                let mut stw_u = FastLoopState {
                    rem_seq: nb_w - 1,
                    out_p: 64,
                    lit_cursor: 0,
                    ll_state: lw0,
                    of_state: ow0,
                    ml_state: mw0,
                    bc: bcw,
                    bcons: bconsw,
                    ptr: ptrw,
                    window_usize: 4096,
                    rep: INITIAL_REPCODES,
                };
                exec_fast_sequences_no_dict_at::<WinUnbounded>(
                    lvl, &mut dw_u, &lits_big, &ctx_w, &mut stw_u,
                )
                .unwrap();

                let mut dw_b = vec![b'W'; 8192];
                let mut stw_b = FastLoopState {
                    rem_seq: nb_w - 1,
                    out_p: 64,
                    lit_cursor: 0,
                    ll_state: lw0,
                    of_state: ow0,
                    ml_state: mw0,
                    bc: bcw,
                    bcons: bconsw,
                    ptr: ptrw,
                    window_usize: 4096,
                    rep: INITIAL_REPCODES,
                };
                exec_fast_sequences_no_dict_at::<WinBounded>(
                    lvl, &mut dw_b, &lits_big, &ctx_w, &mut stw_b,
                )
                .unwrap();

                let ctx_oob = FastCtx {
                    bytes: bytesw,
                    tbl: &tw_oob,
                    branchless_rep: br_flag,
                };
                let mut st_oobu = FastLoopState {
                    rem_seq: nb_w - 1,
                    out_p: 64,
                    lit_cursor: 0,
                    ll_state: lw0,
                    of_state: ow0,
                    ml_state: mw0,
                    bc: bcw,
                    bcons: bconsw,
                    ptr: ptrw,
                    window_usize: 4096,
                    rep: INITIAL_REPCODES,
                };
                assert!(
                    exec_fast_sequences_no_dict_at::<WinUnbounded>(
                        lvl,
                        &mut dw_u,
                        &lits_big,
                        &ctx_oob,
                        &mut st_oobu,
                    )
                    .is_err()
                );
                let mut st_oobb = FastLoopState {
                    rem_seq: nb_w - 1,
                    out_p: 64,
                    lit_cursor: 0,
                    ll_state: lw0,
                    of_state: ow0,
                    ml_state: mw0,
                    bc: bcw,
                    bcons: bconsw,
                    ptr: ptrw,
                    window_usize: 4096,
                    rep: INITIAL_REPCODES,
                };
                assert!(
                    exec_fast_sequences_no_dict_at::<WinBounded>(
                        lvl,
                        &mut dw_b,
                        &lits_big,
                        &ctx_oob,
                        &mut st_oobb,
                    )
                    .is_err()
                );
            }
        }

        // Cover copy_match_fast invalid guards, decode_sequences rep2 & underflow, nb_seq==0 empty lits, and RLE slot error paths.
        copy_match_fast(&mut [0u8; 32], 8, 0, 4);
        let mut r_rep = [1u32, 4, 8];
        let mut seq_rep = Vec::new();
        encode_sequences(
            &[Sequence {
                lit_length: 0,
                match_length: 4,
                offset: 8,
            }],
            &mut r_rep,
            &mut seq_rep,
        )
        .unwrap();
        let mut dec_t = SequenceTables::default();
        let mut dec_r = [1u32, 4, 8];
        let mut dec_out = Vec::new();
        decode_sequences(&seq_rep, &mut dec_t, &mut dec_r, &mut dec_out).unwrap();
        assert_eq!(dec_out[0].offset, 8);
        let mut bad_r = [1u32, 4, 8];
        let mut bad_enc = Vec::new();
        // Force offset_value = 3 at ll = 0 with rep0 = 1 by mutating/encoding raw single-seq RLE stream (ll=0, of=1 -> val=2..3? RLE symbol 1 gives off=2, symbol 0 + extra=1?):
        // Symbol 0 (of_code=0 -> of_base=1, extra=0 -> val=1), Symbol 1 (of_code=1 -> of_base=2, extra=1 -> val=3!).
        // Build 1-seq block: nb_seq=1, mode byte=(1<<6)|(1<<4)|(1<<2)=0x54, RLE syms: ll=0, of=1, ml=0, bitstream = 0b11 (init=1 + 1 extra bit=1 -> byte 0x03).
        bad_enc.extend_from_slice(&[1, 0x54, 0, 1, 0, 0x03]);
        assert!(
            decode_sequences(
                &bad_enc,
                &mut SequenceTables::default(),
                &mut bad_r,
                &mut dec_out
            )
            .is_err()
        );
        let mut empty_out_pos = 4usize;
        let mut empty_dst = [0u8; 8];
        decode_and_execute_sequences(
            &[0],
            &mut FastSeqTables::new(),
            &mut [1, 4, 8],
            &[],
            0,
            &mut empty_dst,
            &mut empty_out_pos,
            0,
            0,
            1024,
            &[],
            128,
            OutputLimit::None,
        )
        .unwrap();
        assert_eq!(empty_out_pos, 4);
        let mut p_err = 0usize;
        assert!(
            update_all_fast_slots_at(
                SimdLevel::Scalar,
                &[0],
                &mut p_err,
                SeqMode::Rle,
                SeqMode::Rle,
                SeqMode::Predefined,
                &mut FastSeqTables::new()
            )
            .is_err()
        );
        p_err = 0;
        assert!(
            update_all_fast_slots_at(
                SimdLevel::Scalar,
                &[0, 0],
                &mut p_err,
                SeqMode::Rle,
                SeqMode::Rle,
                SeqMode::Rle,
                &mut FastSeqTables::new()
            )
            .is_err()
        );

        // Cover update_all_fast_slots_core (with FseCompressed LL) error paths for OF (903) and ML (917), plus RLE OOB/Repeat.
        let (nb_w0, pw0) = parse_nb_seq(&enc_w).unwrap();
        let _ = nb_w0;
        let fse_ll_hdr = &enc_w[pw0 + 1..];
        let mut t_fse_err = FastSeqTables::new();
        let mut p_fse = 0usize;
        let _ = update_all_fast_slots_core(
            fse_ll_hdr,
            &mut p_fse,
            SeqMode::FseCompressed,
            SeqMode::Rle,
            SeqMode::Predefined,
            &mut t_fse_err,
        );
        // Extract exact LL FSE header length using parse via FseTable::decode_header:
        let (_, ll_hdr_len) =
            FseTable::decode_header(fse_ll_hdr, LL_MAX_CODE, LL_ML_MAX_TABLELOG).unwrap();
        let ll_only = &fse_ll_hdr[..ll_hdr_len];
        for (om, mm, extra) in [
            (SeqMode::Rle, SeqMode::Predefined, vec![]), // 903: OF UnexpectedEof
            (SeqMode::Predefined, SeqMode::Rle, vec![]), // 917: ML UnexpectedEof
            (SeqMode::Rle, SeqMode::Predefined, vec![255]), // OF RLE sym > max
            (SeqMode::Predefined, SeqMode::Rle, vec![255]), // ML RLE sym > max
            (SeqMode::Repeat, SeqMode::Predefined, vec![]), // OF Repeat uninit
            (SeqMode::Predefined, SeqMode::Repeat, vec![]), // ML Repeat uninit
        ] {
            let mut buf = ll_only.to_vec();
            buf.extend_from_slice(&extra);
            let mut p_k = 0usize;
            assert!(
                update_all_fast_slots_at(
                    SimdLevel::Scalar,
                    &buf,
                    &mut p_k,
                    SeqMode::FseCompressed,
                    om,
                    mm,
                    &mut FastSeqTables::new()
                )
                .is_err()
            );
        }
        let mut dummy_slot = [SeqSymbol::default(); 512];
        assert!(fill_slice_from_normalized_core::<SlotOf>(&mut dummy_slot, &[1; 16], 4).is_err());
        assert!(fill_slice_from_normalized_core::<SlotMl>(&mut dummy_slot, &[1; 16], 4).is_err());
        assert!(fill_slice_from_normalized_core::<SlotOf>(&mut dummy_slot, &[-2, 17], 5).is_err());
        assert!(fill_slice_from_normalized_core::<SlotMl>(&mut dummy_slot, &[-2, 17], 5).is_err());

        // Cover SlowForSmall<true>::can_resume all boolean branches.
        let tw_need_lits = 64usize;
        assert!(SlowForSmall::<true>::can_resume(
            &tw.table,
            0,
            0,
            0,
            16,
            64,
            tw_need_lits
        ));
        assert!(!SlowForSmall::<true>::can_resume(
            &tw.table,
            0,
            0,
            0,
            15,
            64,
            tw_need_lits
        ));
        assert!(!SlowForSmall::<true>::can_resume(
            &tw.table,
            0,
            0,
            0,
            16,
            63,
            tw_need_lits
        ));
        assert!(!SlowForSmall::<true>::can_resume(
            &tw.table,
            0,
            0,
            0,
            16,
            64,
            tw_need_lits - 1
        ));

        // Cover exec_fast_arm_pair returning Err from exec_fast_arm_general_loop_at (2621) after short_runs >= 64.
        let mut pair_seqs = Vec::new();
        for _ in 0..12 {
            pair_seqs.push(Sequence {
                lit_length: 80,
                match_length: 4,
                offset: 10,
            });
            pair_seqs.push(Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 10,
            });
        }
        pair_seqs.extend((0..60u32).map(|k| Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 2048 + k,
        }));
        let mut r_pair = INITIAL_REPCODES;
        let mut enc_pair = Vec::new();
        encode_sequences(&pair_seqs, &mut r_pair, &mut enc_pair).unwrap();
        let (nb_p, mut pp) = parse_nb_seq(&enc_pair).unwrap();
        let mbp = enc_pair[pp];
        pp += 1;
        let mut tp = FastSeqTables::new();
        let (ltp, otp, mtp) = update_all_fast_slots_at(
            SimdLevel::Scalar,
            &enc_pair,
            &mut pp,
            SeqMode::from_bits(mbp >> 6),
            SeqMode::from_bits((mbp >> 4) & 3),
            SeqMode::from_bits((mbp >> 2) & 3),
            &mut tp,
        )
        .unwrap();
        let (lp0, op0, mp0, bcp, bconsp, ptrp, bytesp) =
            init_fast_reader(&enc_pair[pp..], ltp, otp, mtp);
        let ctx_p = FastCtx {
            bytes: bytesp,
            tbl: &tp.table,
            branchless_rep: tp.of_branchless,
        };
        let mut dp = vec![b'P'; 4096];
        let mut stp = FastLoopState {
            rem_seq: nb_p - 1,
            out_p: 64,
            lit_cursor: 0,
            ll_state: lp0,
            of_state: op0,
            ml_state: mp0,
            bc: bcp,
            bcons: bconsp,
            ptr: ptrp,
            window_usize: 512,
            rep: INITIAL_REPCODES,
        };
        assert!(
            exec_fast_sequences_no_dict_at::<WinBounded>(
                SimdLevel::detect(),
                &mut dp,
                &lits_big,
                &ctx_p,
                &mut stp,
            )
            .is_err()
        );

        // Cover truncation error paths across decode_sequences & decode_and_execute_sequences + OutputLimit check.
        let tr_seqs: Vec<Sequence> = (0..16u32)
            .map(|k| Sequence {
                lit_length: if k % 3 == 0 { 100 } else { 1 + (k % 15) },
                match_length: if k % 4 == 0 { 100 } else { 4 + (k % 12) },
                offset: 16 + (k * 29),
            })
            .collect();
        let mut enc_tr = Vec::new();
        let mut r_tr = INITIAL_REPCODES;
        encode_sequences(&tr_seqs, &mut r_tr, &mut enc_tr).unwrap();
        for pref in 0..enc_tr.len() {
            let _ = decode_sequences(
                &enc_tr[..pref],
                &mut SequenceTables::default(),
                &mut [1, 4, 8],
                &mut dec_out,
            );
            let mut op_tr = 128usize;
            let mut d_tr = vec![b'T'; 8192];
            let _ = decode_and_execute_sequences(
                &enc_tr[..pref],
                &mut FastSeqTables::new(),
                &mut [1, 4, 8],
                &lits_big,
                2048,
                &mut d_tr,
                &mut op_tr,
                0,
                0,
                4096,
                &[],
                8192,
                OutputLimit::None,
            );
        }
        let tr2 = [Sequence {
            lit_length: 4,
            match_length: 8,
            offset: 16,
        }];
        let mut enc_tr2 = Vec::new();
        encode_sequences(&tr2, &mut [1, 4, 8], &mut enc_tr2).unwrap();
        let mut op_lim = 128usize;
        let mut d_lim = vec![b'T'; 512];
        assert!(
            decode_and_execute_sequences(
                &enc_tr2,
                &mut FastSeqTables::new(),
                &mut [1, 4, 8],
                &lits_big,
                128,
                &mut d_lim,
                &mut op_lim,
                0,
                0,
                1024,
                &[],
                512,
                OutputLimit::MaxOutput(200),
            )
            .is_err()
        );
        let mut op_ro = 64usize;
        let mut d_ro = vec![b'R'; 256];
        assert!(
            decode_and_execute_sequences(
                &bad_enc,
                &mut FastSeqTables::new(),
                &mut [1, 4, 8],
                &lits_big,
                16,
                &mut d_ro,
                &mut op_ro,
                0,
                0,
                1024,
                &[],
                256,
                OutputLimit::None,
            )
            .is_err()
        );

        // Exact bit-length EOF sweep on 2-seq Predefined block ([2, 0x00, ...]) for read_bits error paths.
        for all_ones in [false, true] {
            for bitlen in 0u32..=42 {
                let nbytes = ((bitlen + 8) / 8) as usize;
                let mut v = if all_ones {
                    vec![0xFFu8; nbytes]
                } else {
                    vec![0u8; nbytes]
                };
                let last = v.last_mut().unwrap();
                let top = 1u8 << (bitlen % 8);
                *last = (*last & (top - 1)) | top;
                let mut blk = vec![2u8, 0x00];
                blk.extend_from_slice(&v);
                let _ = decode_sequences(
                    &blk,
                    &mut SequenceTables::default(),
                    &mut [1, 4, 8],
                    &mut dec_out,
                );
                let mut op_b = 64usize;
                let mut d_b = vec![b'B'; 256];
                let _ = decode_and_execute_sequences(
                    &blk,
                    &mut FastSeqTables::new(),
                    &mut [1, 4, 8],
                    &lits_big,
                    128,
                    &mut d_b,
                    &mut op_b,
                    0,
                    0,
                    1024,
                    &[],
                    256,
                    OutputLimit::None,
                );
            }
        }
    }
}
