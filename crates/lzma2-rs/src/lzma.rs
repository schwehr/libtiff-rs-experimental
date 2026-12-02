// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LZMA1 properties, presets, dictionary ring buffer, probability model, and encoder/decoder cores.

use crate::error::{LzmaError, Result};
use crate::match_finder::{MATCH_SCRATCH_CAP, Match, MatchFinder, MatchFinderKind, ZERO_MATCH};
use crate::range_coder::{
    K_BIT_MODEL_TOTAL, K_NUM_MOVE_BITS, K_TOP_VALUE, PROB_INIT, RangeDecoder, RangeEncoder,
    bit_price_fast, bit_price0_fast, bit_price1_fast, bit_tree_reverse_price, direct_bits_price,
};

const FAST_BIAS_0: u32 = K_BIT_MODEL_TOTAL - (1 << K_NUM_MOVE_BITS) + 1;

#[inline]
fn fast_sel_u32(cond: bool, on_true: u32, on_false: u32) -> u32 {
    core::hint::select_unpredictable(cond, on_true, on_false)
}

#[inline]
fn fast_sel_usize(cond: bool, on_true: usize, on_false: usize) -> usize {
    core::hint::select_unpredictable(cond, on_true, on_false)
}

macro_rules! rc_norm_win {
    ($win:ident, $wi:ident, $range:ident, $code:ident) => {
        if $range < K_TOP_VALUE {
            $range <<= 8;
            $code = ($code << 8) | u32::from($win[$wi & 4095]);
            $wi += 1;
        }
    };
}

macro_rules! pps_step_win {
    ($t:ident, $s:ident, $pa:ident, $pb:ident, $cur_mask:expr, $next_mask:expr, $win:ident, $wi:ident, $range:ident, $code:ident) => {{
        rc_norm_win!($win, $wi, $range, $code);
        let sc = ($s as usize) & ($cur_mask >> 1);
        let s0 = sc << 1;
        let alt = u32::from($t[s0 + 1]);
        let bound = ($range >> 11) * $pa;
        let r1 = $range - bound;
        let p_zero = $pa.wrapping_sub(FAST_BIAS_0);
        let (c1, lt) = $code.overflowing_sub(bound);
        $range = fast_sel_u32(lt, bound, r1);
        $code = fast_sel_u32(lt, $code, c1);
        $pb = fast_sel_u32(lt, $pb, alt);
        let upd = fast_sel_u32(lt, p_zero, $pa);
        $t[sc] = $pa.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
        $s = ((s0 as u32) + 1).wrapping_sub(u32::from(lt));
        $pa = u32::from($t[(($s as usize) << 1) & $next_mask]);
    }};
}

macro_rules! pps_penult_win {
    ($t:ident, $s:ident, $pa:ident, $pb:ident, $cur_mask:expr, $win:ident, $wi:ident, $range:ident, $code:ident) => {{
        rc_norm_win!($win, $wi, $range, $code);
        let sc = ($s as usize) & ($cur_mask >> 1);
        let s0 = sc << 1;
        let alt = u32::from($t[s0 + 1]);
        let bound = ($range >> 11) * $pa;
        let r1 = $range - bound;
        let p_zero = $pa.wrapping_sub(FAST_BIAS_0);
        let (c1, lt) = $code.overflowing_sub(bound);
        $range = fast_sel_u32(lt, bound, r1);
        $code = fast_sel_u32(lt, $code, c1);
        $pb = fast_sel_u32(lt, $pb, alt);
        let upd = fast_sel_u32(lt, p_zero, $pa);
        $t[sc] = $pa.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
        $s = ((s0 as u32) + 1).wrapping_sub(u32::from(lt));
    }};
}

macro_rules! pps_last_win {
    ($t:ident, $s:ident, $pa:ident, $last_mask:expr, $win:ident, $wi:ident, $range:ident, $code:ident) => {{
        rc_norm_win!($win, $wi, $range, $code);
        let bound = ($range >> 11) * $pa;
        let r1 = $range - bound;
        let p_zero = $pa.wrapping_sub(FAST_BIAS_0);
        let (c1, lt) = $code.overflowing_sub(bound);
        $range = fast_sel_u32(lt, bound, r1);
        $code = fast_sel_u32(lt, $code, c1);
        let upd = fast_sel_u32(lt, p_zero, $pa);
        $t[($s as usize) & $last_mask] =
            $pa.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
        $s = (($s << 1) + 1).wrapping_sub(u32::from(lt));
    }};
}

/// Default compression preset (`6`, matching `xz` and `liblzma`).
pub const PRESET_DEFAULT: u32 = 6;
/// Extreme preset flag (`1 << 31`, matching `LZMA_PRESET_EXTREME` and `TIFFTAG_LZMAPRESET`).
pub const PRESET_EXTREME: u32 = 1 << 31;
/// Bitmask for preset level (`0..=9`).
pub const PRESET_LEVEL_MASK: u32 = 0x1F;
/// Minimum dictionary size (`4 KiB`).
pub const DICT_SIZE_MIN: u32 = 4096;
/// Maximum dictionary size supported by encoder (`1.5 GiB`).
pub const DICT_SIZE_MAX_ENC: u32 = (1 << 30) + (1 << 29);

const K_NUM_STATES: usize = 12;
const K_NUM_POS_STATES_MAX: usize = 16;
const K_NUM_LEN_TO_POS_STATES: usize = 4;
const K_NUM_ALIGN_BITS: u32 = 4;
const K_START_POS_MODEL_INDEX: u32 = 4;
const K_END_POS_MODEL_INDEX: u32 = 14;
const K_NUM_FULL_DISTANCES: usize = 128;
const K_MATCH_MIN_LEN: usize = 2;
const K_MATCH_MAX_LEN: usize = 273;
const K_NUM_OPTS: usize = 4096;
const K_INFINITY_PRICE: u32 = 1 << 30;
const LITERAL_BACK: u32 = u32::MAX;
const CHUNK_COMP_LIMIT: usize = 48 * 1024;
const LOOKAHEAD_RESERVE: usize = 4096;

const LITERAL_NEXT_STATE: [usize; K_NUM_STATES] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5];
const LITERAL_NEXT_STATE_16: [usize; 16] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5, 0, 0, 0, 0];

/// Compression mode (`LZMA_MODE_FAST` vs `LZMA_MODE_NORMAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionMode {
    /// Greedy / lazy fast mode (`presets 0..=3`).
    Fast,
    /// Dynamic-programming optimal parser (`presets 4..=9` and `PRESET_EXTREME`).
    Normal,
}

/// Validated LZMA1 literal/position context properties (`lc`, `lp`, `pb`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzmaProperties {
    /// Literal context bits (`0..=8`, `lc + lp <= 4` for LZMA2).
    pub lc: u8,
    /// Literal position bits (`0..=4`).
    pub lp: u8,
    /// Position alignment bits (`0..=4`).
    pub pb: u8,
}

impl Default for LzmaProperties {
    fn default() -> Self {
        Self {
            lc: 3,
            lp: 0,
            pb: 2,
        }
    }
}

impl LzmaProperties {
    /// Construct and validate LZMA1 properties (`lc <= 8`, `lp <= 4`, `pb <= 4`).
    pub fn new(lc: u8, lp: u8, pb: u8) -> Result<Self> {
        if lc > 8 || lp > 4 || pb > 4 {
            return Err(LzmaError::InvalidOptions(
                "LZMA properties out of range (lc<=8, lp<=4, pb<=4)",
            ));
        }
        Ok(Self { lc, lp, pb })
    }

    /// Enforce LZMA2 restriction (`lc + lp <= 4`, `pb <= 4`).
    pub fn validate_lzma2(self) -> Result<()> {
        if u16::from(self.lc) + u16::from(self.lp) > 4 || self.pb > 4 {
            return Err(LzmaError::InvalidOptions(
                "LZMA2 requires lc + lp <= 4 and pb <= 4",
            ));
        }
        Ok(())
    }

    /// Encode `(lc, lp, pb)` into the canonical LZMA single-byte properties value (`0..=224`).
    pub fn encode(self) -> Result<u8> {
        if self.lc > 8 || self.lp > 4 || self.pb > 4 {
            return Err(LzmaError::InvalidOptions(
                "LZMA properties out of range for encoding",
            ));
        }
        Ok((self.pb * 5 + self.lp) * 9 + self.lc)
    }

    /// Decode a single-byte LZMA properties value (`0..=224`).
    pub fn decode(byte: u8) -> Result<Self> {
        if byte > (4 * 5 + 4) * 9 + 8 {
            return Err(LzmaError::CorruptData(
                "invalid LZMA properties byte (>224)",
            ));
        }
        let pb = byte / 45;
        let rem = byte % 45;
        let lp = rem / 9;
        let lc = rem % 9;
        Ok(Self { lc, lp, pb })
    }

    /// Decode a single-byte LZMA2 properties value and enforce `lc + lp <= 4`.
    pub fn decode_lzma2(byte: u8) -> Result<Self> {
        let props = Self::decode(byte)?;
        if props.lc + props.lp > 4 {
            return Err(LzmaError::CorruptData(
                "LZMA2 properties violate lc + lp <= 4",
            ));
        }
        Ok(props)
    }
}

/// LZMA encoder configuration matching `liblzma` `lzma_options_lzma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzmaOptions {
    /// Dictionary size in bytes (`>= 4096`).
    pub dict_size: u32,
    /// Literal/position context properties.
    pub props: LzmaProperties,
    /// Fast vs Normal (optimal parser) mode.
    pub mode: CompressionMode,
    /// Nice match length (`3..=273` for HC3, `4..=273` for HC4/BT4).
    pub nice_len: u32,
    /// Match finder algorithm.
    pub mf: MatchFinderKind,
    /// Maximum search depth (`0` selects an automatic default).
    pub depth: u32,
}

impl Default for LzmaOptions {
    fn default() -> Self {
        Self::from_preset(PRESET_DEFAULT).expect("default preset 6 is valid")
    }
}

impl LzmaOptions {
    /// Construct encoder options from a preset (`0..=9` optionally OR'd with [`PRESET_EXTREME`]).
    pub fn from_preset(preset: u32) -> Result<Self> {
        if (preset & !(PRESET_LEVEL_MASK | PRESET_EXTREME)) != 0 {
            return Err(LzmaError::InvalidOptions("unsupported preset flags"));
        }
        let level = preset & PRESET_LEVEL_MASK;
        if level > 9 {
            return Err(LzmaError::InvalidOptions("preset level must be 0..=9"));
        }
        let extreme = (preset & PRESET_EXTREME) != 0;
        let dict_shift = [18u32, 20, 21, 22, 22, 23, 23, 24, 25, 26][level as usize];
        let dict_size = 1u32 << dict_shift;

        let (mode, mf, nice_len, depth) = if extreme {
            match level {
                3 | 5 => (CompressionMode::Normal, MatchFinderKind::Bt4, 192, 0),
                _ => (CompressionMode::Normal, MatchFinderKind::Bt4, 273, 512),
            }
        } else {
            match level {
                0 => (CompressionMode::Fast, MatchFinderKind::Hc3, 128, 4),
                1 => (CompressionMode::Fast, MatchFinderKind::Hc4, 128, 8),
                2 => (CompressionMode::Fast, MatchFinderKind::Hc4, 273, 24),
                3 => (CompressionMode::Fast, MatchFinderKind::Hc4, 273, 48),
                4 => (CompressionMode::Normal, MatchFinderKind::Bt4, 16, 0),
                5 => (CompressionMode::Normal, MatchFinderKind::Bt4, 32, 0),
                _ => (CompressionMode::Normal, MatchFinderKind::Bt4, 64, 0),
            }
        };

        Ok(Self {
            dict_size,
            props: LzmaProperties::default(),
            mode,
            nice_len,
            mf,
            depth,
        })
    }

    /// Validate options for LZMA2 encoding.
    pub fn validate(&self) -> Result<()> {
        if self.dict_size < DICT_SIZE_MIN || self.dict_size > DICT_SIZE_MAX_ENC {
            return Err(LzmaError::InvalidOptions(
                "encoder dict_size must be in 4096..=1.5GiB",
            ));
        }
        self.props.validate_lzma2()?;
        let min_nice = if self.mf == MatchFinderKind::Hc3 {
            3
        } else {
            4
        };
        if self.nice_len < min_nice || self.nice_len > K_MATCH_MAX_LEN as u32 {
            return Err(LzmaError::InvalidOptions("nice_len out of range"));
        }
        Ok(())
    }
}

/// Decode an XZ LZMA2 1-byte Filter Properties field into a dictionary size in bytes.
pub fn decode_dict_size_prop(prop: u8) -> Result<u32> {
    if (prop & 0xC0) != 0 {
        return Err(LzmaError::InvalidStreamFlags);
    }
    let bits = prop & 0x3F;
    if bits > 40 {
        return Err(LzmaError::UnsupportedFilter(0x21));
    }
    if bits == 40 {
        Ok(u32::MAX)
    } else {
        Ok((2u32 | u32::from(bits & 1)) << (u32::from(bits) / 2 + 11))
    }
}

/// Encode a dictionary size (`>= 4096`) into the smallest XZ LZMA2 1-byte property code `>= dict_size`.
#[must_use]
pub fn encode_dict_size_prop(dict_size: u32) -> u8 {
    let clamped = dict_size.max(DICT_SIZE_MIN);
    for bits in 0u8..=39 {
        let size = (2u32 | u32::from(bits & 1)) << (u32::from(bits) / 2 + 11);
        if size >= clamped {
            return bits;
        }
    }
    40
}

#[derive(Debug, Clone)]
struct LenProbs {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; K_NUM_POS_STATES_MAX],
    mid: [[u16; 8]; K_NUM_POS_STATES_MAX],
    high: [u16; 256],
}

impl LenProbs {
    fn new() -> Self {
        Self {
            choice: PROB_INIT,
            choice2: PROB_INIT,
            low: [[PROB_INIT; 8]; K_NUM_POS_STATES_MAX],
            mid: [[PROB_INIT; 8]; K_NUM_POS_STATES_MAX],
            high: [PROB_INIT; 256],
        }
    }

    fn reset(&mut self) {
        self.choice = PROB_INIT;
        self.choice2 = PROB_INIT;
        self.low.fill([PROB_INIT; 8]);
        self.mid.fill([PROB_INIT; 8]);
        self.high.fill(PROB_INIT);
    }

    fn encode(&mut self, rc: &mut RangeEncoder, len: usize, pos_state: usize) {
        let mut sym = (len - K_MATCH_MIN_LEN) as u32;
        if sym < 8 {
            rc.encode_bit(&mut self.choice, 0);
            rc.encode_bit_tree(&mut self.low[pos_state], 3, sym);
        } else {
            rc.encode_bit(&mut self.choice, 1);
            sym -= 8;
            if sym < 8 {
                rc.encode_bit(&mut self.choice2, 0);
                rc.encode_bit_tree(&mut self.mid[pos_state], 3, sym);
            } else {
                rc.encode_bit(&mut self.choice2, 1);
                rc.encode_bit_tree(&mut self.high, 8, sym - 8);
            }
        }
    }

    #[inline]
    fn fill_prices(&self, pos_state: usize, out: &mut [u32; 272]) {
        let a0 = bit_price0_fast(self.choice);
        let a1 = bit_price1_fast(self.choice);
        let b0 = a1 + bit_price0_fast(self.choice2);
        let b1 = a1 + bit_price1_fast(self.choice2);
        let low = &self.low[pos_state];
        let mid = &self.mid[pos_state];
        for i in 0..8usize {
            let mut p = a0;
            p += bit_price_fast(low[1], ((i >> 2) & 1) as u32);
            p += bit_price_fast(low[2 + ((i >> 2) & 1)], ((i >> 1) & 1) as u32);
            p += bit_price_fast(low[4 + ((i >> 1) & 3)], (i & 1) as u32);
            out[i] = p;
        }
        for i in 0..8usize {
            let mut p = b0;
            p += bit_price_fast(mid[1], ((i >> 2) & 1) as u32);
            p += bit_price_fast(mid[2 + ((i >> 2) & 1)], ((i >> 1) & 1) as u32);
            p += bit_price_fast(mid[4 + ((i >> 1) & 3)], (i & 1) as u32);
            out[8 + i] = p;
        }
        let mut tree_prices = [0u32; 512];
        tree_prices[1] = b1;
        for m in 1..256usize {
            let base = tree_prices[m];
            let prob = self.high[m];
            tree_prices[m << 1] = base + bit_price0_fast(prob);
            tree_prices[(m << 1) | 1] = base + bit_price1_fast(prob);
        }
        out[16..272].copy_from_slice(&tree_prices[256..512]);
    }
}

#[derive(Debug, Clone)]
struct LzmaCoreProbs {
    is_match: [u16; 256],
    is_rep: [u16; 16],
    is_rep_g0: [u16; 16],
    is_rep_g1: [u16; 16],
    is_rep_g2: [u16; 16],
    is_rep0_long: [u16; 256],
    pos_slot: [[u16; 64]; K_NUM_LEN_TO_POS_STATES],
    pos_decoders: [u16; 128],
    pos_align: [u16; 16],
    match_len: LenProbs,
    rep_len: LenProbs,
    lit_default: [[u16; 0x300]; 8],
}

impl LzmaCoreProbs {
    fn new() -> Self {
        Self {
            is_match: [PROB_INIT; 256],
            is_rep: [PROB_INIT; 16],
            is_rep_g0: [PROB_INIT; 16],
            is_rep_g1: [PROB_INIT; 16],
            is_rep_g2: [PROB_INIT; 16],
            is_rep0_long: [PROB_INIT; 256],
            pos_slot: [[PROB_INIT; 64]; K_NUM_LEN_TO_POS_STATES],
            pos_decoders: [PROB_INIT; 128],
            pos_align: [PROB_INIT; 16],
            match_len: LenProbs::new(),
            rep_len: LenProbs::new(),
            lit_default: [[PROB_INIT; 0x300]; 8],
        }
    }

    fn reset(&mut self) {
        self.is_match.fill(PROB_INIT);
        self.is_rep.fill(PROB_INIT);
        self.is_rep_g0.fill(PROB_INIT);
        self.is_rep_g1.fill(PROB_INIT);
        self.is_rep_g2.fill(PROB_INIT);
        self.is_rep0_long.fill(PROB_INIT);
        self.pos_slot.fill([PROB_INIT; 64]);
        self.pos_decoders.fill(PROB_INIT);
        self.pos_align.fill(PROB_INIT);
        self.match_len.reset();
        self.rep_len.reset();
        self.lit_default.fill([PROB_INIT; 0x300]);
    }
}

#[derive(Debug, Clone)]
struct LzmaProbs {
    core: Box<LzmaCoreProbs>,
    lit_extra: Vec<u16>,
}

impl core::ops::Deref for LzmaProbs {
    type Target = LzmaCoreProbs;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

impl core::ops::DerefMut for LzmaProbs {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.core
    }
}

impl LzmaProbs {
    fn new(props: LzmaProperties) -> Self {
        let lit_len = 0x300usize << (props.lc + props.lp);
        let lit_extra = if lit_len > 8 * 0x300 {
            vec![PROB_INIT; lit_len]
        } else {
            Vec::new()
        };
        Self {
            core: Box::new(LzmaCoreProbs::new()),
            lit_extra,
        }
    }

    fn reset(&mut self, props: LzmaProperties) {
        self.core.reset();
        let lit_len = 0x300usize << (props.lc + props.lp);
        if lit_len > 8 * 0x300 {
            self.lit_extra.resize(lit_len, PROB_INIT);
            self.lit_extra.fill(PROB_INIT);
        } else {
            self.lit_extra.clear();
        }
    }

    #[inline]
    fn lit_slice(&self) -> &[u16] {
        if self.lit_extra.is_empty() {
            self.core.lit_default.as_flattened()
        } else {
            &self.lit_extra
        }
    }

    #[inline]
    fn lit_slice_mut(&mut self) -> &mut [u16] {
        if self.lit_extra.is_empty() {
            self.core.lit_default.as_flattened_mut()
        } else {
            &mut self.lit_extra
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
struct LenDecProbs {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; K_NUM_POS_STATES_MAX],
    mid: [[u16; 8]; K_NUM_POS_STATES_MAX],
    high: [u16; 256],
}

impl LenDecProbs {
    fn new() -> Self {
        Self {
            choice: PROB_INIT,
            choice2: PROB_INIT,
            low: [[PROB_INIT; 8]; K_NUM_POS_STATES_MAX],
            mid: [[PROB_INIT; 8]; K_NUM_POS_STATES_MAX],
            high: [PROB_INIT; 256],
        }
    }

    fn reset(&mut self) {
        self.choice = PROB_INIT;
        self.choice2 = PROB_INIT;
        self.low.fill([PROB_INIT; 8]);
        self.mid.fill([PROB_INIT; 8]);
        self.high.fill(PROB_INIT);
    }

    #[inline]
    fn decode(
        &mut self,
        rc: &mut RangeDecoder,
        pos_state: usize,
        src: &[u8],
        pos: &mut usize,
    ) -> Result<usize> {
        let bit0 = rc
            .decode_bit(&mut self.choice, src, pos)
            .map_err(|_| LzmaError::CorruptData("truncated LZMA len choice0"))?;
        if bit0 == 0 {
            let sym = rc
                .decode_bit_tree(&mut self.low[pos_state], 3, src, pos)
                .map_err(|_| LzmaError::CorruptData("truncated LZMA len low"))?;
            return Ok(K_MATCH_MIN_LEN + sym as usize);
        }
        let bit1 = rc
            .decode_bit(&mut self.choice2, src, pos)
            .map_err(|_| LzmaError::CorruptData("truncated LZMA len choice1"))?;
        if bit1 == 0 {
            let sym = rc
                .decode_bit_tree(&mut self.mid[pos_state], 3, src, pos)
                .map_err(|_| LzmaError::CorruptData("truncated LZMA len mid"))?;
            return Ok(K_MATCH_MIN_LEN + 8 + sym as usize);
        }
        let sym = rc
            .decode_bit_tree(&mut self.high, 8, src, pos)
            .map_err(|_| LzmaError::CorruptData("truncated LZMA len high"))?;
        Ok(K_MATCH_MIN_LEN + 16 + sym as usize)
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
struct LzmaDecCoreProbs {
    is_match: [u16; 256],
    is_rep0_long: [u16; 256],
    is_rep: [u16; 16],
    is_rep_g0: [u16; 16],
    is_rep_g1: [u16; 16],
    is_rep_g2: [u16; 16],
    pos_slot: [[u16; 64]; K_NUM_LEN_TO_POS_STATES],
    pos_decoders: [u16; 128],
    pos_align: [u16; 16],
    match_len: LenDecProbs,
    rep_len: LenDecProbs,
    rep_fast: [u32; 4],
    dict_cap_fast: usize,
    state_fast: usize,
    pos_limit_fast: usize,
    lit_default: [[u16; 0x300]; 8],
}

impl LzmaDecCoreProbs {
    fn new() -> Self {
        Self {
            is_match: [PROB_INIT; 256],
            is_rep0_long: [PROB_INIT; 256],
            is_rep: [PROB_INIT; 16],
            is_rep_g0: [PROB_INIT; 16],
            is_rep_g1: [PROB_INIT; 16],
            is_rep_g2: [PROB_INIT; 16],
            pos_slot: [[PROB_INIT; 64]; K_NUM_LEN_TO_POS_STATES],
            pos_decoders: [PROB_INIT; 128],
            pos_align: [PROB_INIT; 16],
            match_len: LenDecProbs::new(),
            rep_len: LenDecProbs::new(),
            rep_fast: [0; 4],
            dict_cap_fast: 0,
            state_fast: 0,
            pos_limit_fast: 0,
            lit_default: [[PROB_INIT; 0x300]; 8],
        }
    }

    #[cold]
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    fn reset(&mut self) {
        self.is_match.fill(PROB_INIT);
        self.is_rep0_long.fill(PROB_INIT);
        self.is_rep.fill(PROB_INIT);
        self.is_rep_g0.fill(PROB_INIT);
        self.is_rep_g1.fill(PROB_INIT);
        self.is_rep_g2.fill(PROB_INIT);
        self.pos_slot.fill([PROB_INIT; 64]);
        self.pos_decoders.fill(PROB_INIT);
        self.pos_align.fill(PROB_INIT);
        self.match_len.reset();
        self.rep_len.reset();
        self.lit_default.fill([PROB_INIT; 0x300]);
    }
}

#[derive(Debug, Clone)]
struct LzmaDecProbs {
    core: Option<Box<LzmaDecCoreProbs>>,
    lit_extra: Vec<u16>,
}

impl LzmaDecProbs {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(props: LzmaProperties) -> Self {
        let lit_len = 0x300usize << (props.lc + props.lp);
        let lit_extra = if lit_len > 8 * 0x300 {
            vec![PROB_INIT; lit_len]
        } else {
            Vec::new()
        };
        Self {
            core: Some(Box::new(LzmaDecCoreProbs::new())),
            lit_extra,
        }
    }

    #[inline]
    fn new_uninit() -> Self {
        Self {
            core: None,
            lit_extra: Vec::new(),
        }
    }

    fn reset(&mut self, props: LzmaProperties) {
        if let Some(core) = self.core.as_deref_mut() {
            core.reset();
        } else {
            self.core = Some(LzmaDecCoreProbs::new_boxed());
        }
        let lit_len = 0x300usize << (props.lc + props.lp);
        if lit_len > 8 * 0x300 {
            self.lit_extra.resize(lit_len, PROB_INIT);
            self.lit_extra.fill(PROB_INIT);
        } else {
            self.lit_extra.clear();
        }
    }

    #[inline]
    fn lit_slice_len(&self) -> usize {
        if self.lit_extra.is_empty() {
            8 * 0x300
        } else {
            self.lit_extra.len()
        }
    }

    #[inline]
    fn lit_slice_mut_parts<'a>(
        core: &'a mut LzmaDecCoreProbs,
        lit_extra: &'a mut [u16],
    ) -> &'a mut [u16] {
        if lit_extra.is_empty() {
            core.lit_default.as_flattened_mut()
        } else {
            lit_extra
        }
    }
}

struct FastState<'a> {
    probs: &'a mut LzmaDecCoreProbs,
    rep: [u32; 4],
    state: usize,
    range: u32,
    code: u32,
    dict_cap: usize,
    dict_pos: usize,
    pos_bias: usize,
}

/// Lazy-growing circular dictionary ring buffer used by LZMA2 decoding.
#[derive(Debug, Clone)]
pub(crate) struct Dict {
    pub(crate) buf: Vec<u8>,
    capacity: usize,
    pub(crate) pos: usize,
    dirty_end: usize,
    full: bool,
    total_pos: u64,
    pending_emit: usize,
    pub(crate) direct: bool,
    pub(crate) hist_start: usize,
    max_direct_cap: usize,
}

thread_local! {
    static DICT_RING_BUF_CACHE: core::cell::RefCell<Vec<u8>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

impl Drop for Dict {
    fn drop(&mut self) {
        if !self.direct && (65_536..=4 * 1024 * 1024).contains(&self.buf.capacity()) {
            let clear_len = if self.full {
                self.buf.len()
            } else {
                self.dirty_end
                    .max(self.pos)
                    .saturating_add(32)
                    .min(self.buf.len())
            };
            self.buf[..clear_len].fill(0);
            let buf = core::mem::take(&mut self.buf);
            let _ = DICT_RING_BUF_CACHE.try_with(|cell| {
                if let Ok(mut cached) = cell.try_borrow_mut()
                    && buf.capacity() > cached.capacity()
                {
                    *cached = buf;
                }
            });
        }
    }
}

pub(crate) trait LzmaHistory {
    fn total_pos(&self) -> u64;
    fn valid_history(&self) -> usize;
    fn get_byte(&self, dist: usize) -> u8;
    fn put_byte(&mut self, b: u8);
    fn copy_match(&mut self, dist: usize, len: usize);
}

struct LinearHistory<'a> {
    buf: &'a mut [u8],
    pos: usize,
    capacity: usize,
    total_pos: u64,
}

impl LzmaHistory for LinearHistory<'_> {
    #[inline]
    fn total_pos(&self) -> u64 {
        self.total_pos
    }

    #[inline]
    fn valid_history(&self) -> usize {
        self.pos.min(self.capacity)
    }

    #[inline]
    fn get_byte(&self, dist: usize) -> u8 {
        self.buf[self.pos - 1 - dist]
    }

    #[inline]
    fn put_byte(&mut self, b: u8) {
        self.buf[self.pos] = b;
        self.pos += 1;
        self.total_pos += 1;
    }

    #[inline]
    fn copy_match(&mut self, dist: usize, len: usize) {
        let back = dist + 1;
        if back >= len {
            let src = self.pos - back;
            self.buf.copy_within(src..src + len, self.pos);
        } else if dist == 0 {
            let b = self.buf[self.pos - 1];
            self.buf[self.pos..self.pos + len].fill(b);
        } else {
            for i in 0..len {
                self.buf[self.pos + i] = self.buf[self.pos + i - back];
            }
        }
        self.pos += len;
        self.total_pos += len as u64;
    }
}

impl LzmaHistory for Dict {
    #[inline]
    fn total_pos(&self) -> u64 {
        self.total_pos
    }

    #[inline]
    fn valid_history(&self) -> usize {
        Dict::valid_history(self)
    }

    #[inline]
    fn get_byte(&self, dist: usize) -> u8 {
        Dict::get_byte(self, dist)
    }

    #[inline]
    fn put_byte(&mut self, b: u8) {
        Dict::put_byte(self, b);
    }

    #[inline]
    fn copy_match(&mut self, dist: usize, len: usize) {
        Dict::copy_match(self, dist, len);
    }
}

impl Dict {
    pub(crate) fn new(dict_size: u32) -> Self {
        let size = (dict_size as usize).max(DICT_SIZE_MIN as usize);
        Self {
            buf: Vec::new(),
            capacity: size,
            pos: 0,
            dirty_end: 0,
            full: false,
            total_pos: 0,
            pending_emit: 0,
            direct: false,
            hist_start: 0,
            max_direct_cap: usize::MAX,
        }
    }

    pub(crate) fn new_direct(
        dict_size: u32,
        initial_cap: usize,
        max_direct_cap: usize,
        prezero: bool,
    ) -> Self {
        let size = (dict_size as usize).max(DICT_SIZE_MIN as usize);
        let init_cap = initial_cap.max(4096).min(max_direct_cap.max(1));
        let buf = if prezero && init_cap >= 131_072 {
            vec![0u8; init_cap]
        } else {
            Vec::with_capacity(init_cap)
        };
        Self {
            buf,
            capacity: size,
            pos: 0,
            dirty_end: 0,
            full: false,
            total_pos: 0,
            pending_emit: 0,
            direct: true,
            hist_start: 0,
            max_direct_cap,
        }
    }

    pub(crate) fn reset(&mut self) {
        if self.direct {
            self.hist_start = self.pos;
        } else {
            self.dirty_end = if self.full {
                self.buf.len()
            } else {
                self.dirty_end.max(self.pos)
            };
            self.pos = 0;
            self.hist_start = 0;
            self.pending_emit = 0;
        }
        self.full = false;
        self.total_pos = 0;
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) fn is_slide(&self) -> bool {
        !self.direct && (131_072..=2 * 1024 * 1024).contains(&self.capacity)
    }

    #[inline]
    fn ring_buf_limit(&self) -> usize {
        if self.is_slide() {
            self.capacity
                .saturating_mul(3)
                .saturating_add(self.capacity >> 2)
                .min(4 * 1024 * 1024)
        } else {
            self.capacity
        }
    }

    #[cold]
    #[inline(never)]
    fn try_slide(&mut self, headroom: usize) {
        let keep_min = self.capacity.max(self.pending_emit);
        let shift = self.pos.saturating_sub(keep_min) & !15;
        if shift == 0 {
            return;
        }
        self.dirty_end = self.dirty_end.max(self.pos);
        let remain = self.pos - shift;
        self.buf.copy_within(shift..self.pos, 0);
        self.pos = remain;
        let _ = headroom;
    }

    #[inline]
    pub(crate) fn ensure_slide_headroom(&mut self, headroom: usize) {
        let limit = self.ring_buf_limit();
        if self.is_slide() && self.pos.saturating_add(headroom) >= limit {
            self.try_slide(headroom);
        }
    }

    #[inline]
    pub(crate) fn valid_history(&self) -> usize {
        if self.full {
            self.capacity
        } else {
            (self.pos - self.hist_start).min(self.capacity)
        }
    }

    #[inline]
    pub(crate) const fn total_pos(&self) -> u64 {
        self.total_pos
    }

    #[inline]
    pub(crate) const fn pending_emit(&self) -> usize {
        self.pending_emit
    }

    #[inline]
    pub(crate) fn clear_pending_emit(&mut self) {
        self.pending_emit = 0;
    }

    #[inline]
    pub(crate) fn advance_total_pos(&mut self, n: usize) {
        self.total_pos += n as u64;
    }

    pub(crate) fn load_history(&mut self, written: &[u8], total_pos: u64) {
        self.dirty_end = if self.full {
            self.buf.len()
        } else {
            self.dirty_end.max(self.pos)
        };
        self.pos = 0;
        self.full = false;
        self.hist_start = 0;
        self.pending_emit = 0;
        self.total_pos = 0;
        if !written.is_empty() {
            self.put_uncompressed(written);
        }
        self.total_pos = total_pos;
    }

    /// Pre-reserve capacity without zero-filling for uncompressed chunk writes.
    pub(crate) fn reserve_chunk_cap(&mut self, uncomp_len: usize) {
        if !self.direct && !self.full {
            let limit = self.ring_buf_limit();
            let needed = self.pos.saturating_add(uncomp_len).min(limit);
            if needed > self.buf.capacity() {
                let base = if self.buf.capacity() == 0 {
                    4096
                } else {
                    self.buf.capacity().saturating_mul(2)
                };
                let target = needed.max(base).min(limit);
                self.buf.reserve(target.saturating_sub(self.buf.len()));
            }
        }
    }

    fn reserve_direct_cap(&mut self, needed: usize) {
        if needed > self.buf.capacity() {
            let cap = self.buf.capacity();
            let base = cap.saturating_mul(2).max(4096);
            let target = if needed <= self.max_direct_cap {
                needed.max(base).min(self.max_direct_cap)
            } else {
                needed
            };
            self.buf
                .reserve_exact(target.saturating_sub(self.buf.len()));
        }
    }

    /// Pre-size the dictionary buffer exponentially for an upcoming chunk of `uncomp_len` bytes.
    pub(crate) fn ensure_chunk_cap(&mut self, uncomp_len: usize) {
        if self.direct {
            let needed = self.pos.saturating_add(uncomp_len);
            if needed > self.buf.len() {
                self.reserve_direct_cap(needed);
                self.buf.resize(needed, 0);
            }
        } else if !self.full {
            let limit = self.ring_buf_limit();
            let slide = self.is_slide();
            if slide && self.pos.saturating_add(uncomp_len.min(512)) >= limit {
                self.try_slide(uncomp_len.min(512));
            }
            let raw_needed = self.pos.saturating_add(uncomp_len);
            let needed = if slide && self.pos.saturating_add(1) > limit {
                raw_needed.min(self.pos.saturating_add(uncomp_len.min(4096)))
            } else {
                raw_needed.min(limit)
            };
            if needed > self.buf.len() {
                if self.buf.capacity() == 0 && needed <= 4 * 1024 * 1024 {
                    let max_reuse = limit.saturating_mul(2);
                    let _ = DICT_RING_BUF_CACHE.try_with(|cell| {
                        if let Ok(mut cached) = cell.try_borrow_mut()
                            && cached.capacity() >= needed
                            && cached.capacity() <= max_reuse
                        {
                            self.buf = core::mem::take(&mut *cached);
                        }
                    });
                    if self.buf.len() > limit {
                        self.buf.truncate(limit);
                    }
                    if self.buf.len() >= needed {
                        return;
                    }
                }
                if needed > self.buf.capacity() {
                    let base = if self.buf.is_empty() {
                        if uncomp_len >= 16_384 && limit >= 1_048_576 {
                            limit.min(4 * 1024 * 1024)
                        } else {
                            4096
                        }
                    } else {
                        self.buf.capacity().saturating_mul(2)
                    };
                    let mut target = needed.max(base).min(limit.max(needed));
                    if slide && needed >= self.capacity {
                        target = target.max(limit);
                    }
                    if self.buf.capacity() == 0 && target >= 16_384 {
                        self.buf = vec![0u8; target];
                        return;
                    }
                    self.buf
                        .reserve_exact(target.saturating_sub(self.buf.len()));
                }
                self.buf.resize(needed, 0);
            }
        }
    }

    #[inline]
    pub(crate) fn get_byte(&self, dist: usize) -> u8 {
        let idx = if self.pos > dist {
            self.pos - 1 - dist
        } else {
            self.capacity - 1 - (dist - self.pos)
        };
        self.buf[idx]
    }

    #[inline]
    pub(crate) fn put_byte(&mut self, b: u8) {
        if self.direct {
            debug_assert!(self.pos < self.buf.len());
            self.buf[self.pos] = b;
            self.pos += 1;
            self.total_pos += 1;
            return;
        }
        if self.is_slide() {
            if self.pos >= self.buf.len() {
                self.ensure_chunk_cap(256);
            }
            self.buf[self.pos] = b;
            self.pos += 1;
            self.total_pos += 1;
            self.pending_emit += 1;
            return;
        }
        debug_assert!(self.pos < self.buf.len());
        self.buf[self.pos] = b;
        self.pos += 1;
        if self.pos == self.capacity {
            self.pos = 0;
            self.full = true;
        }
        self.total_pos += 1;
        self.pending_emit += 1;
    }

    pub(crate) fn copy_match(&mut self, dist: usize, len: usize) {
        if dist + 1 >= len
            && self.pos > dist
            && self.pos + len <= self.buf.len()
            && (self.direct || self.is_slide() || self.pos + len < self.capacity)
        {
            let src = self.pos - 1 - dist;
            self.buf.copy_within(src..src + len, self.pos);
            self.pos += len;
            self.total_pos += len as u64;
            if !self.direct {
                self.pending_emit += len;
            }
            return;
        }
        for _ in 0..len {
            let b = self.get_byte(dist);
            self.put_byte(b);
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn put_uncompressed_nowrap(&mut self, data: &[u8]) -> bool {
        let limit = self.ring_buf_limit();
        if !self.direct && self.pos + data.len() < limit {
            if !self.full && self.pos == self.buf.len() {
                self.buf.extend_from_slice(data);
                self.pos += data.len();
                self.total_pos += data.len() as u64;
                return true;
            }
            if self.pos + data.len() <= self.buf.len() {
                self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
                self.pos += data.len();
                self.total_pos += data.len() as u64;
                return true;
            }
        }
        false
    }

    #[inline(never)]
    pub(crate) fn put_uncompressed(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.direct {
            let needed = self.pos.saturating_add(data.len());
            if self.pos == self.buf.len() {
                self.reserve_direct_cap(needed);
                self.buf.extend_from_slice(data);
            } else {
                if needed > self.buf.len() {
                    self.ensure_chunk_cap(data.len());
                }
                self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
            }
            self.pos += data.len();
            self.total_pos += data.len() as u64;
            return;
        }
        let cap = self.capacity;
        if self.is_slide() {
            let new_total = self.total_pos + data.len() as u64;
            if data.len() >= cap {
                let tail = &data[data.len() - cap..];
                let pad = (new_total as usize).wrapping_sub(cap) & 15;
                let end = cap + pad;
                self.dirty_end = self.dirty_end.max(self.pos).max(end);
                if self.buf.len() < end {
                    self.buf.resize(end, 0);
                } else {
                    self.buf.truncate(end);
                }
                if pad > 0 {
                    self.buf[..pad].fill(0);
                }
                self.buf[pad..end].copy_from_slice(tail);
                self.pos = end;
                self.total_pos = new_total;
                return;
            }
            self.ensure_slide_headroom(data.len() + 1);
            if self.pos == self.buf.len() {
                self.buf.extend_from_slice(data);
            } else {
                if self.pos + data.len() > self.buf.len() {
                    self.buf.resize(self.pos + data.len(), 0);
                }
                self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
            }
            self.pos += data.len();
            self.total_pos = new_total;
            return;
        }
        if data.len() >= cap {
            if self.buf.len() < cap {
                self.buf.resize(cap, 0);
            }
            let new_pos = (self.pos + data.len()) % cap;
            let tail = &data[data.len() - cap..];
            let first = cap - new_pos;
            self.buf[new_pos..cap].copy_from_slice(&tail[..first]);
            self.buf[..new_pos].copy_from_slice(&tail[first..]);
            self.pos = new_pos;
            self.full = true;
            self.total_pos += data.len() as u64;
            return;
        }
        let rem_cap = cap - self.pos;
        if !self.full && self.pos == self.buf.len() && data.len() < rem_cap {
            self.buf.extend_from_slice(data);
            self.pos += data.len();
            self.total_pos += data.len() as u64;
            return;
        }
        if !self.full && self.pos + data.len() > self.buf.len() {
            self.ensure_chunk_cap(data.len());
        }
        if data.len() < rem_cap {
            self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
            self.pos += data.len();
        } else {
            self.buf[self.pos..cap].copy_from_slice(&data[..rem_cap]);
            let rem = data.len() - rem_cap;
            self.buf[..rem].copy_from_slice(&data[rem_cap..]);
            self.pos = rem;
            self.full = true;
        }
        self.total_pos += data.len() as u64;
    }

    #[inline]
    pub(crate) fn emit_pending(&mut self, out: &mut [u8]) -> usize {
        if self.pending_emit == 0 || out.is_empty() {
            return 0;
        }
        let to_copy = self.pending_emit.min(out.len());
        if self.pos >= self.pending_emit {
            let start = self.pos - self.pending_emit;
            out[..to_copy].copy_from_slice(&self.buf[start..start + to_copy]);
        } else {
            let start = self.capacity + self.pos - self.pending_emit;
            let first = to_copy.min(self.capacity - start);
            out[..first].copy_from_slice(&self.buf[start..start + first]);
            if first < to_copy {
                let rem = to_copy - first;
                out[first..to_copy].copy_from_slice(&self.buf[..rem]);
            }
        }
        self.pending_emit -= to_copy;
        to_copy
    }
}

/// Core LZMA1 decoder state shared across LZMA2 compressed chunks.
#[derive(Debug, Clone)]
pub(crate) struct Lzma1DecoderCore {
    pub(crate) dict: Dict,
    pub(crate) rc: RangeDecoder,
    probs: LzmaDecProbs,
    props: LzmaProperties,
    state: usize,
    rep: [u32; 4],
}

impl Lzma1DecoderCore {
    pub(crate) fn new(dict_size: u32) -> Self {
        let props = LzmaProperties::default();
        Self {
            dict: Dict::new(dict_size),
            rc: RangeDecoder::new(),
            probs: LzmaDecProbs::new_uninit(),
            props,
            state: 0,
            rep: [0; 4],
        }
    }

    pub(crate) fn with_direct_dict(
        dict_size: u32,
        initial_cap: usize,
        max_direct_cap: usize,
        prezero: bool,
    ) -> Self {
        Self {
            props: LzmaProperties::default(),
            probs: LzmaDecProbs::new_uninit(),
            rc: RangeDecoder::new(),
            dict: Dict::new_direct(dict_size, initial_cap, max_direct_cap, prezero),
            state: 0,
            rep: [0; 4],
        }
    }

    pub(crate) fn reconfigure_direct(
        &mut self,
        dict_size: u32,
        initial_cap: usize,
        max_direct_cap: usize,
        prezero: bool,
    ) {
        self.props = LzmaProperties::default();
        self.rc = RangeDecoder::new();
        self.dict = Dict::new_direct(dict_size, initial_cap, max_direct_cap, prezero);
        self.state = 0;
        self.rep = [0; 4];
    }

    #[inline]
    pub(crate) fn is_default_props(&self) -> bool {
        self.props.lc == 3
            && self.props.lp == 0
            && self.props.pb == 2
            && self.probs.lit_extra.is_empty()
    }

    pub(crate) fn reset_dict(&mut self) {
        self.dict.reset();
    }

    pub(crate) fn reset_state(&mut self, new_props: Option<LzmaProperties>) {
        if let Some(p) = new_props {
            self.props = p;
        }
        self.probs.reset(self.props);
        self.state = 0;
        self.rep = [0; 4];
    }

    pub(crate) fn decode_symbol(
        &mut self,
        src: &[u8],
        pos: &mut usize,
        chunk_uncomp_rem: usize,
    ) -> Result<usize> {
        Self::decode_symbol_inner(
            &mut self.dict,
            &mut self.rc,
            &mut self.probs,
            self.props,
            &mut self.state,
            &mut self.rep,
            src,
            pos,
            chunk_uncomp_rem,
        )
    }

    pub(crate) fn decode_symbol_linear(
        &mut self,
        out: &mut [u8],
        cur_pos: usize,
        src: &[u8],
        pos: &mut usize,
        chunk_uncomp_rem: usize,
    ) -> Result<usize> {
        let mut hist = LinearHistory {
            buf: out,
            pos: cur_pos,
            capacity: self.dict.capacity,
            total_pos: self.dict.total_pos,
        };
        let res = Self::decode_symbol_inner(
            &mut hist,
            &mut self.rc,
            &mut self.probs,
            self.props,
            &mut self.state,
            &mut self.rep,
            src,
            pos,
            chunk_uncomp_rem,
        );
        self.dict.total_pos = hist.total_pos;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_symbol_inner<H: LzmaHistory>(
        dict: &mut H,
        rc: &mut RangeDecoder,
        probs: &mut LzmaDecProbs,
        props: LzmaProperties,
        state: &mut usize,
        rep: &mut [u32; 4],
        src: &[u8],
        pos: &mut usize,
        chunk_uncomp_rem: usize,
    ) -> Result<usize> {
        let total_pos = dict.total_pos() as usize;
        let pb_mask = (1usize << props.pb) - 1;
        let pos_state = total_pos & pb_mask;
        let state_idx = (*state << 4) + pos_state;

        let core = probs
            .core
            .get_or_insert_with(|| Box::new(LzmaDecCoreProbs::new()));
        let lit_extra = &mut probs.lit_extra;
        let is_match = rc
            .decode_bit(&mut core.is_match[state_idx], src, pos)
            .map_err(|_| LzmaError::CorruptData("truncated LZMA is_match"))?;

        if is_match == 0 {
            let prev_byte = if dict.valid_history() > 0 {
                dict.get_byte(0)
            } else {
                0
            };
            let lp_mask = (1usize << props.lp) - 1;
            let lit_ctx =
                ((total_pos & lp_mask) << props.lc) + (usize::from(prev_byte) >> (8 - props.lc));
            let lit_base = lit_ctx * 0x300;
            let lit_sub =
                &mut LzmaDecProbs::lit_slice_mut_parts(core, lit_extra)[lit_base..lit_base + 0x300];

            let mut symbol = 1usize;
            if *state < 7 {
                for _ in 0..8 {
                    let bit = rc
                        .decode_bit(&mut lit_sub[symbol], src, pos)
                        .map_err(|_| LzmaError::CorruptData("truncated LZMA literal"))?;
                    symbol = (symbol << 1) | (bit as usize);
                }
            } else {
                let mut match_byte = dict.get_byte(rep[0] as usize);
                let mut matched = true;
                for _ in 0..8 {
                    let match_bit = usize::from((match_byte >> 7) & 1);
                    match_byte <<= 1;
                    let idx = if matched {
                        ((1 + match_bit) << 8) + symbol
                    } else {
                        symbol
                    };
                    let bit = rc
                        .decode_bit(&mut lit_sub[idx], src, pos)
                        .map_err(|_| LzmaError::CorruptData("truncated LZMA matched literal"))?;
                    let b_usize = bit as usize;
                    if matched && b_usize != match_bit {
                        matched = false;
                    }
                    symbol = (symbol << 1) | b_usize;
                }
            }

            dict.put_byte((symbol & 0xFF) as u8);
            *state = LITERAL_NEXT_STATE[*state];
            return Ok(1);
        }

        let is_rep = rc
            .decode_bit(&mut core.is_rep[*state], src, pos)
            .map_err(|_| LzmaError::CorruptData("truncated LZMA is_rep"))?;

        let len: usize;
        if is_rep == 1 {
            if dict.valid_history() == 0 {
                return Err(LzmaError::CorruptData("LZMA rep match on empty dictionary"));
            }
            let is_rep_g0 = rc
                .decode_bit(&mut core.is_rep_g0[*state], src, pos)
                .map_err(|_| LzmaError::CorruptData("truncated LZMA rep_g0"))?;
            if is_rep_g0 == 0 {
                let is_long = rc
                    .decode_bit(&mut core.is_rep0_long[state_idx], src, pos)
                    .map_err(|_| LzmaError::CorruptData("truncated LZMA rep0_long"))?;
                if is_long == 0 {
                    *state = if *state < 7 { 9 } else { 11 };
                    dict.copy_match(rep[0] as usize, 1);
                    return Ok(1);
                }
            } else {
                let is_rep_g1 = rc
                    .decode_bit(&mut core.is_rep_g1[*state], src, pos)
                    .map_err(|_| LzmaError::CorruptData("truncated LZMA rep_g1"))?;
                let dist = if is_rep_g1 == 0 {
                    rep[1]
                } else {
                    let is_rep_g2 = rc
                        .decode_bit(&mut core.is_rep_g2[*state], src, pos)
                        .map_err(|_| LzmaError::CorruptData("truncated LZMA rep_g2"))?;
                    if is_rep_g2 == 0 {
                        let d = rep[2];
                        rep[2] = rep[1];
                        d
                    } else {
                        let d = rep[3];
                        rep[3] = rep[2];
                        rep[2] = rep[1];
                        d
                    }
                };
                rep[1] = rep[0];
                rep[0] = dist;
            }
            len = core.rep_len.decode(rc, pos_state, src, pos)?;
            *state = if *state < 7 { 8 } else { 11 };
        } else {
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            len = core.match_len.decode(rc, pos_state, src, pos)?;
            *state = if *state < 7 { 7 } else { 10 };

            let len_state = (len - K_MATCH_MIN_LEN).min(K_NUM_LEN_TO_POS_STATES - 1);
            let pos_slot = rc
                .decode_bit_tree(&mut core.pos_slot[len_state], 6, src, pos)
                .map_err(|_| LzmaError::CorruptData("truncated LZMA pos_slot"))?;

            let dist64 = if pos_slot < K_START_POS_MODEL_INDEX {
                u64::from(pos_slot)
            } else {
                let num_direct_bits = (pos_slot >> 1) - 1;
                let mut d = u64::from(2 | (pos_slot & 1)) << num_direct_bits;
                if pos_slot < K_END_POS_MODEL_INDEX {
                    let base = (d as usize) - (pos_slot as usize);
                    let mut m = 1usize;
                    let mut sym = 0u64;
                    for bit_idx in 0..num_direct_bits {
                        let bit = rc
                            .decode_bit(&mut core.pos_decoders[base + m - 1], src, pos)
                            .map_err(|_| LzmaError::CorruptData("truncated LZMA pos_decoders"))?;
                        m = (m << 1) | (bit as usize);
                        sym |= u64::from(bit) << bit_idx;
                    }
                    d += sym;
                } else {
                    let direct = rc
                        .decode_direct_bits(num_direct_bits - K_NUM_ALIGN_BITS, src, pos)
                        .map_err(|_| LzmaError::CorruptData("truncated LZMA direct_bits"))?;
                    let align = rc
                        .decode_bit_tree_reverse(&mut core.pos_align, K_NUM_ALIGN_BITS, src, pos)
                        .map_err(|_| LzmaError::CorruptData("truncated LZMA pos_align"))?;
                    d += (u64::from(direct) << K_NUM_ALIGN_BITS) + u64::from(align);
                }
                d
            };

            if dist64 >= dict.valid_history() as u64 {
                return Err(LzmaError::CorruptData(
                    "LZMA match distance exceeds available history",
                ));
            }
            rep[0] = dist64 as u32;
        }

        if len > chunk_uncomp_rem {
            return Err(LzmaError::CorruptData(
                "LZMA2 match length exceeds chunk uncompressed size",
            ));
        }
        dict.copy_match(rep[0] as usize, len);
        Ok(len)
    }

    /// High-throughput inner loop active while enough contiguous compressed input and
    /// dictionary space remain, keeping range/code/cursor state in locals with zero per-bit Result checks.
    pub(crate) fn decode_fast(
        &mut self,
        src: &[u8],
        chunk_uncomp_rem: usize,
        max_out: usize,
    ) -> Result<(usize, usize)> {
        const FAST_IN_MARGIN: usize = 49;
        let dict_cap = self.dict.capacity;
        let slide = self.dict.is_slide();
        let limit_cap = self.dict.ring_buf_limit();
        let dict_full = self.dict.full;
        let start_dict_pos = self.dict.pos;
        let avail_buf = self.dict.buf.len();
        let max_produce = chunk_uncomp_rem.min(max_out);
        if src.len() < FAST_IN_MARGIN
            || self.dict.total_pos == 0
            || start_dict_pos == 0
            || avail_buf <= start_dict_pos + K_MATCH_MAX_LEN
            || (dict_full && avail_buf < dict_cap)
            || max_produce <= K_MATCH_MAX_LEN
            || (!self.dict.direct && start_dict_pos + K_MATCH_MAX_LEN >= limit_cap)
        {
            return Ok((0, 0));
        }
        let no_wrap = !dict_full
            && self.dict.hist_start == 0
            && (self.dict.direct
                || (slide && (self.dict.total_pos as usize & 15) == (start_dict_pos & 15))
                || self.dict.total_pos == start_dict_pos as u64);
        let def_props = self.props.lc == 3
            && self.props.lp == 0
            && self.props.pb == 2
            && self.probs.lit_extra.is_empty();
        if def_props && no_wrap {
            self.decode_fast_default_nowrap(src, max_produce)
        } else if def_props && dict_full && !self.dict.direct && self.dict.hist_start == 0 {
            self.decode_fast_default_wrap(src, max_produce)
        } else {
            self.decode_fast_fallback(src, max_produce, def_props, no_wrap)
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_len_high_fast<const W: usize>(
        high: &mut [u16; 256],
        mut range: u32,
        mut code: u32,
        win: &[u8; W],
        mut wi: usize,
    ) -> (usize, u32, u32, usize) {
        const BIAS_0: u32 = K_BIT_MODEL_TOTAL - (1 << K_NUM_MOVE_BITS) + 1;
        let mut m = 1usize;
        while m < 0x100 {
            let slot = &mut high[m & 0xFF];
            let p = u32::from(*slot);
            let bound = (range >> 11) * p;
            let r1 = range - bound;
            let p_zero = p.wrapping_sub(BIAS_0);
            let (c1, uf) = code.overflowing_sub(bound);
            let is_one = !uf;
            range = core::hint::select_unpredictable(is_one, r1, bound);
            code = core::hint::select_unpredictable(is_one, c1, code);
            let upd = core::hint::select_unpredictable(is_one, p, p_zero);
            *slot = p.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
            if range < K_TOP_VALUE {
                range <<= 8;
                code = (code << 8) | u32::from(win[wi & (W - 1)]);
                wi += 1;
            }
            m = (m << 1) | usize::from(is_one);
        }
        (K_MATCH_MIN_LEN + 16 + (m - 256), range, code, wi)
    }

    #[inline(never)]
    fn decode_dist_far_fast<const W: usize>(
        pos_align: &mut [u16; 16],
        nb: u32,
        d_base: u64,
        mut range: u32,
        mut code: u32,
        win: &[u8; W],
        mut wi: usize,
    ) -> (u64, u32, u32, usize) {
        const BIAS_0: u32 = K_BIT_MODEL_TOTAL - (1 << K_NUM_MOVE_BITS) + 1;
        const REV4: [u64; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        let mut direct = 0u32;
        for _ in 0..(nb - K_NUM_ALIGN_BITS) {
            range >>= 1;
            let dd = code.wrapping_sub(range);
            let mask = ((dd as i32) >> 31) as u32;
            code = dd.wrapping_add(range & mask);
            direct = ((direct << 1) + 1).wrapping_add(mask);
            if range < K_TOP_VALUE {
                range <<= 8;
                code = (code << 8) | u32::from(win[wi & (W - 1)]);
                wi += 1;
            }
        }
        let mut s = 1usize;
        for _ in 0..K_NUM_ALIGN_BITS {
            let slot = &mut pos_align[s & 0x0F];
            let p = u32::from(*slot);
            let bound = (range >> 11) * p;
            let r1 = range - bound;
            let p_zero = p.wrapping_sub(BIAS_0);
            let (c1, uf) = code.overflowing_sub(bound);
            let is_one = !uf;
            range = core::hint::select_unpredictable(is_one, r1, bound);
            code = core::hint::select_unpredictable(is_one, c1, code);
            let upd = core::hint::select_unpredictable(is_one, p, p_zero);
            *slot = p.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
            s = (s << 1) | usize::from(is_one);
            if range < K_TOP_VALUE {
                range <<= 8;
                code = (code << 8) | u32::from(win[wi & (W - 1)]);
                wi += 1;
            }
        }
        (
            d_base + u64::from(direct << K_NUM_ALIGN_BITS) + REV4[s & 0x0F],
            range,
            code,
            wi,
        )
    }

    #[cold]
    #[inline(never)]
    fn copy_wrap_match(
        dict_buf: &mut [u8],
        dict_pos: usize,
        dict_cap: usize,
        dist: usize,
        len: usize,
    ) {
        let wrap_start = dict_cap + dict_pos - 1 - dist;
        let tail = dict_cap - wrap_start;
        if wrap_start >= dict_pos + len
            && dict_cap <= dict_buf.len()
            && (len <= tail || len - tail <= dict_pos)
        {
            if len <= tail {
                dict_buf.copy_within(wrap_start..wrap_start + len, dict_pos);
            } else {
                let rem = len - tail;
                dict_buf.copy_within(wrap_start..wrap_start + tail, dict_pos);
                dict_buf.copy_within(0..rem, dict_pos + tail);
            }
        } else {
            let mut si = wrap_start.min(dict_buf.len() - 1);
            for i in 0..len {
                dict_buf[dict_pos + i] = dict_buf[si];
                si += 1;
                if si >= dict_cap {
                    si = 0;
                }
            }
        }
    }

    #[inline(never)]
    fn copy_circular_slow(
        dict_buf: &mut [u8],
        dcap: usize,
        dict_pos: usize,
        back: usize,
        len: usize,
    ) {
        let mut si = (dcap + dict_pos).saturating_sub(back);
        for i in 0..len {
            if let Some(&b) = dict_buf.get(si)
                && let Some(dst) = dict_buf.get_mut(dict_pos + i)
            {
                *dst = b;
            }
            si += 1;
            if si >= dcap {
                si = 0;
            }
        }
    }

    #[inline(never)]
    fn dec_high_only_sbb(
        lp: &mut LenDecProbs,
        win: &[u8; 4096],
        mut wi: usize,
        mut range: u32,
        mut code: u32,
    ) -> (u64, u64) {
        let t = &mut lp.high;
        let mut s = 1u32;
        let mut p0 = u32::from(t[1]);
        let mut p1 = u32::from(t[2]);
        pps_step_win!(t, s, p0, p1, 0x02, 0x06, win, wi, range, code);
        pps_step_win!(t, s, p1, p0, 0x06, 0x0E, win, wi, range, code);
        pps_step_win!(t, s, p0, p1, 0x0E, 0x1E, win, wi, range, code);
        pps_step_win!(t, s, p1, p0, 0x1E, 0x3E, win, wi, range, code);
        pps_step_win!(t, s, p0, p1, 0x3E, 0x7E, win, wi, range, code);
        pps_step_win!(t, s, p1, p0, 0x7E, 0xFE, win, wi, range, code);
        pps_penult_win!(t, s, p0, p1, 0xFE, win, wi, range, code);
        pps_last_win!(t, s, p1, 0xFF, win, wi, range, code);
        let len = K_MATCH_MIN_LEN + 16 + ((s as usize) & 0xFF);
        (
            ((len as u64) << 32) | ((wi as u64) & 0xFFFF_FFFF),
            ((u64::from(range)) << 32) | u64::from(code),
        )
    }

    #[inline(never)]
    fn dec_pos_dec_mid(
        core: &mut LzmaDecCoreProbs,
        pos_slot: u32,
        win: &[u8; 4096],
        mut wi: usize,
        mut range: u32,
        mut code: u32,
    ) -> (u64, u64) {
        let nb = (pos_slot >> 1) - 1;
        let mut d = (2 | (pos_slot & 1)) << nb;
        let base = (d - pos_slot) as usize;
        let pd = &mut core.pos_decoders;
        macro_rules! mid_step {
            (@body $pm:ident, $cur_idx:ident, $p_cur:ident, $w:expr, $set_pm:tt) => {{
                rc_norm_win!(win, wi, range, code);
                let pm0 = $pm << 1;
                let idx0 = (base + pm0 - 1) & 127;
                let idx1 = (base + pm0) & 127;
                let p0 = u32::from(pd[idx0]);
                let p1 = u32::from(pd[idx1]);
                let bound = (range >> 11) * $p_cur;
                let r1 = range - bound;
                let p_zero = $p_cur.wrapping_sub(FAST_BIAS_0);
                let (c1, lt) = code.overflowing_sub(bound);
                range = fast_sel_u32(lt, bound, r1);
                code = fast_sel_u32(lt, code, c1);
                let upd = fast_sel_u32(lt, p_zero, $p_cur);
                pd[$cur_idx] =
                    $p_cur.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
                mid_step!(@upd_pm $pm, lt, pm0, $set_pm);
                $cur_idx = fast_sel_usize(lt, idx0, idx1);
                $p_cur = fast_sel_u32(lt, p0, p1);
                d = fast_sel_u32(lt, d, d + $w);
            }};
            (@upd_pm $pm:ident, $lt:ident, $pm0:ident, true) => {
                $pm = fast_sel_usize($lt, $pm0, $pm0 + 1);
            };
            (@upd_pm $pm:ident, $lt:ident, $pm0:ident, false) => {};
            ($pm:ident, $cur_idx:ident, $p_cur:ident, $w:expr, $set_pm:tt) => {
                mid_step!(@body $pm, $cur_idx, $p_cur, $w, $set_pm)
            };
        }
        macro_rules! mid_last {
            ($cur_idx:ident, $p_cur:ident, $w:expr) => {{
                rc_norm_win!(win, wi, range, code);
                let bound = (range >> 11) * $p_cur;
                let r1 = range - bound;
                let p_zero = $p_cur.wrapping_sub(FAST_BIAS_0);
                let (c1, lt) = code.overflowing_sub(bound);
                range = fast_sel_u32(lt, bound, r1);
                code = fast_sel_u32(lt, code, c1);
                let upd = fast_sel_u32(lt, p_zero, $p_cur);
                pd[$cur_idx] = $p_cur.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
                d = fast_sel_u32(lt, d, d + $w);
            }};
        }
        let mut pm = 1usize;
        let mut cur_idx = base & 127;
        let mut p_cur = u32::from(pd[cur_idx]);
        match nb {
            1 => {
                mid_last!(cur_idx, p_cur, 1);
            }
            2 => {
                mid_step!(pm, cur_idx, p_cur, 1, false);
                mid_last!(cur_idx, p_cur, 2);
            }
            3 => {
                mid_step!(pm, cur_idx, p_cur, 1, true);
                mid_step!(pm, cur_idx, p_cur, 2, false);
                mid_last!(cur_idx, p_cur, 4);
            }
            4 => {
                mid_step!(pm, cur_idx, p_cur, 1, true);
                mid_step!(pm, cur_idx, p_cur, 2, true);
                mid_step!(pm, cur_idx, p_cur, 4, false);
                mid_last!(cur_idx, p_cur, 8);
            }
            _ => {
                mid_step!(pm, cur_idx, p_cur, 1, true);
                mid_step!(pm, cur_idx, p_cur, 2, true);
                mid_step!(pm, cur_idx, p_cur, 4, true);
                if nb == 5 {
                    mid_step!(pm, cur_idx, p_cur, 8, false);
                    mid_last!(cur_idx, p_cur, 16);
                } else {
                    mid_step!(pm, cur_idx, p_cur, 8, true);
                    mid_step!(pm, cur_idx, p_cur, 16, true);
                    let mut weight = 32u32;
                    let limit = 1usize << nb;
                    while (pm << 1) < limit {
                        mid_step!(pm, cur_idx, p_cur, weight, true);
                        weight <<= 1;
                    }
                    mid_last!(cur_idx, p_cur, weight);
                }
            }
        }
        (
            (u64::from(d) << 32) | ((wi as u64) & 0xFFFF_FFFF),
            (u64::from(range) << 32) | u64::from(code),
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn dec_new_dist_sbb_sf(
        core: &mut LzmaDecCoreProbs,
        len: usize,
        win: &[u8; 4096],
        mut win_pos: usize,
        mut rng: u32,
        mut cod: u32,
    ) -> (u64, u64) {
        const REV4_PACKED: u64 = 0xF7B3_D591_E6A2_C480;
        let ls = (len - K_MATCH_MIN_LEN).min(K_NUM_LEN_TO_POS_STATES - 1);
        let slot_tbl = &mut core.pos_slot[ls & 3];
        let mut s = 1u32;
        let mut p0 = u32::from(slot_tbl[1]);
        let mut p1 = u32::from(slot_tbl[2]);
        pps_step_win!(slot_tbl, s, p0, p1, 0x02, 0x06, win, win_pos, rng, cod);
        pps_step_win!(slot_tbl, s, p1, p0, 0x06, 0x0E, win, win_pos, rng, cod);
        pps_step_win!(slot_tbl, s, p0, p1, 0x0E, 0x1E, win, win_pos, rng, cod);
        pps_step_win!(slot_tbl, s, p1, p0, 0x1E, 0x3E, win, win_pos, rng, cod);
        pps_penult_win!(slot_tbl, s, p0, p1, 0x3E, win, win_pos, rng, cod);
        pps_last_win!(slot_tbl, s, p1, 0x3F, win, win_pos, rng, cod);
        let pos_slot = (s - 64) & 0x3F;
        if pos_slot < K_END_POS_MODEL_INDEX {
            if pos_slot < K_START_POS_MODEL_INDEX {
                return (
                    (u64::from(pos_slot) << 32) | ((win_pos as u64) & 0xFFFF_FFFF),
                    (u64::from(rng) << 32) | u64::from(cod),
                );
            }
            return Self::dec_pos_dec_mid(core, pos_slot, win, win_pos, rng, cod);
        }
        let nb = (pos_slot >> 1) - 1;
        let mut direct = 2 | (pos_slot & 1);
        let mut rem_bits = nb.wrapping_sub(K_NUM_ALIGN_BITS);
        loop {
            rc_norm_win!(win, win_pos, rng, cod);
            rng >>= 1;
            let (d2, lt) = cod.overflowing_sub(rng);
            cod = fast_sel_u32(lt, cod, d2);
            direct = (direct << 1) + u32::from(!lt);
            rem_bits -= 1;
            if rem_bits == 0 {
                break;
            }
        }
        let align_tbl = &mut core.pos_align;
        let mut sym = 1u32;
        let mut p0 = u32::from(align_tbl[1]);
        let mut p1 = u32::from(align_tbl[2]);
        pps_step_win!(align_tbl, sym, p0, p1, 0x02, 0x06, win, win_pos, rng, cod);
        pps_step_win!(align_tbl, sym, p1, p0, 0x06, 0x0E, win, win_pos, rng, cod);
        pps_penult_win!(align_tbl, sym, p0, p1, 0x0E, win, win_pos, rng, cod);
        pps_last_win!(align_tbl, sym, p1, 0x0F, win, win_pos, rng, cod);
        let dist = (direct << K_NUM_ALIGN_BITS)
            .wrapping_add(((REV4_PACKED >> (((sym as usize) & 15) * 4)) as u32) & 15);
        (
            (u64::from(dist) << 32) | ((win_pos as u64) & 0xFFFF_FFFF),
            (u64::from(rng) << 32) | u64::from(cod),
        )
    }

    #[cold]
    #[inline(never)]
    fn copy_match_tail_lim(hist: &[u8], dst: &mut [u8], src_pos: usize, back: usize, len: usize) {
        if back == 1 {
            if let Some(&b) = hist.get(src_pos)
                && let Some(d) = dst.get_mut(..len)
            {
                d.fill(b);
            }
            return;
        }
        if back >= len && len >= 32 {
            if let (Some(s), Some(d)) = (hist.get(src_pos..src_pos + len), dst.get_mut(..len)) {
                let mut off = 0usize;
                while off + 32 <= len {
                    d[off..off + 32].copy_from_slice(&s[off..off + 32]);
                    off += 32;
                }
                if off < len {
                    d[len - 32..].copy_from_slice(&s[len - 32..]);
                }
            }
            return;
        }
        if back >= len {
            if let (Some(s), Some(d)) = (hist.get(src_pos..src_pos + len), dst.get_mut(..len)) {
                d.copy_from_slice(s);
            }
            return;
        }
        if let (Some(s), Some(d)) = (hist.get(src_pos..src_pos + back), dst.get_mut(..len)) {
            d[..back].copy_from_slice(s);
            if len <= 16 {
                for i in back..len {
                    d[i] = d[i - back];
                }
            } else {
                let mut copied = back;
                while copied < len {
                    let step = copied.min(len - copied);
                    let (done, todo) = d.split_at_mut(copied);
                    todo[..step].copy_from_slice(&done[..step]);
                    copied += step;
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match_lim(work: &mut [u8], dict_pos: usize, back: usize, len: usize) {
        if let Some(src_pos) = dict_pos.checked_sub(back)
            && let Some((hist, dst)) = work.split_at_mut_checked(dict_pos)
        {
            if back >= 8 && len <= 8 {
                if let (Some(s), Some(d)) = (
                    hist.get(src_pos..src_pos + 8)
                        .and_then(|x| x.first_chunk::<8>()),
                    dst.first_chunk_mut::<8>(),
                ) {
                    *d = *s;
                    return;
                }
            } else if back >= 16 && len <= 16 {
                if let (Some(s), Some(d)) = (
                    hist.get(src_pos..src_pos + 16)
                        .and_then(|x| x.first_chunk::<16>()),
                    dst.first_chunk_mut::<16>(),
                ) {
                    *d = *s;
                    return;
                }
            } else if back >= 32
                && len <= 32
                && let (Some(s), Some(d)) = (
                    hist.get(src_pos..src_pos + 32)
                        .and_then(|x| x.first_chunk::<32>()),
                    dst.first_chunk_mut::<32>(),
                )
            {
                *d = *s;
                return;
            } else if back == 1
                && len <= 16
                && let (Some(&b), Some(d)) = (hist.get(src_pos), dst.first_chunk_mut::<16>())
            {
                *d = [b; 16];
                return;
            }
            Self::copy_match_tail_lim(hist, dst, src_pos, back, len);
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match_exact(work: &mut [u8], dict_pos: usize, back: usize, len: usize) {
        if let Some(src_pos) = dict_pos.checked_sub(back)
            && let Some((hist, dst)) = work.split_at_mut_checked(dict_pos)
        {
            if back == 1
                && len <= 16
                && let (Some(&b), Some(d)) = (hist.get(src_pos), dst.get_mut(..len))
            {
                if len >= 8 {
                    d[..8].copy_from_slice(&[b; 8]);
                    d[len - 8..].copy_from_slice(&[b; 8]);
                } else if len >= 4 {
                    d[..4].copy_from_slice(&[b; 4]);
                    d[len - 4..].copy_from_slice(&[b; 4]);
                } else if len >= 2 {
                    d[..2].copy_from_slice(&[b; 2]);
                    d[len - 2..].copy_from_slice(&[b; 2]);
                } else if !d.is_empty() {
                    d[0] = b;
                }
                return;
            }
            if back >= len
                && len <= 32
                && let (Some(h), Some(d)) = (hist.get(src_pos..src_pos + len), dst.get_mut(..len))
            {
                if len >= 16 {
                    d[..16].copy_from_slice(&h[..16]);
                    d[len - 16..].copy_from_slice(&h[len - 16..]);
                } else if len >= 8 {
                    d[..8].copy_from_slice(&h[..8]);
                    d[len - 8..].copy_from_slice(&h[len - 8..]);
                } else if len >= 4 {
                    d[..4].copy_from_slice(&h[..4]);
                    d[len - 4..].copy_from_slice(&h[len - 4..]);
                } else if len >= 2 {
                    d[..2].copy_from_slice(&h[..2]);
                    d[len - 2..].copy_from_slice(&h[len - 2..]);
                } else if !d.is_empty() {
                    d[0] = h[0];
                }
                return;
            }
            Self::copy_match_tail_lim(hist, dst, src_pos, back, len);
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_fast_win_err(
        core: &mut LzmaDecCoreProbs,
        st_val: usize,
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        core.state_fast = st_val;
        (usize::MAX, dict_pos, range, code)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_fast_win_impl<M: FastCircMode>(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        mut dict_pos: usize,
        mut range: u32,
        mut code: u32,
        mut wi: usize,
    ) -> (usize, usize, u32, u32) {
        macro_rules! rc_bit {
            ($prob:expr) => {{
                rc_norm_win!(win, wi, range, code);
                let slot = &mut $prob;
                let p = u32::from(*slot);
                let bound = (range >> 11) * p;
                if code < bound {
                    range = bound;
                    *slot = (p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS)) as u16;
                    0usize
                } else {
                    range -= bound;
                    code -= bound;
                    *slot = (p - (p >> K_NUM_MOVE_BITS)) as u16;
                    1usize
                }
            }};
        }
        macro_rules! pps_len3 {
            ($t:expr) => {{
                let t = $t;
                let mut s = 1u32;
                let mut p0 = u32::from(t[1]);
                let mut p1 = u32::from(t[2]);
                pps_step_win!(t, s, p0, p1, 0x02, 0x06, win, wi, range, code);
                pps_penult_win!(t, s, p1, p0, 0x06, win, wi, range, code);
                pps_last_win!(t, s, p0, 0x07, win, wi, range, code);
                ((s as usize) - 8) & 7
            }};
        }
        macro_rules! dec_len {
            ($lp:expr, $ps:expr) => {{
                let lp = $lp;
                let ps_idx = $ps & 3;
                'dec_l: {
                    let (tbl, base) = if rc_bit!(lp.choice) == 0 {
                        (&mut lp.low[ps_idx], K_MATCH_MIN_LEN)
                    } else if rc_bit!(lp.choice2) == 0 {
                        (&mut lp.mid[ps_idx], K_MATCH_MIN_LEN + 8)
                    } else {
                        let (bw, rc) = Self::dec_high_only_sbb(lp, win, wi, range, code);
                        wi = (bw as u32) as usize;
                        range = (rc >> 32) as u32;
                        code = rc as u32;
                        break 'dec_l ((bw >> 32) as usize).min(K_MATCH_MAX_LEN);
                    };
                    base + pps_len3!(tbl)
                }
            }};
        }
        let raw_lim = core
            .pos_limit_fast
            .min(dict_buf.len().saturating_sub(K_MATCH_MAX_LEN + 17));
        let lim_in = raw_lim.min(1usize << 39);
        if dict_pos == 0 || dict_pos >= lim_in || wi >= 4047 {
            return (wi, dict_pos, range, code);
        }
        let Some(work) = M::win_work_impl(dict_buf, raw_lim + K_MATCH_MAX_LEN + 17) else {
            return (wi, dict_pos, range, code);
        };
        let lim_in = lim_in.min(work.len().saturating_sub(K_MATCH_MAX_LEN + 17));
        if dict_pos >= lim_in {
            return (wi, dict_pos, range, code);
        }
        let mut st_val = core.state_fast & 15;
        macro_rules! cur_lim {
            () => {
                if M::IS_LINEAR {
                    work.len().saturating_sub(K_MATCH_MAX_LEN + 17)
                } else {
                    lim_in
                }
            };
        }

        while dict_pos < cur_lim!() && wi < 4047 {
            let mut ps = dict_pos & 3;
            let mut sidx = ((st_val & 15) << 4) | ps;
            if rc_bit!(core.is_match[sidx]) == 0 {
                let mut prev = work[dict_pos - 1];
                let mut enter_normal_run = true;
                if st_val >= 7 {
                    let back = (core.rep_fast[0] as usize) + 1;
                    let Some(mb_in) = M::read_hist_byte(work, core.dict_cap_fast, dict_pos, back)
                    else {
                        return Self::decode_fast_win_err(core, st_val, dict_pos, range, code);
                    };
                    st_val = if st_val < 10 { st_val - 3 } else { st_val - 6 };
                    let t = &mut core.lit_default[usize::from(prev) >> 5];
                    let mut mb = u32::from(mb_in) << 1;
                    let mut cur_idx = 0x101 + ((mb as usize) & 0x100);
                    let mut p_cur = u32::from(t[cur_idx]);
                    let lit_rounds = 7usize + usize::from(core.dict_cap_fast == 0);
                    for _ in 0..lit_rounds {
                        rc_norm_win!(win, wi, range, code);
                        mb <<= 1;
                        let np = 0x100usize + ((mb as usize) & 0x100);
                        let s0 = (cur_idx & 0x7F) << 1;
                        let idx0 = fast_sel_usize((cur_idx & 0x100) != 0, np + s0, s0);
                        let idx1 = fast_sel_usize((cur_idx & 0x200) != 0, np + s0 + 1, s0 + 1);
                        let p0 = u32::from(t[idx0]);
                        let p1 = u32::from(t[idx1]);
                        let bound = (range >> 11) * p_cur;
                        let r1 = range - bound;
                        let p_zero = p_cur.wrapping_sub(FAST_BIAS_0);
                        let (c1, lt) = code.overflowing_sub(bound);
                        range = fast_sel_u32(lt, bound, r1);
                        code = fast_sel_u32(lt, code, c1);
                        let upd = fast_sel_u32(lt, p_zero, p_cur);
                        t[cur_idx] =
                            p_cur.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
                        cur_idx = fast_sel_usize(lt, idx0, idx1);
                        p_cur = fast_sel_u32(lt, p0, p1);
                    }
                    rc_norm_win!(win, wi, range, code);
                    let s0 = (cur_idx & 0x7F) << 1;
                    let bound = (range >> 11) * p_cur;
                    let r1 = range - bound;
                    let p_zero = p_cur.wrapping_sub(FAST_BIAS_0);
                    let (c1, lt) = code.overflowing_sub(bound);
                    range = fast_sel_u32(lt, bound, r1);
                    code = fast_sel_u32(lt, code, c1);
                    let upd = fast_sel_u32(lt, p_zero, p_cur);
                    t[cur_idx] =
                        p_cur.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
                    let byte = (fast_sel_usize(lt, s0, s0 + 1)) as u8;
                    work[dict_pos] = byte;
                    prev = byte;
                    dict_pos += 1;
                    if dict_pos >= cur_lim!() || wi >= 4047 {
                        rc_norm_win!(win, wi, range, code);
                        core.state_fast = st_val;
                        return (wi, dict_pos, range, code);
                    }
                    ps = dict_pos & 3;
                    sidx = ((st_val & 15) << 4) | ps;
                    enter_normal_run = rc_bit!(core.is_match[sidx]) == 0;
                }
                if enter_normal_run {
                    loop {
                        let t = &mut core.lit_default[usize::from(prev) >> 5];
                        let mut s = 1u32;
                        let mut p0 = u32::from(t[1]);
                        let mut p1 = u32::from(t[2]);
                        pps_step_win!(t, s, p0, p1, 0x02, 0x06, win, wi, range, code);
                        pps_step_win!(t, s, p1, p0, 0x06, 0x0E, win, wi, range, code);
                        pps_step_win!(t, s, p0, p1, 0x0E, 0x1E, win, wi, range, code);
                        pps_step_win!(t, s, p1, p0, 0x1E, 0x3E, win, wi, range, code);
                        pps_step_win!(t, s, p0, p1, 0x3E, 0x7E, win, wi, range, code);
                        pps_step_win!(t, s, p1, p0, 0x7E, 0xFE, win, wi, range, code);
                        pps_penult_win!(t, s, p0, p1, 0xFE, win, wi, range, code);
                        pps_last_win!(t, s, p1, 0xFF, win, wi, range, code);
                        let byte = s as u8;
                        work[dict_pos] = byte;
                        prev = byte;
                        dict_pos += 1;
                        st_val = st_val.saturating_sub(3);
                        if dict_pos >= cur_lim!() || wi >= 4047 {
                            rc_norm_win!(win, wi, range, code);
                            core.state_fast = st_val;
                            return (wi, dict_pos, range, code);
                        }
                        ps = dict_pos & 3;
                        sidx = ((st_val & 15) << 4) | ps;
                        if rc_bit!(core.is_match[sidx]) != 0 {
                            break;
                        }
                    }
                }
            }

            let is_new_match;
            if rc_bit!(core.is_rep[st_val]) != 0 {
                if rc_bit!(core.is_rep_g0[st_val]) == 0 {
                    if rc_bit!(core.is_rep0_long[sidx]) == 0 {
                        let back = (core.rep_fast[0] as usize) + 1;
                        let Some(b) = M::read_hist_byte(work, core.dict_cap_fast, dict_pos, back)
                        else {
                            return Self::decode_fast_win_err(core, st_val, dict_pos, range, code);
                        };
                        st_val = if st_val < 7 { 9 } else { 11 };
                        work[dict_pos] = b;
                        dict_pos += 1;
                        continue;
                    }
                } else {
                    let d = if rc_bit!(core.is_rep_g1[st_val]) == 0 {
                        core.rep_fast[1]
                    } else {
                        let r2 = core.rep_fast[2];
                        let d = if rc_bit!(core.is_rep_g2[st_val]) == 0 {
                            r2
                        } else {
                            let d3 = core.rep_fast[3];
                            core.rep_fast[3] = r2;
                            d3
                        };
                        core.rep_fast[2] = core.rep_fast[1];
                        d
                    };
                    core.rep_fast[1] = core.rep_fast[0];
                    core.rep_fast[0] = d;
                }
                st_val = if st_val < 7 { 8 } else { 11 };
                is_new_match = false;
            } else {
                core.rep_fast[3] = core.rep_fast[2];
                core.rep_fast[2] = core.rep_fast[1];
                core.rep_fast[1] = core.rep_fast[0];
                st_val = if st_val < 7 { 7 } else { 10 };
                is_new_match = true;
            }
            let lp = if is_new_match {
                &mut core.match_len
            } else {
                &mut core.rep_len
            };
            let len = dec_len!(lp, ps);
            if is_new_match {
                let (dw, rc) = Self::dec_new_dist_sbb_sf(core, len, win, wi, range, code);
                wi = (dw as u32) as usize;
                range = (rc >> 32) as u32;
                code = rc as u32;
                let dist = (dw >> 32) as u32;
                let max_dist = M::max_new_dist(dict_pos, core.dict_cap_fast);
                if (dist as usize) >= max_dist {
                    return Self::decode_fast_win_err(core, st_val, dict_pos, range, code);
                }
                core.rep_fast[0] = dist;
            }

            let back = (core.rep_fast[0] as usize) + 1;
            debug_assert!(len <= K_MATCH_MAX_LEN);
            if !M::copy_match_win(work, core.dict_cap_fast, dict_pos, back, len) {
                return Self::decode_fast_win_err(core, st_val, dict_pos, range, code);
            }
            dict_pos += len;
        }
        core.state_fast = st_val;
        if wi < 4096 {
            rc_norm_win!(win, wi, range, code);
        }
        (wi, dict_pos, range, code)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn decode_fast_win_tail<M: FastCircMode>(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
        wi: usize,
    ) -> (usize, usize, u32, u32) {
        Self::decode_fast_win_impl::<M>(core, dict_buf, win, dict_pos, range, code, wi)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn decode_fast_tail<M: FastCircMode>(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        src: &[u8],
        mut in_idx: usize,
        mut dict_pos: usize,
        dict_limit: usize,
        mut range: u32,
        mut code: u32,
    ) -> (usize, usize, u32, u32) {
        let mut tail = [0u8; 4096];
        while dict_pos > 0 && dict_pos < dict_limit && src.len() - in_idx >= 49 {
            let rem = (src.len() - in_idx).min(4096);
            let wi_start = 4096 - rem;
            tail[wi_start..].copy_from_slice(&src[in_idx..in_idx + rem]);
            let (wi_end, dp, r, c) = Self::decode_fast_win_tail::<M>(
                core, dict_buf, &tail, dict_pos, range, code, wi_start,
            );
            dict_pos = dp;
            range = r;
            code = c;
            if wi_end == usize::MAX {
                core.dict_cap_fast = 0;
                break;
            }
            let consumed_tail = wi_end - wi_start;
            in_idx += consumed_tail;
            if consumed_tail == 0 {
                break;
            }
        }
        (in_idx, dict_pos, range, code)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn decode_fast_win_nowrap_with_level(
        level: tiff_simd::SimdLevel,
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        let _ = level;
        Self::decode_fast_win_tail::<FastLinear>(core, dict_buf, win, dict_pos, range, code, 0)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn decode_fast_win_wrap_with_level(
        level: tiff_simd::SimdLevel,
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        let _ = level;
        Self::decode_fast_win_tail::<FastCircular>(core, dict_buf, win, dict_pos, range, code, 0)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn decode_fast_inner_body<M: FastCircMode>(
        level: tiff_simd::SimdLevel,
        st: &mut FastState<'_>,
        src: &[u8],
        out: &mut [u8],
        end_pos: usize,
    ) -> usize {
        let end = end_pos.min(out.len());
        let core = &mut *st.probs;
        let dict_cap = st.dict_cap;
        core.dict_cap_fast = dict_cap;
        if !M::valid_entry(dict_cap, end, st.pos_bias) {
            return 0;
        }
        let dict_limit = end - (K_MATCH_MAX_LEN + 17);
        core.state_fast = st.state & 15;
        core.pos_limit_fast = dict_limit;
        core.rep_fast = st.rep;
        let Some(dict_buf) = M::win_work(out, end, dict_cap) else {
            return 0;
        };
        let mut dict_pos = st.dict_pos;
        if dict_pos == 0 || dict_pos >= dict_limit || dict_pos >= dict_buf.len() {
            return 0;
        }
        let mut range = st.range;
        let mut code = st.code;
        let mut in_idx = 0usize;

        while dict_pos > 0 && dict_pos < dict_limit {
            let Some(win) = src
                .get(in_idx..)
                .and_then(|s| s.get(..4096))
                .and_then(|s| <&[u8; 4096]>::try_from(s).ok())
            else {
                break;
            };
            let (wi, dp, r, c) = M::call_win(
                level,
                &mut *core,
                &mut *dict_buf,
                win,
                dict_pos,
                range,
                code,
            );
            dict_pos = dp;
            range = r;
            code = c;
            if wi == usize::MAX {
                core.dict_cap_fast = 0;
                break;
            }
            in_idx += wi;
        }
        if core.dict_cap_fast != 0
            && dict_pos > 0
            && dict_pos < dict_limit
            && src.len() - in_idx >= 49
        {
            let (ni, dp, r, c) = M::call_tail(
                core, dict_buf, src, in_idx, dict_pos, dict_limit, range, code,
            );
            in_idx = ni;
            dict_pos = dp;
            range = r;
            code = c;
        }

        st.dict_pos = dict_pos;
        st.range = range;
        st.code = code;
        st.state = core.state_fast & 15;
        st.rep = core.rep_fast;
        in_idx
    }

    #[cfg(test)]
    fn decode_fast_inner_nowrap_with_level(
        level: tiff_simd::SimdLevel,
        st: &mut FastState<'_>,
        src: &[u8],
        out: &mut [u8],
        end_pos: usize,
    ) -> usize {
        Self::decode_fast_inner_body::<FastLinear>(level, st, src, out, end_pos)
    }

    #[cfg(test)]
    fn decode_fast_inner_wrap_with_level(
        level: tiff_simd::SimdLevel,
        st: &mut FastState<'_>,
        src: &[u8],
        out: &mut [u8],
        end_pos: usize,
    ) -> usize {
        Self::decode_fast_inner_body::<FastCircular>(level, st, src, out, end_pos)
    }

    #[inline(never)]
    fn decode_fast_inner<M: FastCircMode>(
        st: &mut FastState<'_>,
        src: &[u8],
        out: &mut [u8],
        end_pos: usize,
    ) -> usize {
        Self::decode_fast_inner_body::<M>(tiff_simd::SimdLevel::Scalar, st, src, out, end_pos)
    }

    pub(crate) fn decode_fast_linear(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        start_pos: usize,
        chunk_uncomp_rem: usize,
    ) -> Result<(usize, usize)> {
        let dict_cap = self.dict.capacity;
        let avail_buf = out.len();
        let end_pos_limit = start_pos.saturating_add(chunk_uncomp_rem).min(avail_buf);
        let match_margin = K_MATCH_MAX_LEN + 17;
        if src.len() < 49
            || self.dict.total_pos == 0
            || start_pos == 0
            || !self.is_default_props()
            || dict_cap == 0
            || end_pos_limit <= start_pos + match_margin
        {
            return Ok((0, 0));
        }
        let valid_hist0 = start_pos.min(dict_cap);
        if self.rep.iter().any(|&r| (r as usize) >= valid_hist0) {
            return Ok((0, 0));
        }
        let mut fast_st = FastState {
            probs: self
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: self.rep,
            state: self.state,
            range: self.rc.range,
            code: self.rc.code,
            dict_cap,
            dict_pos: start_pos,
            pos_bias: 0,
        };
        let consumed = Self::decode_fast_inner::<FastLinear>(&mut fast_st, src, out, end_pos_limit);
        let produced = fast_st.dict_pos - start_pos;
        self.dict.total_pos += produced as u64;
        self.rc.range = fast_st.range;
        self.rc.code = fast_st.code;
        self.state = fast_st.state;
        self.rep = fast_st.rep;
        if fast_st.probs.dict_cap_fast == 0 {
            return Err(LzmaError::CorruptData(
                "LZMA match distance exceeds available history",
            ));
        }
        Ok((consumed, produced))
    }

    fn decode_fast_default_nowrap(
        &mut self,
        src: &[u8],
        max_produce: usize,
    ) -> Result<(usize, usize)> {
        let dict_cap = self.dict.capacity;
        let limit_cap = self.dict.ring_buf_limit();
        let start_dict_pos = self.dict.pos;
        let avail_buf = self.dict.buf.len();
        let pos_cap_bound = if self.dict.direct {
            avail_buf
        } else {
            avail_buf.min(limit_cap.saturating_sub(1))
        };
        let end_pos_limit = start_dict_pos
            .saturating_add(max_produce)
            .min(pos_cap_bound);
        let match_margin = K_MATCH_MAX_LEN + 17;
        if end_pos_limit <= start_dict_pos + match_margin {
            return Ok((0, 0));
        }
        let dict_limit = end_pos_limit - match_margin;
        let valid_hist0 = start_dict_pos.min(dict_cap);
        if dict_cap == 0
            || src.len() < 49
            || start_dict_pos == 0
            || start_dict_pos >= dict_limit
            || dict_limit + match_margin > avail_buf
            || self.rep.iter().any(|&r| (r as usize) >= valid_hist0)
        {
            return Ok((0, 0));
        }

        let mut fast_st = FastState {
            probs: self
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: self.rep,
            state: self.state,
            range: self.rc.range,
            code: self.rc.code,
            dict_cap,
            dict_pos: start_dict_pos,
            pos_bias: 0,
        };
        let consumed = Self::decode_fast_inner::<FastLinear>(
            &mut fast_st,
            src,
            &mut self.dict.buf,
            end_pos_limit,
        );
        let produced = fast_st.dict_pos - start_dict_pos;
        self.dict.pos = fast_st.dict_pos;
        self.dict.total_pos += produced as u64;
        if !self.dict.direct {
            self.dict.pending_emit += produced;
        }
        self.rc.range = fast_st.range;
        self.rc.code = fast_st.code;
        self.state = fast_st.state;
        self.rep = fast_st.rep;
        if fast_st.probs.dict_cap_fast == 0 {
            return Err(LzmaError::CorruptData(
                "LZMA match distance exceeds available history",
            ));
        }
        Ok((consumed, produced))
    }

    fn decode_fast_default_wrap(
        &mut self,
        src: &[u8],
        max_produce: usize,
    ) -> Result<(usize, usize)> {
        let dict_cap = self.dict.capacity;
        let start_dict_pos = self.dict.pos;
        let avail_buf = self.dict.buf.len();
        let pos_cap_bound = avail_buf.min(dict_cap.saturating_sub(1));
        let end_pos_limit = start_dict_pos
            .saturating_add(max_produce)
            .min(pos_cap_bound);
        let match_margin = K_MATCH_MAX_LEN + 17;
        if end_pos_limit <= start_dict_pos + match_margin {
            return Ok((0, 0));
        }
        let dict_limit = end_pos_limit - match_margin;
        if dict_cap == 0
            || src.len() < 49
            || start_dict_pos == 0
            || start_dict_pos >= dict_limit
            || dict_limit + match_margin > avail_buf
            || avail_buf < dict_cap
            || self.rep.iter().any(|&r| (r as usize) >= dict_cap)
        {
            return Ok((0, 0));
        }

        let pos_bias = (self.dict.total_pos as usize).wrapping_sub(start_dict_pos);
        if pos_bias.trailing_zeros() < 2 {
            return Ok((0, 0));
        }
        let mut fast_st = FastState {
            probs: self
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: self.rep,
            state: self.state,
            range: self.rc.range,
            code: self.rc.code,
            dict_cap,
            dict_pos: start_dict_pos,
            pos_bias,
        };
        let consumed = Self::decode_fast_inner::<FastCircular>(
            &mut fast_st,
            src,
            &mut self.dict.buf,
            end_pos_limit,
        );
        let produced = fast_st.dict_pos - start_dict_pos;
        self.dict.pos = fast_st.dict_pos;
        self.dict.total_pos += produced as u64;
        self.dict.pending_emit += produced;
        self.rc.range = fast_st.range;
        self.rc.code = fast_st.code;
        self.state = fast_st.state;
        self.rep = fast_st.rep;
        if fast_st.probs.dict_cap_fast == 0 {
            return Err(LzmaError::CorruptData(
                "LZMA match distance exceeds available history",
            ));
        }
        Ok((consumed, produced))
    }

    fn decode_fast_fallback(
        &mut self,
        src: &[u8],
        max_produce: usize,
        default_props: bool,
        no_wrap: bool,
    ) -> Result<(usize, usize)> {
        if default_props {
            self.decode_fast_fallback_inner::<true>(src, max_produce, no_wrap)
        } else {
            self.decode_fast_fallback_inner::<false>(src, max_produce, no_wrap)
        }
    }

    #[inline(never)]
    fn decode_fast_fallback_inner<const DEFAULT_PROPS: bool>(
        &mut self,
        src: &[u8],
        max_produce: usize,
        no_wrap: bool,
    ) -> Result<(usize, usize)> {
        const BIAS_0: u32 = K_BIT_MODEL_TOTAL - (1 << K_NUM_MOVE_BITS) + 1;
        #[inline]
        fn sel_u32(cond: bool, on_true: u32, on_false: u32) -> u32 {
            core::hint::select_unpredictable(cond, on_true, on_false)
        }
        #[inline]
        fn sel_usize(cond: bool, on_true: usize, on_false: usize) -> usize {
            core::hint::select_unpredictable(cond, on_true, on_false)
        }
        #[inline]
        fn upd_prob_u16(cur: u32, is_one: bool) -> u16 {
            let p_zero = cur.wrapping_sub(BIAS_0);
            let upd = sel_u32(is_one, cur, p_zero);
            cur.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16
        }

        debug_assert!(!(DEFAULT_PROPS && no_wrap));
        let dict_cap = self.dict.capacity;
        let limit_cap = self.dict.ring_buf_limit();
        let dict_full = self.dict.full;
        let is_direct = self.dict.direct;
        let hist_start = self.dict.hist_start;
        let start_dict_pos = self.dict.pos;
        let avail_buf = self.dict.buf.len();
        let pos_cap_bound = if is_direct {
            avail_buf
        } else {
            avail_buf.min(limit_cap.saturating_sub(1))
        };
        let end_pos_limit = start_dict_pos
            .saturating_add(max_produce)
            .min(pos_cap_bound);
        let dict_limit = end_pos_limit.saturating_sub(K_MATCH_MAX_LEN);
        let valid_hist0 = if is_direct {
            (start_dict_pos - hist_start).min(dict_cap)
        } else if dict_full {
            dict_cap
        } else {
            (start_dict_pos - hist_start).min(dict_cap)
        };
        if self.rep.iter().any(|&r| (r as usize) >= valid_hist0) {
            return Ok((0, 0));
        }
        let lc = usize::from(self.props.lc).min(8);
        let lp = usize::from(self.props.lp).min(4);
        let pb = usize::from(self.props.pb).min(4);
        if start_dict_pos == 0
            || src.len() < 64
            || start_dict_pos >= dict_limit
            || dict_limit + K_MATCH_MAX_LEN > avail_buf
            || self.probs.lit_slice_len() < (1usize << (lc + lp)) * 0x300
        {
            return Ok((0, 0));
        }
        let dict_buf = if no_wrap {
            &mut self.dict.buf[..dict_limit + K_MATCH_MAX_LEN]
        } else {
            &mut self.dict.buf[..avail_buf]
        };
        let pb_mask = (1usize << pb) - 1;
        let lp_mask = (1usize << lp) - 1;
        let lit_ctx_mask = (1usize << (lc + lp)) - 1;
        let pos_bias = (self.dict.total_pos as usize).wrapping_sub(start_dict_pos);
        let mut rep0 = self.rep[0];
        let mut dict_pos = start_dict_pos;
        let mut prev_byte = dict_buf[start_dict_pos - 1];
        let mut state = self.state;
        let mut range = self.rc.range;
        let mut code = self.rc.code;
        let mut in_idx = 0usize;
        let in_limit = src.len() - 64;
        let core = self
            .probs
            .core
            .get_or_insert_with(|| Box::new(LzmaDecCoreProbs::new()));
        let lit_dyn = &mut self.probs.lit_extra[..];
        let mut corrupt_dist = false;

        macro_rules! rc_norm {
            ($sym:ident, $bi:ident) => {
                if range < K_TOP_VALUE {
                    range <<= 8;
                    code = (code << 8) | u32::from($sym[$bi & 63]);
                    $bi += 1;
                }
            };
        }
        macro_rules! rc_bit {
            ($prob:expr, $sym:ident, $bi:ident, $on0:block, $on1:block) => {{
                let slot = &mut $prob;
                let p = u32::from(*slot);
                let bound = (range >> 11) * p;
                if code < bound {
                    range = bound;
                    *slot = (p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS)) as u16;
                    rc_norm!($sym, $bi);
                    $on0
                } else {
                    range -= bound;
                    code -= bound;
                    *slot = (p - (p >> K_NUM_MOVE_BITS)) as u16;
                    rc_norm!($sym, $bi);
                    $on1
                }
            }};
        }
        macro_rules! pp_len3 {
            ($t:expr, $sym:ident, $bi:ident) => {{
                let t = $t;
                let mut p0 = u32::from(t[1]);
                let mut p1 = u32::from(t[2]);
                let mut alt = u32::from(t[3]);
                let bound = (range >> 11) * p0;
                let r1 = range - bound;
                let (c1, uf) = code.overflowing_sub(bound);
                let is_one = !uf;
                range = sel_u32(is_one, r1, bound);
                code = sel_u32(is_one, c1, code);
                p1 = sel_u32(is_one, alt, p1);
                t[1] = upd_prob_u16(p0, is_one);
                let mut s = sel_usize(is_one, 3, 2);
                p0 = u32::from(t[(s << 1) & 6]);
                rc_norm!($sym, $bi);

                let s0 = (s << 1) & 6;
                alt = u32::from(t[s0 + 1]);
                let bound = (range >> 11) * p1;
                let r1 = range - bound;
                let (c1, uf) = code.overflowing_sub(bound);
                let is_one = !uf;
                range = sel_u32(is_one, r1, bound);
                code = sel_u32(is_one, c1, code);
                p0 = sel_u32(is_one, alt, p0);
                t[s & 7] = upd_prob_u16(p1, is_one);
                s = sel_usize(is_one, s0 + 1, s0);
                rc_norm!($sym, $bi);

                let s0 = (s << 1) & 0x0E;
                let bound = (range >> 11) * p0;
                let r1 = range - bound;
                let (c1, uf) = code.overflowing_sub(bound);
                let is_one = !uf;
                range = sel_u32(is_one, r1, bound);
                code = sel_u32(is_one, c1, code);
                t[s & 7] = upd_prob_u16(p0, is_one);
                s = sel_usize(is_one, s0 + 1, s0);
                rc_norm!($sym, $bi);
                s - 8
            }};
        }
        macro_rules! cbit_fb {
            ($prob:expr, $sym:ident, $bi:ident) => {{
                let slot = &mut $prob;
                let p = u32::from(*slot);
                let bound = (range >> 11) * p;
                let r1 = range - bound;
                let p_zero = p.wrapping_sub(BIAS_0);
                let (c1, uf) = code.overflowing_sub(bound);
                let is_one = !uf;
                range = sel_u32(is_one, r1, bound);
                code = sel_u32(is_one, c1, code);
                let upd = sel_u32(is_one, p, p_zero);
                *slot = p.wrapping_sub(((upd as i32) >> K_NUM_MOVE_BITS) as u32) as u16;
                rc_norm!($sym, $bi);
                usize::from(is_one)
            }};
        }
        macro_rules! decode_len_fast {
            ($lp:expr, $ps:expr, $sym:ident, $bi:ident) => {{
                let lp = $lp;
                let ps_idx = $ps & 15;
                if rc_bit!(lp.choice, $sym, $bi, { true }, { false }) {
                    K_MATCH_MIN_LEN + pp_len3!(&mut lp.low[ps_idx], $sym, $bi)
                } else if cbit_fb!(lp.choice2, $sym, $bi) == 0 {
                    K_MATCH_MIN_LEN + 8 + pp_len3!(&mut lp.mid[ps_idx], $sym, $bi)
                } else {
                    let (l, r, c, w) =
                        Self::decode_len_high_fast(&mut lp.high, range, code, $sym, $bi);
                    range = r;
                    code = c;
                    $bi = w;
                    l
                }
            }};
        }

        macro_rules! pp_slot6_fb {
            ($t:expr, $sym:ident, $bi:ident) => {{
                let t = $t;
                let mut s = 1usize;
                let mut p0 = u32::from(t[1]);
                let mut p1 = u32::from(t[2]);
                macro_rules! step {
                    ($pa:ident, $pb:ident, $load:expr) => {{
                        let s0 = (s << 1) & 0x3E;
                        let alt = u32::from(t[s0 + 1]);
                        let bound = (range >> 11) * $pa;
                        let r1 = range - bound;
                        let (c1, uf) = code.overflowing_sub(bound);
                        let is_one = !uf;
                        range = sel_u32(is_one, r1, bound);
                        code = sel_u32(is_one, c1, code);
                        $pb = sel_u32(is_one, alt, $pb);
                        t[s & 0x3F] = upd_prob_u16($pa, is_one);
                        s = sel_usize(is_one, s0 + 1, s0);
                        if $load {
                            $pa = u32::from(t[(s << 1) & 0x3E]);
                        }
                        rc_norm!($sym, $bi);
                    }};
                }
                step!(p0, p1, true);
                step!(p1, p0, true);
                step!(p0, p1, true);
                step!(p1, p0, true);
                step!(p0, p1, false);
                let bound = (range >> 11) * p1;
                let r1 = range - bound;
                let (c1, uf) = code.overflowing_sub(bound);
                let is_one = !uf;
                range = sel_u32(is_one, r1, bound);
                code = sel_u32(is_one, c1, code);
                t[s & 0x3F] = upd_prob_u16(p1, is_one);
                s = sel_usize(is_one, (s << 1) + 1, s << 1);
                rc_norm!($sym, $bi);
                (s - 64) as u32 & 0x3F
            }};
        }

        'outer_fb: while in_idx < in_limit && dict_pos < dict_limit {
            let sym: &[u8; 64] = src[in_idx..in_idx + 64]
                .try_into()
                .expect("in_limit <= len - 64");
            let mut bi = 0usize;
            while dict_pos < dict_limit && bi <= 15 {
                let pos_low = if no_wrap {
                    dict_pos
                } else {
                    dict_pos.wrapping_add(pos_bias)
                };
                let pos_state = pos_low & if DEFAULT_PROPS { 3 } else { pb_mask };
                let state_idx = ((state & 15) << 4) | pos_state;

                if rc_bit!(core.is_match[state_idx], sym, bi, { true }, { false }) {
                    let t: &mut [u16; 0x300] = if DEFAULT_PROPS {
                        &mut core.lit_default[usize::from(prev_byte) >> 5]
                    } else {
                        let lit_ctx = (((pos_low & lp_mask) << lc)
                            + (usize::from(prev_byte) >> (8 - lc)))
                            & lit_ctx_mask;
                        let lit_base = lit_ctx * 0x300;
                        let lit_src: &mut [u16] = if lit_dyn.is_empty() {
                            core.lit_default.as_flattened_mut()
                        } else {
                            lit_dyn
                        };
                        (&mut lit_src[lit_base..lit_base + 0x300])
                            .try_into()
                            .expect("lit_slice length verified above")
                    };
                    if state < 7 {
                        let mut s = 1usize;
                        let mut p0 = u32::from(t[1]);
                        let mut p1 = u32::from(t[2]);
                        macro_rules! pp_lit_next {
                            ($cur:ident, $nxt:ident, $load_next:expr) => {{
                                let s0 = (s << 1) & 0xFE;
                                let alt = u32::from(t[s0 + 1]);
                                let bound = (range >> 11) * $cur;
                                let r1 = range - bound;
                                let (c1, uf) = code.overflowing_sub(bound);
                                let is_one = !uf;
                                range = sel_u32(is_one, r1, bound);
                                code = sel_u32(is_one, c1, code);
                                $nxt = sel_u32(is_one, alt, $nxt);
                                t[s & 0xFF] = upd_prob_u16($cur, is_one);
                                s = sel_usize(is_one, s0 + 1, s0);
                                if $load_next {
                                    $cur = u32::from(t[(s << 1) & 0xFE]);
                                }
                                rc_norm!(sym, bi);
                            }};
                        }
                        pp_lit_next!(p0, p1, true);
                        pp_lit_next!(p1, p0, true);
                        pp_lit_next!(p0, p1, true);
                        pp_lit_next!(p1, p0, true);
                        pp_lit_next!(p0, p1, true);
                        pp_lit_next!(p1, p0, true);
                        pp_lit_next!(p0, p1, false);
                        let s0 = (s << 1) & 0x1FE;
                        let bound = (range >> 11) * p1;
                        let r1 = range - bound;
                        let (c1, uf) = code.overflowing_sub(bound);
                        let is_one = !uf;
                        range = sel_u32(is_one, r1, bound);
                        code = sel_u32(is_one, c1, code);
                        t[s & 0xFF] = upd_prob_u16(p1, is_one);
                        s = sel_usize(is_one, s0 + 1, s0);
                        rc_norm!(sym, bi);
                        let b = s as u8;
                        dict_buf[dict_pos] = b;
                        prev_byte = b;
                        dict_pos += 1;
                        state = state.saturating_sub(3);
                    } else {
                        let r0 = rep0 as usize;
                        let m_idx = if no_wrap || dict_pos > r0 {
                            dict_pos - 1 - r0
                        } else if is_direct {
                            corrupt_dist = true;
                            in_idx += bi;
                            break 'outer_fb;
                        } else {
                            (dict_cap + dict_pos - 1 - r0).min(dict_buf.len() - 1)
                        };
                        let mut mb = usize::from(dict_buf[m_idx]);
                        let mut offs = 0x100usize;
                        let mut s = 1usize;
                        while s < 0x100 {
                            mb <<= 1;
                            let match_bit = mb & offs;
                            let idx = (offs & 0x100) + (match_bit & 0x100) + (s & 0xFF);
                            let p = u32::from(t[idx]);
                            let bound = (range >> 11) * p;
                            let r1 = range - bound;
                            let (c1, uf) = code.overflowing_sub(bound);
                            let is_one = !uf;
                            range = sel_u32(is_one, r1, bound);
                            code = sel_u32(is_one, c1, code);
                            t[idx] = upd_prob_u16(p, is_one);
                            offs ^= match_bit;
                            offs = sel_usize(is_one, match_bit, offs);
                            let s0 = s << 1;
                            s = sel_usize(is_one, s0 + 1, s0);
                            rc_norm!(sym, bi);
                        }
                        let b = s as u8;
                        dict_buf[dict_pos] = b;
                        prev_byte = b;
                        dict_pos += 1;
                        state = if state < 10 { state - 3 } else { state - 6 };
                    }
                    continue;
                }

                let st = state & 15;
                let is_rep_bit = rc_bit!(core.is_rep[st], sym, bi, { false }, { true });
                let is_short_rep = if is_rep_bit {
                    let g0_zero = rc_bit!(core.is_rep_g0[st], sym, bi, { true }, { false });
                    if g0_zero {
                        rc_bit!(core.is_rep0_long[state_idx], sym, bi, { true }, { false })
                    } else {
                        let g1_zero = rc_bit!(core.is_rep_g1[st], sym, bi, { true }, { false });
                        let dist = if g1_zero {
                            self.rep[1]
                        } else {
                            let g2_zero = rc_bit!(core.is_rep_g2[st], sym, bi, { true }, { false });
                            if g2_zero {
                                let d = self.rep[2];
                                self.rep[2] = self.rep[1];
                                d
                            } else {
                                let d = self.rep[3];
                                self.rep[3] = self.rep[2];
                                self.rep[2] = self.rep[1];
                                d
                            }
                        };
                        self.rep[1] = rep0;
                        rep0 = dist;
                        false
                    }
                } else {
                    self.rep[3] = self.rep[2];
                    self.rep[2] = self.rep[1];
                    self.rep[1] = rep0;
                    false
                };

                if is_short_rep {
                    let r0 = rep0 as usize;
                    let s_idx = if no_wrap || dict_pos > r0 {
                        dict_pos - 1 - r0
                    } else if is_direct {
                        corrupt_dist = true;
                        in_idx += bi;
                        break 'outer_fb;
                    } else {
                        (dict_cap + dict_pos - 1 - r0).min(dict_buf.len() - 1)
                    };
                    state = if st < 7 { 9 } else { 11 };
                    let b = dict_buf[s_idx];
                    dict_buf[dict_pos] = b;
                    prev_byte = b;
                    dict_pos += 1;
                    continue;
                }

                state = if is_rep_bit {
                    if st < 7 { 8 } else { 11 }
                } else if st < 7 {
                    7
                } else {
                    10
                };

                let len_probs = if is_rep_bit {
                    &mut core.rep_len
                } else {
                    &mut core.match_len
                };
                let len = decode_len_fast!(len_probs, pos_state, sym, bi);

                if !is_rep_bit {
                    let len_state = (len - K_MATCH_MIN_LEN).min(K_NUM_LEN_TO_POS_STATES - 1);
                    let pos_slot = pp_slot6_fb!(&mut core.pos_slot[len_state], sym, bi);

                    let dist64 = if pos_slot < K_START_POS_MODEL_INDEX {
                        u64::from(pos_slot)
                    } else {
                        let num_direct_bits = (pos_slot >> 1) - 1;
                        let d = u64::from(2 | (pos_slot & 1)) << num_direct_bits;
                        if pos_slot < K_END_POS_MODEL_INDEX {
                            let base = (d as usize) - (pos_slot as usize);
                            let mut pm = 1usize;
                            let mut sym_d = 0u64;
                            for bit_idx in 0..num_direct_bits {
                                let idx = (base + pm - 1) & 0x7F;
                                let p = u32::from(core.pos_decoders[idx]);
                                let bound = (range >> 11) * p;
                                let r1 = range - bound;
                                let (c1, uf) = code.overflowing_sub(bound);
                                let is_one = !uf;
                                range = sel_u32(is_one, r1, bound);
                                code = sel_u32(is_one, c1, code);
                                core.pos_decoders[idx] = upd_prob_u16(p, is_one);
                                let pm0 = pm << 1;
                                pm = sel_usize(is_one, pm0 + 1, pm0);
                                if is_one {
                                    sym_d |= 1u64 << bit_idx;
                                }
                                rc_norm!(sym, bi);
                            }
                            d + sym_d
                        } else {
                            let (dist_far, r, c, w) = Self::decode_dist_far_fast(
                                &mut core.pos_align,
                                num_direct_bits,
                                d,
                                range,
                                code,
                                sym,
                                bi,
                            );
                            range = r;
                            code = c;
                            bi = w;
                            dist_far
                        }
                    };
                    let valid_hist = if is_direct {
                        (dict_pos - hist_start).min(dict_cap)
                    } else if dict_full {
                        dict_cap
                    } else {
                        (dict_pos - hist_start).min(dict_cap)
                    };
                    if dist64 >= valid_hist as u64 {
                        corrupt_dist = true;
                        in_idx += bi;
                        break 'outer_fb;
                    }
                    rep0 = dist64 as u32;
                }

                let dist = rep0 as usize;
                if no_wrap && dict_pos + 8 <= dict_buf.len() && dist >= 7 && len <= 8 {
                    let src_idx = dict_pos - 1 - dist;
                    let (hist, out) = dict_buf.split_at_mut(dict_pos);
                    out[..8].copy_from_slice(&hist[src_idx..src_idx + 8]);
                } else if (no_wrap || dict_pos > dist) && dist + 1 >= len {
                    let mut sp = dict_pos - 1 - dist;
                    let mut dp = dict_pos;
                    let mut rem = len;
                    while rem >= 8 {
                        if let Some(w) = dict_buf[sp..].first_chunk::<8>().copied()
                            && let Some(dst) = dict_buf[dp..].first_chunk_mut::<8>()
                        {
                            *dst = w;
                        }
                        sp += 8;
                        dp += 8;
                        rem -= 8;
                    }
                    for i in 0..rem {
                        dict_buf[dp + i] = dict_buf[sp + i];
                    }
                } else if (no_wrap || dict_pos > dist) && dist == 0 {
                    let b = prev_byte;
                    let mut p = dict_pos;
                    let mut rem = len;
                    while rem >= 8 {
                        if let Some(dst) = dict_buf[p..].first_chunk_mut::<8>() {
                            *dst = [b; 8];
                        }
                        p += 8;
                        rem -= 8;
                    }
                    for i in 0..rem {
                        dict_buf[p + i] = b;
                    }
                } else if no_wrap || dict_pos > dist {
                    let src_start = dict_pos - 1 - dist;
                    for i in 0..len {
                        dict_buf[dict_pos + i] = dict_buf[src_start + i];
                    }
                } else if is_direct {
                    corrupt_dist = true;
                    in_idx += bi;
                    break 'outer_fb;
                } else {
                    Self::copy_wrap_match(dict_buf, dict_pos, dict_cap, dist, len);
                }
                dict_pos += len;
                prev_byte = dict_buf[dict_pos - 1];
            }
            in_idx += bi;
        }

        let produced = dict_pos - start_dict_pos;
        self.rc.range = range;
        self.rc.code = code;
        self.state = state;
        self.rep[0] = rep0;
        self.dict.pos = dict_pos;
        self.dict.total_pos += produced as u64;
        if !self.dict.direct {
            self.dict.pending_emit += produced;
        }
        if corrupt_dist {
            return Err(LzmaError::CorruptData(
                "LZMA match distance exceeds available history",
            ));
        }
        Ok((in_idx, produced))
    }
}

#[inline]
fn get_pos_slot(pos: u32) -> u32 {
    if pos < 4 {
        pos
    } else {
        let bit = pos.ilog2();
        (bit << 1) + ((pos >> (bit - 1)) & 1)
    }
}

#[derive(Debug, Clone, Copy)]
struct Optimal {
    price: u32,
    back_prev: u32,
    back_prev_2: u32,
    backs: [u32; 4],
    /// Low 13 bits (`0..8191`): `pos_prev`; bit 14 (`0x4000`): `prev_1_is_char`; bit 15 (`0x8000`): `prev_2`.
    pos_prev_flags: u16,
    /// Low 12 bits (`0..4095`): `pos_prev_2`; top 4 bits (`12..15`): `state`.
    pos_prev2_state: u16,
}

impl Optimal {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pos_prev(self) -> usize {
        (self.pos_prev_flags & 0x1FFF) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prev_1_is_char(self) -> bool {
        (self.pos_prev_flags & 0x4000) != 0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn prev_2(self) -> bool {
        (self.pos_prev_flags & 0x8000) != 0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pos_prev_2(self) -> usize {
        (self.pos_prev2_state & 0x0FFF) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn state(self) -> usize {
        (self.pos_prev2_state >> 12) as usize
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn set_pos_prev(&mut self, pos_prev: u16) {
        self.pos_prev_flags = (self.pos_prev_flags & 0xE000) | (pos_prev & 0x1FFF);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn set_pos_prev_and_flags(&mut self, pos_prev: u16, prev_1_is_char: bool, prev_2: bool) {
        self.pos_prev_flags =
            (pos_prev & 0x1FFF) | (u16::from(prev_1_is_char) << 14) | (u16::from(prev_2) << 15);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn set_prev_1_is_char(&mut self, v: bool) {
        self.pos_prev_flags = (self.pos_prev_flags & !0x4000) | (u16::from(v) << 14);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn set_pos_prev_2(&mut self, pos_prev_2: u16) {
        self.pos_prev2_state = (self.pos_prev2_state & 0xF000) | (pos_prev_2 & 0x0FFF);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn set_state(&mut self, state: u8) {
        self.pos_prev2_state = (self.pos_prev2_state & 0x0FFF) | (u16::from(state) << 12);
    }
}

impl Default for Optimal {
    fn default() -> Self {
        Self {
            price: K_INFINITY_PRICE,
            back_prev: 0,
            back_prev_2: 0,
            backs: [0; 4],
            pos_prev_flags: 0,
            pos_prev2_state: 0,
        }
    }
}

const _: () = assert!(core::mem::size_of::<Optimal>() == 32);

#[derive(Debug, Clone)]
struct LenPriceTable {
    prices: Box<[[u32; 272]]>,
    counters: [u32; K_NUM_POS_STATES_MAX],
}

impl LenPriceTable {
    fn new() -> Self {
        Self {
            prices: vec![[0u32; 272]; K_NUM_POS_STATES_MAX].into_boxed_slice(),
            counters: [0u32; K_NUM_POS_STATES_MAX],
        }
    }

    fn update_all(&mut self, probs: &LenProbs, num_pos_states: usize) {
        for ps in 0..num_pos_states.min(K_NUM_POS_STATES_MAX) {
            probs.fill_prices(ps, &mut self.prices[ps]);
            self.counters[ps] = 32;
        }
    }

    #[inline]
    fn maybe_refresh(&mut self, probs: &LenProbs, pos_state: usize) {
        let ps = pos_state & (K_NUM_POS_STATES_MAX - 1);
        if self.counters[ps] == 0 {
            probs.fill_prices(ps, &mut self.prices[ps]);
            self.counters[ps] = 32;
        } else {
            self.counters[ps] -= 1;
        }
    }
}

/// Core LZMA1 encoder engine driving LZMA2 chunk generation.
#[derive(Debug, Clone)]
pub(crate) struct Lzma1EncoderCore {
    pub(crate) options: LzmaOptions,
    pub(crate) mf: MatchFinder,
    pub(crate) rc: RangeEncoder,
    probs: LzmaProbs,
    state: usize,
    rep: [u32; 4],
    total_pos: u64,
    opt: Vec<Optimal>,
    match_buf: [Match; MATCH_SCRATCH_CAP],
    pos_slot_prices: [[u32; 64]; K_NUM_LEN_TO_POS_STATES],
    distances_prices: [[u32; K_NUM_FULL_DISTANCES]; K_NUM_LEN_TO_POS_STATES],
    align_prices: [u32; 16],
    match_len_prices: LenPriceTable,
    rep_len_prices: LenPriceTable,
    match_price_count: u32,
    align_price_count: u32,
    dist_table_size: usize,
}

impl Lzma1EncoderCore {
    pub(crate) fn new(options: LzmaOptions) -> Self {
        let mf = MatchFinder::new(
            options.mf,
            options.dict_size,
            options.nice_len,
            options.depth,
        );
        let opt_len = if options.mode == CompressionMode::Normal {
            K_NUM_OPTS + 1
        } else {
            0
        };
        let dist_table_size = (get_pos_slot(options.dict_size - 1) as usize + 1).min(64);
        let mut enc = Self {
            options,
            mf,
            rc: RangeEncoder::new(),
            probs: LzmaProbs::new(options.props),
            state: 0,
            rep: [0; 4],
            total_pos: 0,
            opt: vec![Optimal::default(); opt_len],
            match_buf: [ZERO_MATCH; MATCH_SCRATCH_CAP],
            pos_slot_prices: [[0u32; 64]; K_NUM_LEN_TO_POS_STATES],
            distances_prices: [[0u32; K_NUM_FULL_DISTANCES]; K_NUM_LEN_TO_POS_STATES],
            align_prices: [0u32; 16],
            match_len_prices: LenPriceTable::new(),
            rep_len_prices: LenPriceTable::new(),
            match_price_count: 0,
            align_price_count: 0,
            dist_table_size,
        };
        enc.refresh_all_prices();
        enc
    }

    pub(crate) fn reset_state(&mut self, new_props: Option<LzmaProperties>) {
        if let Some(p) = new_props {
            self.options.props = p;
        }
        self.probs.reset(self.options.props);
        self.state = 0;
        self.rep = [0; 4];
        self.refresh_all_prices();
    }

    fn refresh_all_prices(&mut self) {
        let num_ps = 1usize << self.options.props.pb;
        self.match_len_prices
            .update_all(&self.probs.match_len, num_ps);
        self.rep_len_prices.update_all(&self.probs.rep_len, num_ps);
        self.fill_distances_prices();
        self.fill_align_prices();
    }

    fn fill_distances_prices(&mut self) {
        for len_state in 0..K_NUM_LEN_TO_POS_STATES {
            let mut slot_tree = [0u32; 128];
            let ps_probs = &self.probs.pos_slot[len_state];
            for m in 1..64usize {
                let base = slot_tree[m];
                let prob = ps_probs[m];
                slot_tree[m << 1] = base + bit_price0_fast(prob);
                slot_tree[(m << 1) | 1] = base + bit_price1_fast(prob);
            }
            for slot in 0..self.dist_table_size {
                let mut price = slot_tree[64 + slot];
                if slot >= K_END_POS_MODEL_INDEX as usize {
                    let num_bits = (slot >> 1) - 1;
                    price += direct_bits_price((num_bits as u32) - K_NUM_ALIGN_BITS);
                }
                self.pos_slot_prices[len_state][slot] = price;
            }
            for dist in 0..4usize {
                self.distances_prices[len_state][dist] = self.pos_slot_prices[len_state][dist];
            }
            for dist in 4..K_NUM_FULL_DISTANCES {
                let pos_slot = get_pos_slot(dist as u32);
                let footer_bits = (pos_slot >> 1) - 1;
                let base_val = (2 | (pos_slot & 1)) << footer_bits;
                let base_idx = (base_val - pos_slot) as usize;
                let rev_price = Self::rev_tree_price_slice(
                    &self.probs.pos_decoders,
                    base_idx,
                    footer_bits,
                    (dist as u32) - base_val,
                );
                self.distances_prices[len_state][dist] =
                    self.pos_slot_prices[len_state][pos_slot as usize] + rev_price;
            }
        }
        self.match_price_count = 0;
    }

    fn fill_align_prices(&mut self) {
        for i in 0..16u32 {
            self.align_prices[i as usize] =
                bit_tree_reverse_price(&self.probs.pos_align, K_NUM_ALIGN_BITS, i);
        }
        self.align_price_count = 0;
    }

    #[inline]
    fn rev_tree_price_slice(probs: &[u16], base: usize, num_bits: u32, mut symbol: u32) -> u32 {
        let mut price = 0u32;
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = symbol & 1;
            symbol >>= 1;
            price += bit_price_fast(probs[base + m - 1], bit);
            m = (m << 1) | (bit as usize);
        }
        price
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn get_pure_rep_price(
        probs: &LzmaProbs,
        rep_index: usize,
        state: usize,
        pos_state: usize,
    ) -> u32 {
        if rep_index == 0 {
            bit_price0_fast(probs.is_rep_g0[state])
                + bit_price1_fast(probs.is_rep0_long[(state << 4) + pos_state])
        } else {
            let mut price = bit_price1_fast(probs.is_rep_g0[state]);
            if rep_index == 1 {
                price += bit_price0_fast(probs.is_rep_g1[state]);
            } else {
                price += bit_price1_fast(probs.is_rep_g1[state]);
                price += bit_price_fast(probs.is_rep_g2[state], (rep_index - 2) as u32);
            }
            price
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn get_rep_len1_price(probs: &LzmaProbs, state: usize, pos_state: usize) -> u32 {
        bit_price0_fast(probs.is_rep_g0[state])
            + bit_price0_fast(probs.is_rep0_long[(state << 4) + pos_state])
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn get_lit_price(
        probs: &LzmaProbs,
        props: LzmaProperties,
        pos: u64,
        prev_byte: u8,
        state: usize,
        cur_byte: u8,
        match_byte: u8,
    ) -> u32 {
        if props.lp == 0 && props.lc == 3 && probs.lit_extra.is_empty() {
            let sub = &probs.core.lit_default[(usize::from(prev_byte) >> 5) & 7];
            Self::lit_slice_price(sub, state, cur_byte, match_byte)
        } else {
            Self::get_lit_price_general(probs, props, pos, prev_byte, state, cur_byte, match_byte)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn lit_slice_price(sub: &[u16; 0x300], state: usize, cur_byte: u8, match_byte: u8) -> u32 {
        let mut price = 0u32;
        let mut symbol = 1usize;
        let mut c = usize::from(cur_byte);
        if state < 7 {
            for _ in 0..8 {
                c <<= 1;
                let bit = (c >> 8) & 1;
                price += bit_price_fast(sub[symbol], bit as u32);
                symbol = (symbol << 1) | bit;
            }
        } else {
            let mut offs = 0x100usize;
            let mut m = usize::from(match_byte);
            for _ in 0..8 {
                m <<= 1;
                c <<= 1;
                let match_bit = m & offs;
                let bit = (c >> 8) & 1;
                let idx = offs + match_bit + (symbol & 0xFF);
                price += bit_price_fast(sub[idx], bit as u32);
                symbol = (symbol << 1) | bit;
                offs &= !(match_bit ^ (bit << 8));
            }
        }
        price
    }

    #[cold]
    #[inline(never)]
    fn get_lit_price_general(
        probs: &LzmaProbs,
        props: LzmaProperties,
        pos: u64,
        prev_byte: u8,
        state: usize,
        cur_byte: u8,
        match_byte: u8,
    ) -> u32 {
        let lp_mask = (1usize << props.lp) - 1;
        let lit_ctx =
            (((pos as usize) & lp_mask) << props.lc) + (usize::from(prev_byte) >> (8 - props.lc));
        let base = lit_ctx * 0x300;
        let sub: &[u16; 0x300] = (&probs.lit_slice()[base..base + 0x300])
            .try_into()
            .expect("lit_slice length covers all contexts");
        Self::lit_slice_price(sub, state, cur_byte, match_byte)
    }

    #[inline]
    fn encode_literal(&mut self, cur_byte: u8, prev_byte: u8, match_byte: u8) {
        let pos_state = (self.total_pos as usize) & ((1usize << self.options.props.pb) - 1);
        let state_idx = (self.state << 4) + pos_state;
        self.rc.encode_bit(&mut self.probs.is_match[state_idx], 0);

        let sub: &mut [u16] = if self.options.props.lp == 0
            && self.options.props.lc == 3
            && self.probs.lit_extra.is_empty()
        {
            &mut self.probs.core.lit_default[(usize::from(prev_byte) >> 5) & 7]
        } else {
            let lp_mask = (1usize << self.options.props.lp) - 1;
            let lit_ctx = (((self.total_pos as usize) & lp_mask) << self.options.props.lc)
                + (usize::from(prev_byte) >> (8 - self.options.props.lc));
            let base = lit_ctx * 0x300;
            &mut self.probs.lit_slice_mut()[base..base + 0x300]
        };

        let mut symbol = 1usize;
        if self.state < 7 {
            for shift in (0..8).rev() {
                let bit = usize::from((cur_byte >> shift) & 1);
                self.rc.encode_bit(&mut sub[symbol], bit as u32);
                symbol = (symbol << 1) | bit;
            }
        } else {
            let mut matched = true;
            let mut m = match_byte;
            for shift in (0..8).rev() {
                let match_bit = usize::from((m >> 7) & 1);
                m <<= 1;
                let bit = usize::from((cur_byte >> shift) & 1);
                let idx = if matched {
                    ((1 + match_bit) << 8) + symbol
                } else {
                    symbol
                };
                self.rc.encode_bit(&mut sub[idx], bit as u32);
                if matched && bit != match_bit {
                    matched = false;
                }
                symbol = (symbol << 1) | bit;
            }
        }
        self.state = LITERAL_NEXT_STATE[self.state];
        self.total_pos += 1;
    }

    #[inline]
    fn encode_short_rep(&mut self) {
        let pos_state = (self.total_pos as usize) & ((1usize << self.options.props.pb) - 1);
        let state_idx = (self.state << 4) + pos_state;
        self.rc.encode_bit(&mut self.probs.is_match[state_idx], 1);
        self.rc.encode_bit(&mut self.probs.is_rep[self.state], 1);
        self.rc.encode_bit(&mut self.probs.is_rep_g0[self.state], 0);
        self.rc
            .encode_bit(&mut self.probs.is_rep0_long[state_idx], 0);
        self.state = if self.state < 7 { 9 } else { 11 };
        self.total_pos += 1;
    }

    #[inline]
    fn encode_rep(&mut self, rep_idx: usize, len: usize) {
        let pos_state = (self.total_pos as usize) & ((1usize << self.options.props.pb) - 1);
        let state_idx = (self.state << 4) + pos_state;
        self.rc.encode_bit(&mut self.probs.is_match[state_idx], 1);
        self.rc.encode_bit(&mut self.probs.is_rep[self.state], 1);
        if rep_idx == 0 {
            self.rc.encode_bit(&mut self.probs.is_rep_g0[self.state], 0);
            self.rc
                .encode_bit(&mut self.probs.is_rep0_long[state_idx], 1);
        } else {
            self.rc.encode_bit(&mut self.probs.is_rep_g0[self.state], 1);
            if rep_idx == 1 {
                self.rc.encode_bit(&mut self.probs.is_rep_g1[self.state], 0);
                self.rep.swap(0, 1);
            } else {
                self.rc.encode_bit(&mut self.probs.is_rep_g1[self.state], 1);
                if rep_idx == 2 {
                    self.rc.encode_bit(&mut self.probs.is_rep_g2[self.state], 0);
                    let d = self.rep[2];
                    self.rep[2] = self.rep[1];
                    self.rep[1] = self.rep[0];
                    self.rep[0] = d;
                } else {
                    self.rc.encode_bit(&mut self.probs.is_rep_g2[self.state], 1);
                    let d = self.rep[3];
                    self.rep[3] = self.rep[2];
                    self.rep[2] = self.rep[1];
                    self.rep[1] = self.rep[0];
                    self.rep[0] = d;
                }
            }
        }
        self.probs.rep_len.encode(&mut self.rc, len, pos_state);
        self.rep_len_prices
            .maybe_refresh(&self.probs.rep_len, pos_state);
        self.state = if self.state < 7 { 8 } else { 11 };
        self.total_pos += len as u64;
    }

    #[inline]
    fn encode_match(&mut self, dist: u32, len: usize) {
        let pos_state = (self.total_pos as usize) & ((1usize << self.options.props.pb) - 1);
        let state_idx = (self.state << 4) + pos_state;
        self.rc.encode_bit(&mut self.probs.is_match[state_idx], 1);
        self.rc.encode_bit(&mut self.probs.is_rep[self.state], 0);
        self.probs.match_len.encode(&mut self.rc, len, pos_state);
        self.match_len_prices
            .maybe_refresh(&self.probs.match_len, pos_state);

        let len_state = (len - K_MATCH_MIN_LEN).min(K_NUM_LEN_TO_POS_STATES - 1);
        let pos_slot = get_pos_slot(dist);
        self.rc
            .encode_bit_tree(&mut self.probs.pos_slot[len_state], 6, pos_slot);

        if pos_slot >= K_START_POS_MODEL_INDEX {
            let footer_bits = (pos_slot >> 1) - 1;
            let base_val = (2 | (pos_slot & 1)) << footer_bits;
            let pos_reduced = dist - base_val;
            if pos_slot < K_END_POS_MODEL_INDEX {
                let base_idx = (base_val - pos_slot) as usize;
                let mut m = 1usize;
                let mut sym = pos_reduced;
                for _ in 0..footer_bits {
                    let bit = sym & 1;
                    sym >>= 1;
                    self.rc
                        .encode_bit(&mut self.probs.pos_decoders[base_idx + m - 1], bit);
                    m = (m << 1) | (bit as usize);
                }
            } else {
                self.rc.encode_direct_bits(
                    pos_reduced >> K_NUM_ALIGN_BITS,
                    footer_bits - K_NUM_ALIGN_BITS,
                );
                self.rc.encode_bit_tree_reverse(
                    &mut self.probs.pos_align,
                    K_NUM_ALIGN_BITS,
                    pos_reduced & ((1 << K_NUM_ALIGN_BITS) - 1),
                );
                self.align_price_count += 1;
            }
        }

        self.rep[3] = self.rep[2];
        self.rep[2] = self.rep[1];
        self.rep[1] = self.rep[0];
        self.rep[0] = dist;
        self.match_price_count += 1;
        self.state = if self.state < 7 { 7 } else { 10 };
        self.total_pos += len as u64;
    }

    #[cold]
    #[inline(never)]
    fn try_bailout_incompressible(
        &mut self,
        flush_all: bool,
        max_uncomp: usize,
        uncomp: &mut usize,
    ) -> bool {
        let slack = if self.options.mode == CompressionMode::Normal {
            48
        } else {
            64
        };
        if self.rc.approx_out_size() <= *uncomp + slack {
            return false;
        }
        let max_chunk_uncomp = 65_536usize.min(max_uncomp);
        while *uncomp < max_chunk_uncomp {
            let avail = if flush_all {
                self.mf.available()
            } else {
                self.mf.available().saturating_sub(LOOKAHEAD_RESERVE)
            };
            let want = (max_chunk_uncomp - *uncomp).min(avail).min(1024);
            if want == 0 || (!flush_all && avail < 1024 && *uncomp + want < max_chunk_uncomp) {
                break;
            }
            if !self.mf.looks_incompressible(want) {
                break;
            }
            self.mf.skip(want);
            self.total_pos += want as u64;
            *uncomp += want;
        }
        true
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn encode_chunk_body<M: EncodeStepMode>(
        &mut self,
        flush_all: bool,
        max_uncomp: usize,
    ) -> (usize, bool) {
        self.rc.reset();
        let min_avail = if flush_all { 1 } else { LOOKAHEAD_RESERVE };
        let mut uncomp = 0usize;
        let mut next_bailout_check = 4096usize;

        while uncomp < max_uncomp
            && self.rc.approx_out_size() < CHUNK_COMP_LIMIT
            && self.mf.available() >= min_avail
        {
            let rem = max_uncomp - uncomp;
            uncomp += M::step(self, rem);
            if uncomp >= next_bailout_check && uncomp <= 60_000 {
                next_bailout_check = (uncomp * 2).max(next_bailout_check + 4096);
                if self.try_bailout_incompressible(flush_all, max_uncomp, &mut uncomp) {
                    return (uncomp, true);
                }
            }
            if self.options.mode == CompressionMode::Normal {
                if self.match_price_count >= 128 {
                    self.fill_distances_prices();
                }
                if self.align_price_count >= 16 {
                    self.fill_align_prices();
                }
            }
        }
        (uncomp, false)
    }

    pub(crate) fn encode_chunk_with_bailout_level(
        &mut self,
        level: tiff_simd::SimdLevel,
        flush_all: bool,
        max_uncomp: usize,
    ) -> (usize, bool) {
        if self.options.mode == CompressionMode::Fast {
            tiff_simd::dispatch_fast_ctx_with_level(
                level,
                self,
                |enc| enc.encode_chunk_body::<EncodeFastStep>(flush_all, max_uncomp),
                |enc| enc.encode_chunk_body::<EncodeFastStep>(flush_all, max_uncomp),
            )
        } else {
            tiff_simd::dispatch_fast_ctx_with_level(
                level,
                self,
                |enc| enc.encode_chunk_body::<EncodeNormalStep>(flush_all, max_uncomp),
                |enc| enc.encode_chunk_body::<EncodeNormalStep>(flush_all, max_uncomp),
            )
        }
    }

    /// Encode up to `max_uncomp` uncompressed bytes into a single LZMA2 compressed payload.
    /// Returns `(uncomp_bytes, force_uncompressed)`; finished compressed bytes can be read via `self.rc.finish()`.
    pub(crate) fn encode_chunk_with_bailout(
        &mut self,
        flush_all: bool,
        max_uncomp: usize,
    ) -> (usize, bool) {
        self.encode_chunk_with_bailout_level(tiff_simd::SimdLevel::detect(), flush_all, max_uncomp)
    }

    #[cfg(test)]
    pub(crate) fn encode_chunk(&mut self, flush_all: bool, max_uncomp: usize) -> usize {
        self.encode_chunk_with_bailout(flush_all, max_uncomp).0
    }

    #[inline(never)]
    fn emit_symbol(&mut self, back: u32, len: usize, rel_to_mf_cursor: isize) {
        if back == LITERAL_BACK {
            let cur_byte = self.mf.byte_at_rel(rel_to_mf_cursor);
            let prev_byte = if self.total_pos > 0 {
                self.mf.byte_at_rel(rel_to_mf_cursor - 1)
            } else {
                0
            };
            let match_byte = if self.total_pos > u64::from(self.rep[0]) {
                self.mf
                    .byte_at_rel(rel_to_mf_cursor - 1 - (self.rep[0] as isize))
            } else {
                0
            };
            self.encode_literal(cur_byte, prev_byte, match_byte);
        } else if back < 4 && len == 1 {
            self.encode_short_rep();
        } else if back < 4 {
            self.encode_rep(back as usize, len);
        } else {
            self.encode_match(back - 4, len);
        }
    }

    #[inline]
    const fn change_pair(small_dist: u32, big_dist: u32) -> bool {
        (big_dist >> 7) > small_dist
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn encode_fast_step_body(&mut self, max_rem: usize) -> usize {
        let mut total_step = 0usize;
        let mut have_matches = false;
        let mut match_count = 0usize;

        while total_step < max_rem && self.mf.available() > 0 {
            let rem_now = max_rem - total_step;
            let avail = self.mf.available().min(rem_now).min(K_MATCH_MAX_LEN);
            let nice = (self.options.nice_len as usize).min(avail);

            let (rep_lens, rep_max_idx) = self.mf.match_lens_rep4_at_dist_rel(
                &self.rep,
                self.total_pos,
                if have_matches { -1 } else { 0 },
                avail,
            );
            if rep_lens[rep_max_idx] >= 2 && rep_lens[rep_max_idx] >= nice {
                let len = rep_lens[rep_max_idx];
                let rel = if have_matches { -1 } else { 0 };
                self.emit_symbol(rep_max_idx as u32, len, rel);
                self.mf.skip(if have_matches { len - 1 } else { len });
                total_step += len;
                break;
            }

            if !have_matches {
                match_count = self.mf.find_matches_into(&mut self.match_buf);
            }
            Self::clamp_matches(&mut self.match_buf, &mut match_count, avail);
            let (mut main_len, main_dist) = self.match_buf[..match_count]
                .last()
                .map_or((0, 0), |m| (m.len as usize, m.dist));

            if main_len >= 2 && main_len >= nice {
                self.emit_symbol(main_dist + 4, main_len, -1);
                self.mf.skip(main_len - 1);
                total_step += main_len;
                break;
            }

            if main_len == 2 && main_dist >= 128 {
                main_len = 0;
            }

            let rep_max_len = rep_lens[rep_max_idx];
            let mut cur_len = main_len;
            let mut cur_back = main_dist + 4;
            if rep_lens[0] >= 2
                && (cur_len < 2
                    || rep_lens[0] + 1 >= cur_len
                    || (rep_lens[0] + 2 >= cur_len && main_dist >= 512)
                    || (rep_lens[0] + 3 >= cur_len && main_dist >= 32768))
            {
                cur_len = rep_lens[0];
                cur_back = 0;
            } else if rep_max_len >= 2
                && (cur_len < 2
                    || rep_max_len + 1 >= cur_len
                    || (rep_max_len + 2 >= cur_len && main_dist >= 512)
                    || (rep_max_len + 3 >= cur_len && main_dist >= 32768))
            {
                cur_len = rep_max_len;
                cur_back = rep_max_idx as u32;
            }

            if cur_len < 2 {
                if rep_lens[0] >= 1 {
                    self.emit_symbol(0, 1, -1);
                } else {
                    self.emit_symbol(LITERAL_BACK, 1, -1);
                }
                total_step += 1;
                break;
            }

            let next_avail = self.mf.available().min(rem_now - 1).min(K_MATCH_MAX_LEN);
            if cur_back >= 4
                && next_avail >= 2
                && cur_len < nice
                && total_step < 1024
                && self.rc.approx_out_size() < CHUNK_COMP_LIMIT
            {
                let (next_reps, next_rep_idx) =
                    self.mf
                        .match_lens_rep4_at_dist(&self.rep, self.total_pos + 1, next_avail);
                let next_rep_max = next_reps[next_rep_idx];
                if next_rep_max >= 2
                    && (next_rep_max + 1 >= cur_len
                        || (next_rep_max + 2 >= cur_len && main_dist >= 512)
                        || (next_rep_max + 3 >= cur_len && main_dist >= 32768))
                {
                    if rep_lens[0] >= 1 {
                        self.emit_symbol(0, 1, -1);
                    } else {
                        self.emit_symbol(LITERAL_BACK, 1, -1);
                    }
                    total_step += 1;
                    have_matches = false;
                    continue;
                }

                match_count = self.mf.find_matches_into(&mut self.match_buf);
                Self::clamp_matches(&mut self.match_buf, &mut match_count, next_avail);
                let (next_len, next_dist) = self.match_buf[..match_count]
                    .last()
                    .map_or((0, 0), |m| (m.len as usize, m.dist));

                let valid_next = next_len >= 2 && !(next_len == 2 && next_dist >= 128);
                let defer_to_match = valid_next
                    && (next_len >= cur_len + 2
                        || (next_len == cur_len + 1 && !Self::change_pair(main_dist, next_dist))
                        || (next_len == cur_len && Self::change_pair(next_dist, main_dist))
                        || (next_len + 1 >= cur_len
                            && cur_len >= 3
                            && Self::change_pair(next_dist, main_dist)));

                if defer_to_match {
                    if rep_lens[0] >= 1 {
                        self.emit_symbol(0, 1, -2);
                    } else {
                        self.emit_symbol(LITERAL_BACK, 1, -2);
                    }
                    total_step += 1;
                    have_matches = true;
                    continue;
                }

                self.emit_symbol(cur_back, cur_len, -2);
                self.mf.skip(cur_len - 2);
                total_step += cur_len;
                break;
            }

            self.emit_symbol(cur_back, cur_len, -1);
            self.mf.skip(cur_len - 1);
            total_step += cur_len;
            break;
        }

        total_step
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn match_dist_price(
        distances_prices: &[[u32; K_NUM_FULL_DISTANCES]; K_NUM_LEN_TO_POS_STATES],
        pos_slot_prices: &[[u32; 64]; K_NUM_LEN_TO_POS_STATES],
        align_prices: &[u32; 16],
        len: usize,
        dist: u32,
    ) -> u32 {
        let ls = (len - 2).min(3);
        if dist < K_NUM_FULL_DISTANCES as u32 {
            distances_prices[ls][dist as usize]
        } else {
            let pslot = (get_pos_slot(dist) as usize).min(63);
            pos_slot_prices[ls][pslot] + align_prices[(dist & 0xF) as usize]
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[allow(clippy::too_many_arguments)]
    fn relax_matches_slice(
        matches: &[Match],
        opt: &mut [Optimal; K_NUM_OPTS],
        distances_prices: &[[u32; K_NUM_FULL_DISTANCES]; K_NUM_LEN_TO_POS_STATES],
        pos_slot_prices: &[[u32; 64]; K_NUM_LEN_TO_POS_STATES],
        align_prices: &[u32; 16],
        match_len_prices: &LenPriceTable,
        start_pos: usize,
        base_match_price: u32,
        pos_state: usize,
    ) {
        let mut l = 2usize;
        let mlp = &match_len_prices.prices[pos_state & (K_NUM_POS_STATES_MAX - 1)];
        for m in matches {
            let m_len = (m.len as usize).min(K_MATCH_MAX_LEN);
            let dist = m.dist;
            let (du_or_pslot, align, near) = if dist < K_NUM_FULL_DISTANCES as u32 {
                (dist as usize, 0u32, true)
            } else {
                (
                    (get_pos_slot(dist) as usize).min(63),
                    align_prices[(dist & 0xF) as usize],
                    false,
                )
            };
            while l <= m_len && l < 5 {
                let ls = l - 2;
                let d_price = if near {
                    distances_prices[ls][du_or_pslot]
                } else {
                    pos_slot_prices[ls][du_or_pslot] + align
                };
                let p = base_match_price + d_price + mlp[l - K_MATCH_MIN_LEN];
                let slot = &mut opt[(start_pos + l) & (K_NUM_OPTS - 1)];
                if p < slot.price {
                    slot.price = p;
                    slot.set_pos_prev_and_flags(start_pos as u16, false, false);
                    slot.back_prev = dist + 4;
                }
                l += 1;
            }
            if l <= m_len {
                let d_price = if near {
                    distances_prices[3][du_or_pslot]
                } else {
                    pos_slot_prices[3][du_or_pslot] + align
                };
                let base_d = base_match_price + d_price;
                while l <= m_len {
                    let p = base_d + mlp[l - K_MATCH_MIN_LEN];
                    let slot = &mut opt[(start_pos + l) & (K_NUM_OPTS - 1)];
                    if p < slot.price {
                        slot.price = p;
                        slot.set_pos_prev_and_flags(start_pos as u16, false, false);
                        slot.back_prev = dist + 4;
                    }
                    l += 1;
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn relax_post_lit_rep0(
        mf: &MatchFinder,
        probs: &LzmaProbs,
        props: LzmaProperties,
        distances_prices: &[[u32; K_NUM_FULL_DISTANCES]; K_NUM_LEN_TO_POS_STATES],
        pos_slot_prices: &[[u32; 64]; K_NUM_LEN_TO_POS_STATES],
        align_prices: &[u32; 16],
        rep_len_prices: &LenPriceTable,
        total_pos: u64,
        opt: &mut [Optimal; K_NUM_OPTS],
        len_end: &mut usize,
        cur: usize,
        pb_mask: usize,
        len_test: usize,
        dist: u32,
        back_prev_2: u32,
        cur_or_base_price: u32,
        defer_match_dist: bool,
        state_after: usize,
        rel_2: isize,
        len_test_2: usize,
    ) {
        let start_2 = cur + len_test + 1;
        debug_assert!(len_test_2 >= 2);
        let cur_and_len_price = if defer_match_dist {
            cur_or_base_price
                + Self::match_dist_price(
                    distances_prices,
                    pos_slot_prices,
                    align_prices,
                    len_test,
                    dist,
                )
        } else {
            cur_or_base_price
        };
        let lit_abs = total_pos + (start_2 - 1) as u64;
        let lit_ps = (lit_abs as usize) & pb_mask & 3;
        let lit_s_idx = (state_after << 4) + lit_ps;
        let (c_byte, p_byte, mb_byte) = mf.step_lit_bytes(rel_2 - 1, dist);
        let price_after_lit = cur_and_len_price
            + bit_price0_fast(probs.is_match[lit_s_idx])
            + Self::get_lit_price(probs, props, lit_abs, p_byte, state_after, c_byte, mb_byte);
        let next_state = LITERAL_NEXT_STATE_16[state_after].min(11);
        let ps_2 = ((lit_abs + 1) as usize) & pb_mask & 3;
        let s_idx_2 = (next_state << 4) + ps_2;
        let rep0_price = bit_price1_fast(probs.is_match[s_idx_2])
            + bit_price1_fast(probs.is_rep[next_state])
            + Self::get_pure_rep_price(probs, 0, next_state, ps_2)
            + rep_len_prices.prices[ps_2][(len_test_2 - K_MATCH_MIN_LEN).min(271)];
        let total_price = price_after_lit + rep0_price;
        let end_pos = start_2 + len_test_2;
        while *len_end < end_pos {
            *len_end += 1;
            opt[*len_end & (K_NUM_OPTS - 1)].price = K_INFINITY_PRICE;
        }
        let slot = &mut opt[end_pos & (K_NUM_OPTS - 1)];
        if total_price < slot.price {
            slot.price = total_price;
            slot.set_pos_prev_and_flags(start_2 as u16, true, true);
            slot.back_prev = 0;
            slot.set_pos_prev_2(cur as u16);
            slot.back_prev_2 = back_prev_2;
        }
    }

    #[inline(never)]
    fn finish_opt_chain(&mut self, len_end: usize, mf_advanced: usize) -> usize {
        // Backtrack from `len_end` to `0`, building forward chain in `(pos_prev, back_prev)`.
        {
            let opt: &mut [Optimal; K_NUM_OPTS] =
                (&mut self.opt[..K_NUM_OPTS]).try_into().expect("opt table");
            let mut pos = len_end;
            let mut next_pos = len_end as u16;
            let mut next_back = 0u32;
            while pos > 0 {
                let p_opt = opt[pos & (K_NUM_OPTS - 1)];
                let p_prev = p_opt.pos_prev();
                let b_prev = p_opt.back_prev;
                let is_c1 = p_opt.prev_1_is_char();
                opt[pos & (K_NUM_OPTS - 1)].set_pos_prev(next_pos);
                opt[pos & (K_NUM_OPTS - 1)].back_prev = next_back;
                if is_c1 {
                    let j = p_prev - 1;
                    if p_opt.prev_2() {
                        let prev2_mut = &mut opt[j & (K_NUM_OPTS - 1)];
                        prev2_mut.set_pos_prev(p_opt.pos_prev_2() as u16);
                        prev2_mut.back_prev = p_opt.back_prev_2;
                        prev2_mut.set_prev_1_is_char(false);
                    }
                    let prev_mut = &mut opt[p_prev & (K_NUM_OPTS - 1)];
                    prev_mut.set_pos_prev(j as u16);
                    prev_mut.back_prev = LITERAL_BACK;
                    prev_mut.set_prev_1_is_char(false);
                }
                next_pos = pos as u16;
                next_back = b_prev;
                pos = p_prev;
            }
            opt[0].set_pos_prev(next_pos);
            opt[0].back_prev = next_back;
        }

        // Emit symbols forward from `0` to `len_end`.
        let mut p = 0usize;
        while p < len_end {
            let op = self.opt[p & (K_NUM_OPTS - 1)];
            let nxt = op.pos_prev();
            let back = op.back_prev;
            let len = nxt.saturating_sub(p);
            let rel = (p as isize) - (mf_advanced as isize);
            self.emit_symbol(back, len, rel);
            p = nxt;
        }

        if len_end > mf_advanced {
            self.mf.skip(len_end - mf_advanced);
        }
        len_end
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn eval_cur_prices(&self) -> (usize, usize, u32, u32, u32) {
        let pos_state = (self.total_pos as usize) & ((1usize << self.options.props.pb) - 1);
        let cur_byte = self.mf.byte_at_rel(-1);
        let prev_byte = self.mf.byte_at_rel(-2);
        let match_byte = self.mf.byte_at_rel(-2 - (self.rep[0] as isize));

        let cur_state0 = self.state.min(11);
        let state_idx = (cur_state0 << 4) + (pos_state & 3);
        let match_price = bit_price1_fast(self.probs.is_match[state_idx]);
        let rep_match_price = match_price + bit_price1_fast(self.probs.is_rep[cur_state0]);
        let lit_price = bit_price0_fast(self.probs.is_match[state_idx])
            + Self::get_lit_price(
                &self.probs,
                self.options.props,
                self.total_pos,
                prev_byte,
                cur_state0,
                cur_byte,
                match_byte,
            );
        (
            pos_state,
            cur_state0,
            match_price,
            rep_match_price,
            lit_price,
        )
    }

    #[inline(never)]
    fn encode_normal_step_body(&mut self, max_rem: usize) -> usize {
        let avail_total = self.mf.available().min(max_rem);
        let limit0 = avail_total.min(K_MATCH_MAX_LEN);
        let nice = (self.options.nice_len as usize).min(limit0);

        let (rep_lens, rep_max_idx) =
            self.mf
                .match_lens_rep4_at_dist(&self.rep, self.total_pos, limit0);
        if rep_lens[rep_max_idx] >= 2 && rep_lens[rep_max_idx] >= nice {
            let len = rep_lens[rep_max_idx];
            self.emit_symbol(rep_max_idx as u32, len, 0);
            self.mf.skip(len);
            return len;
        }

        let is_bt4 = self.options.mf == MatchFinderKind::Bt4;
        let mut match_count = if is_bt4 {
            self.mf.find_matches_bt4(&mut self.match_buf)
        } else {
            self.mf.find_matches_non_bt4(&mut self.match_buf)
        };
        let mut mf_advanced = 1usize;
        Self::clamp_matches(&mut self.match_buf, &mut match_count, limit0);
        let (main_len, main_dist) = self.match_buf[..match_count]
            .last()
            .map_or((0, 0), |m| (m.len as usize, m.dist));
        if main_len >= 2 && main_len >= nice {
            self.emit_symbol(main_dist + 4, main_len, -1);
            self.mf.skip(main_len - 1);
            return main_len;
        }

        if main_len < 2 && rep_lens[rep_max_idx] < 2 {
            let mut back = LITERAL_BACK;
            if rep_lens[0] >= 1 {
                let (pos_state, cur_state0, _, rep_match_price, lit_price) = self.eval_cur_prices();
                let short_rep_price = rep_match_price
                    + Self::get_rep_len1_price(&self.probs, cur_state0, pos_state & 3);
                if short_rep_price < lit_price {
                    back = 0;
                }
            }
            self.emit_symbol(back, 1, -1);
            return 1;
        }

        let (pos_state, cur_state0, match_price, rep_match_price, lit_price) =
            self.eval_cur_prices();

        let len_end = {
            let opt: &mut [Optimal; K_NUM_OPTS] =
                (&mut self.opt[..K_NUM_OPTS]).try_into().expect("opt table");

            let mut len_end = main_len.max(rep_lens[rep_max_idx]);
            for slot in &mut opt[1..=len_end] {
                slot.price = K_INFINITY_PRICE;
            }

            let opt1 = &mut opt[1];
            opt1.price = lit_price;
            opt1.set_pos_prev_and_flags(0, false, false);
            opt1.back_prev = LITERAL_BACK;

            // 1-byte short rep at 0 -> 1
            if rep_lens[0] >= 1 {
                let short_rep_price = rep_match_price
                    + Self::get_rep_len1_price(&self.probs, cur_state0, pos_state & 3);
                let opt1 = &mut opt[1];
                if short_rep_price < opt1.price {
                    opt1.price = short_rep_price;
                    opt1.set_pos_prev_and_flags(0, false, false);
                    opt1.back_prev = 0;
                }
            }

            // Reps of len >= 2 at 0
            let rlp0 = &self.rep_len_prices.prices[pos_state & (K_NUM_POS_STATES_MAX - 1)];
            for (i, &rlen) in rep_lens.iter().enumerate() {
                if rlen < 2 {
                    continue;
                }
                let pure_price = rep_match_price
                    + Self::get_pure_rep_price(&self.probs, i & 3, cur_state0, pos_state & 3);
                for l in 2..=rlen {
                    let p = pure_price + rlp0[(l - K_MATCH_MIN_LEN).min(271)];
                    let slot = &mut opt[l & (K_NUM_OPTS - 1)];
                    if p < slot.price {
                        slot.price = p;
                        slot.set_pos_prev_and_flags(0, false, false);
                        slot.back_prev = i as u32;
                    }
                }
            }

            // Matches of len >= 2 at 0
            let normal_match_price = match_price + bit_price0_fast(self.probs.is_rep[cur_state0]);
            Self::relax_matches_slice(
                &self.match_buf[..match_count],
                opt,
                &self.distances_prices,
                &self.pos_slot_prices,
                &self.align_prices,
                &self.match_len_prices,
                0,
                normal_match_price,
                pos_state,
            );

            let opt0 = &mut opt[0];
            opt0.price = 0;
            opt0.set_state(cur_state0 as u8);
            opt0.backs = self.rep;

            let approx = self.rc.approx_out_size();
            let budget = 56_000usize.saturating_sub(approx);
            let max_cur = (K_NUM_OPTS - K_MATCH_MAX_LEN - 2).min(budget / 14);
            let mut cur = 0usize;
            let pb_mask = (1usize << self.options.props.pb) - 1;

            loop {
                cur += 1;
                let cur_opt_price = opt[cur & (K_NUM_OPTS - 1)].price;
                if cur >= len_end
                    || cur >= max_cur
                    || (cur >= 16 && approx + ((cur_opt_price >> 9) as usize) >= 54_000)
                {
                    break;
                }
                let cur_rem = (avail_total - cur).min(K_MATCH_MAX_LEN);
                let cur_nice = (self.options.nice_len as usize).min(cur_rem);

                // Compute exact state & backs arriving at `cur`.
                let (cur_state_raw, cur_backs) = Self::compute_opt_state(opt, cur);
                let cur_state = cur_state_raw.min(11);
                let cur_opt = &mut opt[cur & (K_NUM_OPTS - 1)];
                cur_opt.set_state(cur_state as u8);
                cur_opt.backs = cur_backs;
                let cur_price = cur_opt.price;

                match_count = if is_bt4 {
                    self.mf.find_matches_bt4(&mut self.match_buf)
                } else {
                    self.mf.find_matches_non_bt4(&mut self.match_buf)
                };
                mf_advanced += 1;
                Self::clamp_matches(&mut self.match_buf, &mut match_count, cur_rem);
                let m_max_len = self.match_buf[..match_count]
                    .last()
                    .map_or(0, |m| m.len as usize);

                let abs_pos = self.total_pos + cur as u64;
                let ps = (abs_pos as usize) & pb_mask & 3;

                let rel = -(mf_advanced as isize) + (cur as isize);
                let (c_byte, p_byte, mb_byte) = self.mf.step_lit_bytes(rel, cur_backs[0]);

                let s_idx = (cur_state << 4) + ps;
                let cur_is_match = bit_price1_fast(self.probs.is_match[s_idx]);
                let cur_rep_price = cur_is_match + bit_price1_fast(self.probs.is_rep[cur_state]);
                let cur_normal_match_price =
                    cur_is_match + bit_price0_fast(self.probs.is_rep[cur_state]);

                let next_lit_price = cur_price
                    + bit_price0_fast(self.probs.is_match[s_idx])
                    + Self::get_lit_price(
                        &self.probs,
                        self.options.props,
                        abs_pos,
                        p_byte,
                        cur_state,
                        c_byte,
                        mb_byte,
                    );

                let mut next_is_char = false;
                let opt_next = &mut opt[(cur + 1) & (K_NUM_OPTS - 1)];
                if next_lit_price < opt_next.price {
                    opt_next.price = next_lit_price;
                    opt_next.set_pos_prev_and_flags(cur as u16, false, false);
                    opt_next.back_prev = LITERAL_BACK;
                    next_is_char = true;
                }

                if c_byte == mb_byte {
                    let short_price = cur_price
                        + cur_rep_price
                        + Self::get_rep_len1_price(&self.probs, cur_state, ps);
                    let opt_next = &mut opt[(cur + 1) & (K_NUM_OPTS - 1)];
                    if short_price < opt_next.price {
                        opt_next.price = short_price;
                        opt_next.set_pos_prev_and_flags(cur as u16, false, false);
                        opt_next.back_prev = 0;
                        next_is_char = true;
                    }
                }

                if next_is_char && cur_rem >= 2 {
                    // Check `cur -> cur+1 (lit) -> cur+2 (shortrep)`
                    let next_byte = self.mf.byte_at_rel(rel + 1);
                    let next_match_byte = self.mf.byte_at_rel(rel - (cur_backs[0] as isize));
                    if next_byte == next_match_byte {
                        let next_state = LITERAL_NEXT_STATE_16[cur_state].min(11);
                        let next_ps = ((abs_pos + 1) as usize) & pb_mask & 3;
                        let next_s_idx = (next_state << 4) + next_ps;
                        let lit_short_price = next_lit_price
                            + bit_price1_fast(self.probs.is_match[next_s_idx])
                            + bit_price1_fast(self.probs.is_rep[next_state])
                            + Self::get_rep_len1_price(&self.probs, next_state, next_ps);
                        if len_end < cur + 2 {
                            len_end = cur + 2;
                            opt[len_end & (K_NUM_OPTS - 1)].price = K_INFINITY_PRICE;
                        }
                        let slot2 = &mut opt[(cur + 2) & (K_NUM_OPTS - 1)];
                        if lit_short_price < slot2.price {
                            slot2.price = lit_short_price;
                            slot2.set_pos_prev_and_flags((cur + 1) as u16, true, false);
                            slot2.back_prev = 0;
                        }
                    }
                }

                let cur_opt_cap = (K_NUM_OPTS - 1 - cur).min(avail_total - cur);
                let mut max_rep_at_cur = 0usize;
                let rlp = &self.rep_len_prices.prices[ps];
                let rep_lens_cur = self.mf.match_lens_rep4_at_rel(&cur_backs, rel, cur_rem);
                let rep_after_state = if cur_state < 7 { 8 } else { 11 };
                for (i, &rlen) in rep_lens_cur.iter().enumerate() {
                    if rlen < 2 {
                        continue;
                    }
                    max_rep_at_cur = max_rep_at_cur.max(rlen);
                    let end_pos = cur + rlen;
                    while len_end < end_pos {
                        len_end += 1;
                        opt[len_end & (K_NUM_OPTS - 1)].price = K_INFINITY_PRICE;
                    }
                    let pure_price =
                        cur_rep_price + Self::get_pure_rep_price(&self.probs, i & 3, cur_state, ps);
                    let rlen = rlen.min(K_MATCH_MAX_LEN);
                    for l in 2..=rlen {
                        let p = cur_price + pure_price + rlp[l - K_MATCH_MIN_LEN];
                        let slot = &mut opt[(cur + l) & (K_NUM_OPTS - 1)];
                        if p < slot.price {
                            slot.price = p;
                            slot.set_pos_prev_and_flags(cur as u16, false, false);
                            slot.back_prev = i as u32;
                        }
                    }
                    if ((i == 0 && rlen >= 5) || cur_backs[i] < 4) && cur_opt_cap >= rlen + 3 {
                        let max_2 = (cur_opt_cap - (rlen + 1)).min(self.options.nice_len as usize);
                        let rel_2 = -(mf_advanced as isize) + ((cur + rlen + 1) as isize);
                        let len_test_2 = self.mf.match_len_at_rel(cur_backs[i], rel_2, max_2);
                        if len_test_2 >= 2 {
                            let full_rep_price =
                                cur_price + pure_price + rlp[(rlen - K_MATCH_MIN_LEN).min(271)];
                            Self::relax_post_lit_rep0(
                                &self.mf,
                                &self.probs,
                                self.options.props,
                                &self.distances_prices,
                                &self.pos_slot_prices,
                                &self.align_prices,
                                &self.rep_len_prices,
                                self.total_pos,
                                opt,
                                &mut len_end,
                                cur,
                                pb_mask,
                                rlen,
                                cur_backs[i],
                                i as u32,
                                full_rep_price,
                                false,
                                rep_after_state,
                                rel_2,
                                len_test_2,
                            );
                        }
                    }
                }

                if m_max_len >= 2 {
                    let end_pos = cur + m_max_len;
                    while len_end < end_pos {
                        len_end += 1;
                        opt[len_end & (K_NUM_OPTS - 1)].price = K_INFINITY_PRICE;
                    }
                    let base_match = cur_price + cur_normal_match_price;
                    Self::relax_matches_slice(
                        &self.match_buf[..match_count],
                        opt,
                        &self.distances_prices,
                        &self.pos_slot_prices,
                        &self.align_prices,
                        &self.match_len_prices,
                        cur,
                        base_match,
                        ps,
                    );
                    let match_after_state = if cur_state < 7 { 7 } else { 10 };
                    let mlp = &self.match_len_prices.prices[ps & (K_NUM_POS_STATES_MAX - 1)];
                    for m in &self.match_buf[..match_count] {
                        let m_len = m.len as usize;
                        if m.dist >= 8192
                            || (m.dist >= 4 && (m_len != m_max_len || m_len < 6))
                            || m_len < 2
                            || cur_opt_cap < m_len + 3
                        {
                            continue;
                        }
                        let max_2 = (cur_opt_cap - (m_len + 1)).min(self.options.nice_len as usize);
                        let rel_2 = -(mf_advanced as isize) + ((cur + m_len + 1) as isize);
                        let len_test_2 = self.mf.match_len_at_rel(m.dist, rel_2, max_2);
                        if len_test_2 < 2 {
                            continue;
                        }
                        Self::relax_post_lit_rep0(
                            &self.mf,
                            &self.probs,
                            self.options.props,
                            &self.distances_prices,
                            &self.pos_slot_prices,
                            &self.align_prices,
                            &self.rep_len_prices,
                            self.total_pos,
                            opt,
                            &mut len_end,
                            cur,
                            pb_mask,
                            m_len,
                            m.dist,
                            m.dist + 4,
                            base_match + mlp[(m_len - K_MATCH_MIN_LEN).min(271)],
                            true,
                            match_after_state,
                            rel_2,
                            len_test_2,
                        );
                    }
                }

                if m_max_len >= cur_nice || max_rep_at_cur >= cur_nice {
                    break;
                }
            }
            len_end
        };

        self.finish_opt_chain(len_end, mf_advanced)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn advance_opt_back(state: &mut usize, backs: &mut [u32; 4], back: u32, len: usize) {
        if back == LITERAL_BACK {
            *state = LITERAL_NEXT_STATE_16[*state & 15];
        } else if back < 4 {
            if back == 0 && len == 1 {
                *state = if *state < 7 { 9 } else { 11 };
            } else {
                let d = backs[back as usize];
                match back {
                    0 => {}
                    1 => {
                        backs[1] = backs[0];
                    }
                    2 => {
                        backs[2] = backs[1];
                        backs[1] = backs[0];
                    }
                    _ => {
                        backs[3] = backs[2];
                        backs[2] = backs[1];
                        backs[1] = backs[0];
                    }
                }
                backs[0] = d;
                *state = if *state < 7 { 8 } else { 11 };
            }
        } else {
            backs[3] = backs[2];
            backs[2] = backs[1];
            backs[1] = backs[0];
            backs[0] = back - 4;
            *state = if *state < 7 { 7 } else { 10 };
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn compute_opt_state(opt: &[Optimal; K_NUM_OPTS], cur: usize) -> (usize, [u32; 4]) {
        let opt_cur = opt[cur & (K_NUM_OPTS - 1)];
        let p = opt_cur.pos_prev();
        let back = opt_cur.back_prev;
        let len = cur.saturating_sub(p);
        let mut state: usize;
        let mut backs: [u32; 4];

        if opt_cur.prev_1_is_char() {
            if opt_cur.prev_2() {
                let o = &opt[opt_cur.pos_prev_2() & (K_NUM_OPTS - 1)];
                state = o.state();
                backs = o.backs;
                Self::advance_opt_back(&mut state, &mut backs, opt_cur.back_prev_2, 2);
            } else {
                let p_prev = p.saturating_sub(1);
                let o = &opt[p_prev & (K_NUM_OPTS - 1)];
                state = o.state();
                backs = o.backs;
            }
            state = LITERAL_NEXT_STATE_16[state & 15];
        } else {
            let o = &opt[p & (K_NUM_OPTS - 1)];
            state = o.state();
            backs = o.backs;
        }

        Self::advance_opt_back(&mut state, &mut backs, back, len);
        (state.min(11), backs)
    }

    #[inline]
    fn clamp_matches(matches: &mut [Match], count: &mut usize, limit: usize) {
        let max_n = matches.len();
        while let Some(last) = matches[..(*count).min(max_n)].last_mut() {
            if (last.len as usize) > limit {
                last.len = limit as u32;
                if (last.len as usize) < K_MATCH_MIN_LEN {
                    *count -= 1;
                    continue;
                }
            }
            break;
        }
    }
}

trait FastCircMode {
    const IS_LINEAR: bool;
    fn valid_entry(dict_cap: usize, end: usize, pos_bias: usize) -> bool;
    fn win_work(out: &mut [u8], end: usize, dict_cap: usize) -> Option<&mut [u8]>;
    fn win_work_impl(dict_buf: &mut [u8], need: usize) -> Option<&mut [u8]>;
    fn read_hist_byte(work: &[u8], dcap: usize, dict_pos: usize, back: usize) -> Option<u8>;
    fn max_new_dist(dict_pos: usize, dcap: usize) -> usize;
    fn copy_match_win(
        work: &mut [u8],
        dcap: usize,
        dict_pos: usize,
        back: usize,
        len: usize,
    ) -> bool;
    #[allow(clippy::too_many_arguments)]
    fn call_win(
        level: tiff_simd::SimdLevel,
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32);
    #[allow(clippy::too_many_arguments)]
    fn call_tail(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        src: &[u8],
        in_idx: usize,
        dict_pos: usize,
        dict_limit: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32);
}

struct FastLinear;
struct FastCircular;

impl FastCircMode for FastLinear {
    const IS_LINEAR: bool = true;
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn valid_entry(dict_cap: usize, end: usize, _pos_bias: usize) -> bool {
        dict_cap > 0 && end > K_MATCH_MAX_LEN + 17
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn win_work(out: &mut [u8], end: usize, _dict_cap: usize) -> Option<&mut [u8]> {
        out.get_mut(..end)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn win_work_impl(dict_buf: &mut [u8], need: usize) -> Option<&mut [u8]> {
        dict_buf.get_mut(..need)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read_hist_byte(work: &[u8], _dcap: usize, dict_pos: usize, back: usize) -> Option<u8> {
        work.get(dict_pos.wrapping_sub(back)).copied()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_new_dist(dict_pos: usize, dcap: usize) -> usize {
        dict_pos.min(dcap)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match_win(
        work: &mut [u8],
        _dcap: usize,
        dict_pos: usize,
        back: usize,
        len: usize,
    ) -> bool {
        if back > dict_pos {
            return false;
        }
        Lzma1DecoderCore::copy_match_lim(work, dict_pos, back, len);
        true
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_win(
        level: tiff_simd::SimdLevel,
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        Lzma1DecoderCore::decode_fast_win_nowrap_with_level(
            level, core, dict_buf, win, dict_pos, range, code,
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_tail(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        src: &[u8],
        in_idx: usize,
        dict_pos: usize,
        dict_limit: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        Lzma1DecoderCore::decode_fast_tail::<Self>(
            core, dict_buf, src, in_idx, dict_pos, dict_limit, range, code,
        )
    }
}

impl FastCircMode for FastCircular {
    const IS_LINEAR: bool = false;
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn valid_entry(dict_cap: usize, end: usize, pos_bias: usize) -> bool {
        dict_cap > 0 && end > K_MATCH_MAX_LEN + 17 && pos_bias.trailing_zeros() >= 2
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn win_work(out: &mut [u8], _end: usize, dict_cap: usize) -> Option<&mut [u8]> {
        out.get_mut(..dict_cap)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn win_work_impl(dict_buf: &mut [u8], _need: usize) -> Option<&mut [u8]> {
        Some(dict_buf)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read_hist_byte(work: &[u8], dcap: usize, dict_pos: usize, back: usize) -> Option<u8> {
        let idx = if back <= dict_pos {
            dict_pos - back
        } else {
            dcap.wrapping_add(dict_pos).wrapping_sub(back)
        };
        work.get(idx).copied()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn max_new_dist(_dict_pos: usize, dcap: usize) -> usize {
        dcap
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match_win(
        work: &mut [u8],
        dcap: usize,
        dict_pos: usize,
        back: usize,
        len: usize,
    ) -> bool {
        let dist = back - 1;
        if dist >= dcap {
            return false;
        }
        if back > dict_pos {
            Lzma1DecoderCore::copy_circular_slow(work, dcap, dict_pos, back, len);
        } else {
            Lzma1DecoderCore::copy_match_exact(work, dict_pos, back, len);
        }
        true
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_win(
        level: tiff_simd::SimdLevel,
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        win: &[u8; 4096],
        dict_pos: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        Lzma1DecoderCore::decode_fast_win_wrap_with_level(
            level, core, dict_buf, win, dict_pos, range, code,
        )
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_tail(
        core: &mut LzmaDecCoreProbs,
        dict_buf: &mut [u8],
        src: &[u8],
        in_idx: usize,
        dict_pos: usize,
        dict_limit: usize,
        range: u32,
        code: u32,
    ) -> (usize, usize, u32, u32) {
        Lzma1DecoderCore::decode_fast_tail::<Self>(
            core, dict_buf, src, in_idx, dict_pos, dict_limit, range, code,
        )
    }
}

trait EncodeStepMode {
    fn step(enc: &mut Lzma1EncoderCore, rem: usize) -> usize;
}

struct EncodeFastStep;
struct EncodeNormalStep;

impl EncodeStepMode for EncodeFastStep {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn step(enc: &mut Lzma1EncoderCore, rem: usize) -> usize {
        enc.encode_fast_step_body(rem)
    }
}

impl EncodeStepMode for EncodeNormalStep {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn step(enc: &mut Lzma1EncoderCore, rem: usize) -> usize {
        enc.encode_normal_step_body(rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamp_matches_at_single_byte_chunk_boundary() {
        let payload = b"ABCDABCDABCDABCD";
        for (mf, mode) in [
            (MatchFinderKind::Hc4, CompressionMode::Fast),
            (MatchFinderKind::Bt4, CompressionMode::Normal),
        ] {
            let opts = LzmaOptions {
                dict_size: 4096,
                props: LzmaProperties::new(3, 0, 2).unwrap(),
                mode,
                nice_len: 32,
                mf,
                depth: 8,
            };
            let mut enc = Lzma1EncoderCore::new(opts);
            let fed = enc.mf.feed(payload);
            assert_eq!(fed, payload.len());
            assert_eq!(enc.encode_chunk(true, 4), 4);
            assert_eq!(enc.encode_chunk(true, 1), 1);
            let _ = enc.rc.finish();
        }
    }

    #[test]
    fn test_encode_fast_step_skips_lookahead_past_comp_limit() {
        let mut enc = Lzma1EncoderCore::new(LzmaOptions::from_preset(1).unwrap());
        let payload = b"ABCDEFGH_GAP_ABCDEFGH_TAIL";
        assert_eq!(enc.mf.feed(payload), payload.len());
        for _ in 0..13 {
            assert_eq!(enc.encode_fast_step_body(1), 1);
        }
        for i in 0..450_000u32 {
            let mut prob = 1024u16;
            enc.rc.encode_bit(&mut prob, i & 1);
        }
        assert_eq!(enc.encode_fast_step_body(13), 9);
        let _ = enc.rc.finish();
        let _ = LzmaDecProbs::new(LzmaProperties::new(2, 2, 0).unwrap());
    }

    #[test]
    fn test_scalar_simd_level_decode_encode_and_tail() {
        let mut payload = Vec::with_capacity(32_768);
        let mut rng = 0x1357_2468_ABCD_EF01u64;
        for blk in 0..800 {
            if blk % 5 == 0 {
                payload.extend_from_slice(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345");
            } else if blk % 7 == 0 {
                payload.extend_from_slice(&[b'Q'; 24]);
            } else {
                for _ in 0..24 {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    payload.push(((rng >> 32) as u8) & 0x7F);
                }
            }
        }
        for (preset, mode) in [
            (1u32, CompressionMode::Fast),
            (6u32, CompressionMode::Normal),
        ] {
            let mut opts = LzmaOptions::from_preset(preset).unwrap();
            opts.dict_size = 65_536;
            assert_eq!(opts.mode, mode);
            let mut enc = Lzma1EncoderCore::new(opts);
            assert_eq!(enc.mf.feed(&payload), payload.len());
            let (u_sc, b_sc) = enc.encode_chunk_with_bailout_level(
                tiff_simd::SimdLevel::Scalar,
                true,
                payload.len(),
            );
            assert_eq!(u_sc, payload.len());
            assert!(!b_sc);
            let comp = enc.rc.finish().to_vec();
            assert!(comp.len() > 4096 + 64, "need >4096B comp to exercise tail");

            let mut core = Lzma1DecoderCore::new(opts.dict_size);
            core.reset_state(None);
            core.dict.ensure_chunk_cap(payload.len() + 64);
            core.rc
                .init_from_bytes([comp[0], comp[1], comp[2], comp[3], comp[4]])
                .unwrap();
            let mut rc_pos = 5usize;
            let sym0 = core
                .decode_symbol(&comp, &mut rc_pos, payload.len())
                .unwrap();
            assert!(sym0 >= 1);

            let end_limit = payload.len() + 17;
            core.dict.buf.resize(end_limit, 0);
            let mut fast_st = FastState {
                probs: core
                    .probs
                    .core
                    .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
                rep: core.rep,
                state: core.state,
                range: core.rc.range,
                code: core.rc.code,
                dict_cap: core.dict.capacity,
                dict_pos: core.dict.pos,
                pos_bias: 0,
            };
            let used = Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
                tiff_simd::SimdLevel::Scalar,
                &mut fast_st,
                &comp[rc_pos..],
                &mut core.dict.buf,
                end_limit,
            );
            assert!(used > 0);
            core.dict.pos = fast_st.dict_pos;
            core.dict.advance_total_pos(fast_st.dict_pos - sym0);
            core.rc.range = fast_st.range;
            core.rc.code = fast_st.code;
            core.state = fast_st.state;
            core.rep = fast_st.rep;
            rc_pos += used;
            while core.dict.pos < payload.len() {
                let rem = payload.len() - core.dict.pos;
                core.decode_symbol(&comp, &mut rc_pos, rem).unwrap();
            }
            assert_eq!(&core.dict.buf[..payload.len()], &payload[..]);

            // Exercise circular wrap scalar closure & tail (with dict_cap smaller than payload).
            if preset == 1 {
                let mut w_core = Lzma1DecoderCore::new(4096);
                w_core.reset_state(None);
                w_core.dict.ensure_chunk_cap(4096);
                w_core
                    .rc
                    .init_from_bytes([comp[0], comp[1], comp[2], comp[3], comp[4]])
                    .unwrap();
                let mut wp = 5usize;
                let s0 = w_core.decode_symbol(&comp, &mut wp, payload.len()).unwrap();
                let mut produced = s0;
                let mut ring = vec![0u8; 4096];
                ring[0] = w_core.dict.buf[0];
                let mut w_st = FastState {
                    probs: w_core
                        .probs
                        .core
                        .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
                    rep: w_core.rep,
                    state: w_core.state,
                    range: w_core.rc.range,
                    code: w_core.rc.code,
                    dict_cap: 4096,
                    dict_pos: 1,
                    pos_bias: 0,
                };
                let wu = Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
                    tiff_simd::SimdLevel::Scalar,
                    &mut w_st,
                    &comp[wp..],
                    &mut ring,
                    4095,
                );
                produced += w_st.dict_pos - 1;
                assert!(wu > 0 && produced > 1);
            }
        }
    }

    #[test]
    fn test_dict_direct_clamp_prezero_put_uncompressed_and_fallback_short_src() {
        let d_pz = Dict::new_direct(4096, 200_000, 300_000, true);
        assert_eq!(d_pz.buf.len(), 200_000);
        let d_nopz = Dict::new_direct(4096, 200_000, 300_000, false);
        assert_eq!(d_nopz.buf.len(), 0);
        assert!(d_nopz.buf.capacity() >= 200_000);

        let mut d_clamp = Dict::new_direct(4096, 4096, 6000, false);
        d_clamp.ensure_chunk_cap(5000);
        assert_eq!(d_clamp.buf.len(), 5000);
        assert!(d_clamp.buf.capacity() >= 6000);
        d_clamp.ensure_chunk_cap(7000);
        assert_eq!(d_clamp.buf.len(), 7000);

        // Exercise slide put_uncompressed >= cap (both < end and >= end) and non-slide >= cap tail.
        let mut d_slide = Dict::new(131_072);
        let big = vec![0x5Au8; 140_000];
        d_slide.put_uncompressed(&big);
        assert_eq!(d_slide.total_pos(), 140_000);
        d_slide.put_uncompressed(&big);
        assert_eq!(d_slide.total_pos(), 280_000);

        let mut d_circ = Dict::new(4096);
        let blk = vec![0x3Cu8; 5000];
        d_circ.put_uncompressed(&blk);
        assert_eq!(d_circ.valid_history(), 4096);
        d_circ.put_uncompressed(&[0x11u8; 2500]);
        assert_eq!(d_circ.total_pos(), 7500);

        // Short input triggers decode_fast_fallback early return (src.len() < 64).
        let mut core = Lzma1DecoderCore::new(4096);
        core.reset_state(Some(LzmaProperties::new(2, 1, 1).unwrap()));
        core.dict.ensure_chunk_cap(4096);
        core.dict.put_byte(b'A');
        assert_eq!(
            core.decode_fast_fallback(&[0u8; 63], 1000, false, false)
                .unwrap(),
            (0, 0)
        );

        // Corrupt distance errors in nowrap/wrap fast inner loops & copy_match_tail_lim edges.
        let mut work = vec![0u8; 512];
        work[..40].fill(b'Y');
        work[64] = b'X';
        work[124..127].fill(b'Y');
        work[127] = b'Z';
        let (hist, dst) = work.split_at_mut(128);
        Lzma1DecoderCore::copy_match_tail_lim(hist, dst, 64, 1, 16);
        assert!(dst[..16].iter().all(|&b| b == b'X'));
        Lzma1DecoderCore::copy_match_tail_lim(hist, dst, 0, 32, 20);
        assert_eq!(&dst[..20], &[b'Y'; 20]);
        Lzma1DecoderCore::copy_match_tail_lim(hist, dst, 0, 40, 36);
        assert_eq!(&dst[..36], &[b'Y'; 36]);
        Lzma1DecoderCore::copy_match_tail_lim(hist, dst, 124, 4, 10);
        assert_eq!(&dst[..10], b"YYYZYYYZYY");

        let mut err_core = Lzma1DecoderCore::new(4096);
        err_core.reset_state(None);
        let mut ebuf = vec![0u8; 512];
        let mut est = FastState {
            probs: err_core
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: [0; 4],
            state: 0,
            range: 0xFFFF_FFFF,
            code: 0xFFFF_FFFF,
            dict_cap: 16,
            dict_pos: 1,
            pos_bias: 0,
        };
        let _ = Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
            tiff_simd::SimdLevel::Scalar,
            &mut est,
            &[0xFFu8; 64],
            &mut ebuf,
            500,
        );
        est.probs.dict_cap_fast = 16;
        let _ = Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
            tiff_simd::SimdLevel::Scalar,
            &mut est,
            &[0xFFu8; 64],
            &mut ebuf,
            500,
        );

        let mut raw_uncomp = Vec::new();
        for i in 0..3 {
            let chunk = vec![0x42u8 + i; 65_536];
            raw_uncomp.push(if i == 0 { 0x01 } else { 0x02 });
            raw_uncomp.extend_from_slice(&65_535u16.to_be_bytes());
            raw_uncomp.extend_from_slice(&chunk);
        }
        raw_uncomp.push(0x00);
        let dec_raw = crate::lzma2::decode_to_vec(
            65_536,
            &raw_uncomp,
            &crate::lzma2::Lzma2DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(dec_raw.len(), 3 * 65_536);
    }

    #[test]
    fn test_coverage_circular_slide_wrap_and_edges() {
        // 1. Trigger `decode_fast_inner<true>`, `decode_fast_tail<true>`, `copy_circular_slow`
        //    (including si >= dcap wrap), `copy_short_back`, `dec_high_only_sbb`, and `copy_wrap_match`
        //    on a real multi-wrap 16 KiB dictionary stream.
        let mut payload = Vec::with_capacity(240_000);
        let mut state: u32 = 0x1357_9BDF;
        for blk in 0..48usize {
            // Long constant run -> len >= 18 -> dec_high_only_sbb & back == 1.
            payload.extend(core::iter::repeat_n((blk as u8).wrapping_mul(17), 320));
            // Short periodic pattern -> back == 4 < len -> copy_short_back loop.
            for _ in 0..80 {
                payload.extend_from_slice(b"WXYZ");
            }
            // Cross-wrap distant repeat (~14 KiB back, wraps 16 KiB dict boundary).
            if payload.len() > 14_000 {
                let start = payload.len() - 14_000;
                payload.extend_from_within(start..start + 600);
            }
            // Pseudo-random incompressible segment to exercise literals & fallback.
            for _ in 0..3600 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                payload.push((state >> 16) as u8);
            }
        }

        let mut opts = LzmaOptions::from_preset(1).unwrap();
        opts.dict_size = 16_384;
        let enc_lzma2 = crate::lzma2::encode_to_vec(&payload, opts).unwrap();

        // One-shot decode exercises circular decode_fast_default_wrap / inner<true> / tail<true>.
        let dec1 = crate::lzma2::decode_to_vec(
            16_384,
            &enc_lzma2,
            &crate::lzma2::Lzma2DecodeOptions::unlimited(),
        )
        .unwrap();
        assert_eq!(dec1, payload);

        // Linear direct stream decode exercises decode_fast_linear & LinearHistory (back < len).
        let mut ldec = crate::lzma2::Lzma2Decoder::new(16_384).unwrap();
        let mut lout = vec![0u8; payload.len() + 4096];
        let step = ldec
            .decompress(&enc_lzma2, &mut lout, crate::StreamAction::Finish)
            .unwrap();
        assert_eq!(step.status, crate::StreamStatus::StreamEnd);
        assert_eq!(&lout[..step.produced], payload.as_slice());

        // Short periodic payload decoded in linear direct mode exercises LinearHistory::copy_match (back < len).
        let period_src = b"XY".repeat(60);
        let period_enc = crate::lzma2::encode_to_vec(&period_src, opts).unwrap();
        let mut pdec = crate::lzma2::Lzma2Decoder::new(16_384).unwrap();
        let mut pout = vec![0u8; 16_384];
        let pstep = pdec
            .decompress(&period_enc, &mut pout, crate::StreamAction::Finish)
            .unwrap();
        assert_eq!(pstep.status, crate::StreamStatus::StreamEnd);
        assert_eq!(&pout[..pstep.produced], period_src.as_slice());

        // Non-default props (lc + lp = 4 > 3 -> LzmaDecProbs extra_lit) end-to-end.
        let mut opts_np = LzmaOptions::from_preset(2).unwrap();
        opts_np.dict_size = 4096;
        opts_np.props = LzmaProperties::new(2, 2, 1).unwrap();
        let enc_np = crate::lzma2::encode_to_vec(&payload[..20_000], opts_np).unwrap();
        let dec_np = crate::lzma2::decode_to_vec(
            4096,
            &enc_np,
            &crate::lzma2::Lzma2DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(dec_np, payload[..20_000]);

        // Circular dict streaming decode feeding full input chunks with output < 8192 triggers
        // CIRCULAR = true (`decode_fast_default_wrap`, `decode_fast_inner<true>`, `copy_short_back`,
        // `copy_circular_slow` with si wrapping).
        let mut sdec = crate::lzma2::Lzma2Decoder::new(16_384).unwrap();
        let mut sout = Vec::new();
        let mut ip = 0usize;
        let mut obuf = [0u8; 4096];
        loop {
            let st = sdec
                .decompress(&enc_lzma2[ip..], &mut obuf, crate::StreamAction::Finish)
                .unwrap();
            ip += st.consumed;
            sout.extend_from_slice(&obuf[..st.produced]);
            if st.status == crate::StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(sout, payload);

        // Exercise copy_wrap_match (no-wrap copy_within, 2-piece wrap, and byte fallback)
        // and copy_circular_slow directly including si >= dcap wraparound.
        let mut wbuf = vec![0u8; 256];
        for (idx, b) in wbuf[..128].iter_mut().enumerate() {
            *b = idx as u8;
        }
        // wrap_start = 128 + 10 - 1 - 37 = 100 >= 10 + 12, len <= tail (28) -> 1-piece copy_within
        Lzma1DecoderCore::copy_wrap_match(&mut wbuf, 10, 128, 37, 12);
        assert_eq!(&wbuf[10..22], &wbuf[100..112]);
        // wrap_start = 128 + 20 - 1 - 27 = 120 >= 20 + 16, tail = 8 < len (16), rem = 8 <= 20 -> 2-piece copy_within
        Lzma1DecoderCore::copy_wrap_match(&mut wbuf, 20, 128, 27, 16);
        // wrap_start = 128 + 10 - 1 - 120 = 17 < dict_pos + len (26) -> loop fallback without wrap
        Lzma1DecoderCore::copy_wrap_match(&mut wbuf, 10, 128, 120, 16);
        // wrap_start = 128 + 110 - 1 - 125 = 112 < 110 + 20 -> loop fallback WITH si >= dcap wraparound
        Lzma1DecoderCore::copy_wrap_match(&mut wbuf, 110, 128, 125, 20);
        // copy_circular_slow with si wrapping dcap
        Lzma1DecoderCore::copy_circular_slow(&mut wbuf, 128, 10, 18, 20);
        // copy_match_exact (back == 1, 1 < back < len, exact non-overcopy across len 0..=16, and guards)
        wbuf[40] = b'Q';
        wbuf[47..64].fill(b'Z');
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 41, 1, 6);
        assert_eq!(&wbuf[41..47], b"QQQQQQ");
        assert_eq!(&wbuf[47..64], &[b'Z'; 17]);
        wbuf[50] = b'A';
        wbuf[51] = b'B';
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 52, 2, 6);
        assert_eq!(&wbuf[52..58], b"ABABAB");
        assert_eq!(wbuf[58], b'Z');
        wbuf[70..86].copy_from_slice(b"0123456789ABCDEF");
        wbuf[90..120].fill(b'Z');
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 90, 20, 12);
        assert_eq!(&wbuf[90..102], b"0123456789AB");
        assert_eq!(&wbuf[102..110], b"ZZZZZZZZ");
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 90, 20, 5);
        assert_eq!(&wbuf[90..95], b"01234");
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 90, 20, 3);
        assert_eq!(&wbuf[90..93], b"012");
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 90, 20, 1);
        assert_eq!(wbuf[90], b'0');
        Lzma1DecoderCore::copy_match_exact(&mut wbuf, 90, 20, 0);
        let mut tiny_sb = [0u8; 4];
        Lzma1DecoderCore::copy_match_exact(&mut tiny_sb, 4, 1, 8);
        Lzma1DecoderCore::copy_match_exact(&mut tiny_sb, 3, 2, 8);
        Lzma1DecoderCore::copy_match_exact(&mut tiny_sb, 1, 5, 2);
        Lzma1DecoderCore::copy_match_exact(&mut tiny_sb, 10, 2, 2);

        // Exercise decode_fast_win_{nowrap,wrap}_with_level(Scalar) & decode_fast_win_err (> 64 bytes src).
        let mut err_core = Lzma1DecoderCore::new(4096);
        err_core.reset_state(None);
        let mut ebuf = vec![0u8; 1024];
        let mut est = FastState {
            probs: err_core
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: [0; 4],
            state: 0,
            range: 0xFFFF_FFFF,
            code: 0xFFFF_FFFF,
            dict_cap: 16,
            dict_pos: 1,
            pos_bias: 0,
        };
        let _ = Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
            tiff_simd::SimdLevel::Scalar,
            &mut est,
            &[0xFFu8; 128],
            &mut ebuf,
            900,
        );
        est.dict_pos = 1;
        est.probs.dict_cap_fast = 16;
        let _ = Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
            tiff_simd::SimdLevel::Scalar,
            &mut est,
            &[0xFFu8; 128],
            &mut ebuf,
            900,
        );

        // Dict::try_slide, ensure_slide_headroom, put_byte slide overflow, ensure_chunk_cap slide,
        // reserve_chunk_cap & TLS ring_buf cache replacement.
        {
            let mut d1 = Dict::new(65_536);
            d1.ensure_chunk_cap(65_536);
        }
        {
            let mut d2 = Dict::new(131_072);
            d2.ensure_chunk_cap(300_000);
        }
        let mut d3 = Dict::new(65_536);
        d3.reserve_chunk_cap(1024);
        d3.reserve_chunk_cap(180_000);

        let mut d_slide = Dict::new(131_072);
        // put_uncompressed < cap with non-empty tail then >= cap with pad > 0
        d_slide.put_uncompressed(&[0x33u8; 1000]);
        for _ in 0..450_000 {
            d_slide.put_byte(0x44);
        }
        assert!(d_slide.total_pos() >= 451_000);
        d_slide.ensure_chunk_cap(128);
        d_slide.put_uncompressed(&vec![0x55u8; 131_075]);
        // Non-zero pos < buf.len() after slide
        let mut d_slide2 = Dict::new(131_072);
        d_slide2.ensure_chunk_cap(65_536);
        d_slide2.put_uncompressed(&vec![0x66u8; 131_073]);
        d_slide2.put_uncompressed(&[0x77u8; 512]);
        assert!(d_slide2.total_pos() == 131_585);
        // Non-slide put_uncompressed >= cap when buf.len() < cap
        let mut d_small = Dict::new(4096);
        d_small.put_uncompressed(&[0x88u8; 4100]);
        assert_eq!(d_small.total_pos(), 4100);
        d_small.put_uncompressed(&[]);

        // reserve_chunk_cap capacity doubling when non-cached buf grows, ensure_slide_headroom,
        // and put_uncompressed where pos != buf.len() in direct & slide modes.
        let mut d_res = Dict::new(131_072);
        d_res.buf = Vec::new();
        d_res.reserve_chunk_cap(4096);
        d_res.reserve_chunk_cap(200_000);
        d_res.ensure_slide_headroom(500_000);
        let mut d_dir = Dict::new_direct(4096, 16_384, 16_384, false);
        d_dir.ensure_chunk_cap(100);
        d_dir.pos = 50;
        d_dir.put_uncompressed(&[0x11u8; 200]);
        let mut d_sl = Dict::new(131_072);
        d_sl.ensure_chunk_cap(1000);
        d_sl.pos = 900;
        d_sl.put_uncompressed(&[0x22u8; 500]);

        // Corrupt 16 KiB circular stream AFTER dict is full (> 16 KiB decoded) so
        // `decode_fast_default_wrap` (`2763-2765`) catches the corrupt distance.
        let mut got_err = false;
        for off in (300..2500).step_by(200) {
            let mut bad_circ = enc_lzma2.clone();
            let bpos = bad_circ.len() - off;
            bad_circ[bpos] ^= 0xFF;
            let mut cdec = crate::lzma2::Lzma2Decoder::new(16_384).unwrap();
            let mut cout = [0u8; 4096];
            let mut cp = 0usize;
            for _ in 0..256 {
                if let Ok(st) =
                    cdec.decompress(&bad_circ[cp..], &mut cout, crate::StreamAction::Finish)
                {
                    cp += st.consumed;
                } else {
                    got_err = true;
                    break;
                }
            }
        }
        assert!(got_err);

        // Early returns in decode_fast_linear, decode_fast_default_{nowrap,wrap}
        // (pos >= buf.len() - 281 while uncomp_limit >= 1000 && src.len() >= 80).
        let mut fb_def = Lzma1DecoderCore::new(4096);
        fb_def.reset_state(None);
        fb_def.dict.buf = vec![0u8; 4096];
        fb_def.dict.pos = 3900;
        fb_def.dict.total_pos = 3900;
        fb_def.rc.init_from_bytes([0u8; 5]).unwrap();
        let mut big_lin = [0u8; 4096];
        assert_eq!(fb_def.decode_fast(&[0u8; 80], 1000, 1000).unwrap(), (0, 0));
        assert_eq!(
            fb_def.decode_fast_default_nowrap(&[0u8; 64], 1000).unwrap(),
            (0, 0)
        );
        fb_def.dict.full = true;
        assert_eq!(fb_def.decode_fast(&[0u8; 80], 1000, 1000).unwrap(), (0, 0));
        assert_eq!(
            fb_def.decode_fast_default_wrap(&[0u8; 64], 1000).unwrap(),
            (0, 0)
        );
        assert_eq!(
            fb_def
                .decode_fast_linear(&[0u8; 80], &mut big_lin, 3900, 1000)
                .unwrap(),
            (0, 0)
        );
        fb_def.dict.pos = 1;
        fb_def.dict.total_pos = 1;
        assert_eq!(
            fb_def.decode_fast_default_nowrap(&[0u8; 10], 1000).unwrap(),
            (0, 0)
        );
        assert_eq!(
            fb_def.decode_fast_default_wrap(&[0u8; 10], 1000).unwrap(),
            (0, 0)
        );
        fb_def.rep[0] = 5;
        assert_eq!(
            fb_def
                .decode_fast_linear(&[0u8; 64], &mut big_lin, 1, 1000)
                .unwrap(),
            (0, 0)
        );
        fb_def.rep[0] = 0;
        fb_def.dict.full = false;
        assert!(fb_def.decode_fast(&[0u8; 80], 500, 500).unwrap().1 > 0);
        let mut st_short = FastState {
            probs: fb_def
                .probs
                .core
                .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
            rep: [0; 4],
            state: 0,
            range: 0xFFFF_FFFF,
            code: 0,
            dict_cap: 4096,
            dict_pos: 1,
            pos_bias: 0,
        };
        let mut work_short = vec![0u8; 4096];
        assert_eq!(
            Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
                tiff_simd::SimdLevel::Scalar,
                &mut st_short,
                &[0u8; 10],
                &mut work_short,
                3800,
            ),
            0
        );
        st_short.probs.dict_cap_fast = 4096;
        assert_eq!(
            Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
                tiff_simd::SimdLevel::Scalar,
                &mut st_short,
                &[0u8; 10],
                &mut work_short,
                3800,
            ),
            0
        );
        let dummy_src = [0u8; 128];
        assert_eq!(
            fb_def
                .decode_fast_fallback(&dummy_src, 0, false, false)
                .unwrap(),
            (0, 0)
        );
        let _ = fb_def.decode_fast_fallback(&dummy_src, 100, false, true);
        let _ = fb_def.decode_fast_fallback(&dummy_src, 100, false, false);

        // Crafted corrupt distance triggers in decode_fast_fallback & decode_fast_win_{nowrap,wrap}_with_level.
        let make_rc_payload = |bits: &[(usize, u32)]| -> Vec<u8> {
            let mut rc = crate::range_coder::RangeEncoder::new();
            let mut probs = [crate::range_coder::PROB_INIT; 128];
            for &(idx, bit) in bits {
                rc.encode_bit(&mut probs[idx], bit);
            }
            let mut v = rc.finish().to_vec();
            v.resize(136, 0);
            v
        };
        let seqs: &[&[(usize, u32)]] = &[
            &[(0, 0)],                                 // lit (or lit_match when state >= 7)
            &[(0, 1), (1, 1), (2, 0), (3, 0)],         // short_rep
            &[(0, 1), (1, 1), (2, 0), (3, 1), (4, 0)], // rep0
            &[(0, 1), (1, 1), (2, 1), (5, 0), (4, 0)], // rep1
            &[(0, 1), (1, 1), (2, 1), (5, 1), (6, 0)], // rep2
            &[(0, 1), (1, 1), (2, 1), (5, 1), (6, 1)], // rep3
            &[
                (0, 1),
                (1, 0),
                (4, 0),
                (10, 1),
                (11, 1),
                (12, 1),
                (13, 1),
                (14, 1),
                (15, 1),
            ], // huge dist
        ];
        for (idx, bits) in seqs.iter().enumerate() {
            let enc = make_rc_payload(bits);
            // (a) decode_fast_fallback in direct post-reset mode (is_direct=true, no_wrap=false)
            //     for both default (3,0,2) and non-default (2,1,1) props with uncomp_limit >= 1000 (> 281)
            //     and a fresh core per call so state & pos stay intact.
            for &use_non_default in &[false, true] {
                for &is_dir in &[false, true] {
                    let mut fc = Lzma1DecoderCore::new(4096);
                    fc.reset_state(if use_non_default {
                        Some(LzmaProperties::new(2, 1, 1).unwrap())
                    } else {
                        None
                    });
                    fc.dict.direct = true;
                    fc.dict.buf = vec![b'A'; 4096];
                    fc.dict.hist_start = 100;
                    fc.dict.pos = 101;
                    fc.dict.total_pos = 101;
                    fc.rep = [200; 4];
                    fc.state = if idx < 2 { 7 } else { 0 };
                    fc.rc
                        .init_from_bytes([enc[0], enc[1], enc[2], enc[3], enc[4]])
                        .unwrap();
                    let _ = fc.decode_fast_fallback(&enc[5..], 1000, false, is_dir);
                }
            }

            // (b) short_rep circular wrap in decode_fast_fallback (both Kb0 and Kb1, uncomp_limit >= 1000)
            if idx == 1 {
                for &use_nd in &[false, true] {
                    for &is_dir in &[false, true] {
                        let mut fcw = Lzma1DecoderCore::new(4096);
                        fcw.reset_state(if use_nd {
                            Some(LzmaProperties::new(2, 1, 1).unwrap())
                        } else {
                            None
                        });
                        fcw.dict.buf = vec![b'B'; 4096];
                        fcw.dict.full = true;
                        fcw.dict.pos = 0;
                        fcw.dict.total_pos = 4096;
                        fcw.rep = [10; 4];
                        fcw.state = 7;
                        fcw.rc
                            .init_from_bytes([enc[0], enc[1], enc[2], enc[3], enc[4]])
                            .unwrap();
                        let _ = fcw.decode_fast_fallback(&enc[5..], 1000, false, is_dir);
                    }
                }
            }

            // (c) decode_fast_win_nowrap_with_level & decode_fast_win_wrap_with_level corrupt rep/match paths
            let mut wc = Lzma1DecoderCore::new(4096);
            wc.reset_state(None);
            let mut wwork = vec![0u8; 1024];
            let mut wst = FastState {
                probs: wc
                    .probs
                    .core
                    .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
                rep: [200; 4],
                state: if idx < 2 { 7 } else { 0 },
                range: 0xFFFF_FFFF,
                code: u32::from_be_bytes([enc[1], enc[2], enc[3], enc[4]]),
                dict_cap: 16,
                dict_pos: 1,
                pos_bias: 0,
            };
            let _ = Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
                tiff_simd::SimdLevel::Scalar,
                &mut wst,
                &enc[5..],
                &mut wwork,
                900,
            );
            let mut wc_w = Lzma1DecoderCore::new(4096);
            wc_w.reset_state(None);
            let mut wwork_w = vec![0u8; 4096 + 512];
            let mut wst_w = FastState {
                probs: wc_w
                    .probs
                    .core
                    .get_or_insert_with(LzmaDecCoreProbs::new_boxed),
                rep: [5000; 4],
                state: if idx < 2 { 7 } else { 0 },
                range: 0xFFFF_FFFF,
                code: u32::from_be_bytes([enc[1], enc[2], enc[3], enc[4]]),
                dict_cap: 4096,
                dict_pos: 1,
                pos_bias: 0,
            };
            wst_w.probs.dict_cap_fast = 4096;
            let _ = Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
                tiff_simd::SimdLevel::Scalar,
                &mut wst_w,
                &enc[5..],
                &mut wwork_w,
                3800,
            );
            // Also trigger dict_pos >= dict_limit early exit in decode_fast_tail via wrap_with_level
            if idx == 0 {
                wst.dict_pos = 1;
                let _ = Lzma1DecoderCore::decode_fast_inner_wrap_with_level(
                    tiff_simd::SimdLevel::Scalar,
                    &mut wst,
                    &[0u8; 64],
                    &mut wwork,
                    1,
                );
                let _ = Lzma1DecoderCore::decode_fast_inner_nowrap_with_level(
                    tiff_simd::SimdLevel::Scalar,
                    &mut wst,
                    &[0u8; 64],
                    &mut wwork,
                    1,
                );
            }
        }

        // Cover `probs.core.get_or_insert_with(...)` closures at lines 1398 & 2865 when `probs.core` is `None`.
        let mut c1 = Lzma1DecoderCore::new(4096);
        c1.dict.ensure_chunk_cap(4096);
        c1.dict.put_byte(b'A');
        let mut p1 = 0usize;
        let _ = c1.decode_symbol(&[0u8; 32], &mut p1, 10);

        let mut c2 = Lzma1DecoderCore::new(4096);
        c2.reset_state(Some(LzmaProperties::new(2, 1, 1).unwrap()));
        c2.probs.core = None;
        c2.dict.ensure_chunk_cap(4096);
        c2.dict.put_byte(b'A');
        let _ = c2.decode_fast_fallback(&[0u8; 128], 100, false, false);

        let mut c3 = Lzma1DecoderCore::new(4096);
        c3.reset_state(None);
        c3.probs.core = None;
        c3.dict.direct = true;
        c3.dict.buf = vec![0u8; 4096];
        c3.dict.hist_start = 100;
        c3.dict.pos = 101;
        c3.dict.total_pos = 101;
        c3.rc.init_from_bytes([0u8; 5]).unwrap();
        let _ = c3.decode_fast_fallback(&[0u8; 128], 1000, false, false);
        c3.probs.core = None;
        c3.dict.pos = 101;
        let _ = c3.decode_fast_fallback(&[0u8; 128], 1000, false, true);

        // Trigger encode_fast_step_body `have_matches == true` followed by `rep >= nice` (lines 3953, 3955).
        let mut enc_mix = Vec::new();
        let p_blk: Vec<u8> = (200..248u8).collect();
        enc_mix.extend_from_slice(&[99, 200, 201]);
        enc_mix.extend_from_slice(&p_blk);
        enc_mix.push(88);
        enc_mix.extend_from_slice(&p_blk); // rep0 = 48 (back = 49)
        enc_mix.push(99); // [99,200,201] matches [0..3] len 3; next pos + 1 matches p_blk at rep0 (len 48 >= nice)!
        enc_mix.extend_from_slice(&p_blk);
        for preset in [0u32, 1, 2] {
            let e =
                crate::lzma2::encode_to_vec(&enc_mix, LzmaOptions::from_preset(preset).unwrap())
                    .unwrap();
            let d =
                crate::lzma2::decode_to_vec(4096, &e, &crate::lzma2::Lzma2DecodeOptions::default())
                    .unwrap();
            assert_eq!(d, enc_mix);
        }

        // Cover `Dict::put_uncompressed` circular wrap, full-capacity, and empty-slice branches (1156..1215).
        let mut dc = Dict::new(4096);
        dc.put_uncompressed(&[]);
        dc.put_uncompressed(&[1u8; 3000]);
        dc.put_uncompressed(&[2u8; 2500]);
        dc.put_uncompressed(&[3u8; 5000]);
        dc.put_uncompressed(&[4u8; 4096]);
        assert!(dc.full);

        // Exercise `decode_fast_win_impl` (>4096 src windows!), `decode_fast_inner_body`, and
        // `decode_fast_fallback_inner` on wrap (`rep >= dict_pos`), corrupt distances,
        // `dict_limit` edge (`pos = 3810`), direct hist_start, and non-default props (`Kb0`).
        for props_opt in [
            None,
            Some(LzmaProperties {
                lc: 2,
                lp: 1,
                pb: 1,
            }),
        ] {
            for &full_flag in &[false, true] {
                for &start_pos in &[10usize, 3810usize] {
                    for &pat_byte in &[0xFEu8, 0xDF, 0x7F, 0xAA, 0x55, 0x80, 0xC0, 0xE0, 0x11, 0x44]
                    {
                        let mut c = Lzma1DecoderCore::new(4096);
                        c.reset_state(props_opt);
                        c.dict.buf = vec![0x42u8; 4096];
                        c.dict.pos = start_pos;
                        c.dict.total_pos = if full_flag {
                            4096 + start_pos as u64
                        } else {
                            start_pos as u64
                        };
                        c.dict.full = full_flag;
                        c.state = 7;
                        c.rep = if full_flag && start_pos == 10 {
                            [200, 300, 400, 500]
                        } else {
                            [1, 2, 3, 4]
                        };
                        c.rc.init_from_bytes([0x00, pat_byte, pat_byte ^ 0x55, 0xAA, 0xFE])
                            .unwrap();
                        let src = [pat_byte; 4200];
                        let _ = c.decode_fast(&src, 1000, 1000);
                    }
                }
            }
        }

        // Direct window & FastCircMode boundary paths (`wi == 4096`, short out, bad bias, OOB back).
        let mut core_edge = LzmaDecCoreProbs::new_boxed();
        core_edge.dict_cap_fast = 4096;
        core_edge.pos_limit_fast = 3800;
        let win_zero = [0u8; 4096];
        let mut tiny_buf = [0u8; 32];
        assert_eq!(
            Lzma1DecoderCore::decode_fast_win_impl::<FastLinear>(
                &mut core_edge,
                &mut tiny_buf,
                &win_zero,
                10,
                0xFFFF_FFFF,
                0,
                0,
            ),
            (0, 10, 0xFFFF_FFFF, 0)
        );
        let mut ok_buf = vec![0u8; 4096];
        assert_eq!(
            Lzma1DecoderCore::decode_fast_win_impl::<FastLinear>(
                &mut core_edge,
                &mut ok_buf,
                &win_zero,
                10,
                0xFFFF_FFFF,
                0,
                4096,
            ),
            (4096, 10, 0xFFFF_FFFF, 0)
        );
        assert!(!FastLinear::copy_match_win(&mut ok_buf, 4096, 10, 20, 3));
        assert!(!FastCircular::copy_match_win(
            &mut ok_buf,
            4096,
            10,
            4097,
            3
        ));
        let mut st_bad = FastState {
            probs: &mut core_edge,
            rep: [0; 4],
            state: 0,
            range: 0xFFFF_FFFF,
            code: 0,
            dict_cap: 4096,
            dict_pos: 10,
            pos_bias: 1,
        };
        assert_eq!(
            Lzma1DecoderCore::decode_fast_inner_body::<FastCircular>(
                tiff_simd::SimdLevel::Scalar,
                &mut st_bad,
                &win_zero,
                &mut ok_buf,
                1000,
            ),
            0
        );
        st_bad.pos_bias = 0;
        assert_eq!(
            Lzma1DecoderCore::decode_fast_inner_body::<FastCircular>(
                tiff_simd::SimdLevel::Scalar,
                &mut st_bad,
                &win_zero,
                &mut tiny_buf,
                1000,
            ),
            0
        );
        assert_eq!(
            Lzma1DecoderCore::decode_fast_inner_body::<FastLinear>(
                tiff_simd::SimdLevel::Scalar,
                &mut st_bad,
                &win_zero,
                &mut tiny_buf,
                1000,
            ),
            0
        );
    }

    #[test]
    fn test_dict_tls_cache_bounds_and_zeroing() {
        // Large and small ring Dicts allocate independently and release on Drop without TLS retention.
        let mut big = Dict::new(16 * 1024 * 1024);
        big.ensure_chunk_cap(9 * 1024 * 1024);
        assert!(big.buf.capacity() > 8 * 1024 * 1024);
        assert!(big.buf.iter().all(|&b| b == 0));
        drop(big);

        let mut d4m = Dict::new(4 * 1024 * 1024);
        d4m.ensure_chunk_cap(4 * 1024 * 1024);
        let cap4m = d4m.buf.capacity();
        assert!((65_536..=8 * 1024 * 1024).contains(&cap4m));
        d4m.put_uncompressed(&[0xA5; 64]);
        drop(d4m);

        let mut d64k = Dict::new(65_536);
        d64k.ensure_chunk_cap(1024);
        assert!(d64k.buf.capacity() < cap4m);
        assert!(d64k.buf.iter().all(|&b| b == 0));
        drop(d64k);

        let mut d4m_fresh = Dict::new(4 * 1024 * 1024);
        d4m_fresh.ensure_chunk_cap(1024);
        assert!(d4m_fresh.buf.iter().all(|&b| b == 0));
        drop(d4m_fresh);

        let mut core_full = Lzma1DecoderCore::new(4096);
        core_full.dict.ensure_chunk_cap(4096);
        core_full.dict.put_uncompressed(&vec![0x5Au8; 6000]);
        assert!(core_full.dict.full);
        core_full.dict.load_history(&[0x33u8; 32], 6032);
        core_full.dict.put_uncompressed(&vec![0x44u8; 6000]);
        assert!(core_full.dict.full);
        core_full.reset_dict();
        assert!(!core_full.dict.full);

        std::thread::spawn(|| {
            let mut d1 = Dict::new(65_536);
            d1.ensure_chunk_cap(65_536);
            let over = d1.ring_buf_limit() + 1;
            d1.buf.resize(over, 0);
            drop(d1);
            let mut d2 = Dict::new(65_536);
            d2.ensure_chunk_cap(4096);
            assert!(d2.buf.len() <= d2.ring_buf_limit());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_coverage_copy_match_tail_lim_edges() {
        let hist = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut dst = [0u8; 32];
        Lzma1DecoderCore::copy_match_tail_lim(&hist, &mut dst, 0, 10, 10);
        assert_eq!(&dst[..10], &hist[..10]);
        dst.fill(0);
        Lzma1DecoderCore::copy_match_tail_lim(&hist, &mut dst, 2, 5, 1);
        assert_eq!(dst[0], 3);
        dst.fill(0);
        Lzma1DecoderCore::copy_match_tail_lim(&hist, &mut dst, 0, 2, 11);
        assert_eq!(&dst[..11], &[1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]);
        dst.fill(0);
        Lzma1DecoderCore::copy_match_tail_lim(&hist, &mut dst, 0, 4, 13);
        assert_eq!(&dst[..13], &[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1]);
        dst.fill(0);
        Lzma1DecoderCore::copy_match_tail_lim(&hist, &mut dst, 0, 3, 20);
        assert_eq!(
            &dst[..20],
            &[1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2]
        );
        let small_probs = LzmaDecProbs::new(LzmaProperties::default());
        assert!(small_probs.lit_extra.is_empty());

        // Cover 32B-aligned tail copy (`off == len`), short dst fallbacks, and copy_match_exact sizes.
        let hist64 = [7u8; 64];
        let mut dst64 = [0u8; 64];
        Lzma1DecoderCore::copy_match_tail_lim(&hist64, &mut dst64, 0, 32, 64);
        assert_eq!(dst64, hist64);
        let mut short2 = [0u8; 2];
        Lzma1DecoderCore::copy_match_tail_lim(&hist64, &mut short2, 0, 8, 8);
        assert_eq!(short2, [0, 0]);
        let mut work10 = [3u8; 10];
        Lzma1DecoderCore::copy_match_lim(&mut work10, 8, 8, 8);
        assert_eq!(work10[8..10], [3, 3]);
        let mut work4 = [4u8; 4];
        Lzma1DecoderCore::copy_match_lim(&mut work4, 8, 8, 8);
        let mut exact_buf = [0u8; 20];
        exact_buf[3] = 0x5A;
        Lzma1DecoderCore::copy_match_exact(&mut exact_buf, 4, 1, 10);
        assert_eq!(&exact_buf[4..14], &[0x5A; 10]);
        exact_buf[4] = 0;
        Lzma1DecoderCore::copy_match_exact(&mut exact_buf, 4, 1, 1);
        assert_eq!(exact_buf[4], 0x5A);
    }

    #[test]
    fn test_coverage_lzma_fallback_direct_corrupt_and_chunks() {
        // Long compressed stream (>= 64B input) with non-default props (lc=2, lp=1, pb=1) + corrupt dist in direct mode.
        let props = LzmaProperties {
            lc: 2,
            lp: 1,
            pb: 1,
        };
        let mut dec = Lzma1DecoderCore::new(4096);
        dec.props = props;
        dec.probs = LzmaDecProbs::new(props);
        dec.dict.direct = true;
        dec.dict.ensure_chunk_cap(4096);
        dec.dict.buf.resize(4096, 0);
        dec.dict.pos = 16;
        dec.dict.total_pos = 16;
        dec.rc.range = u32::MAX;
        dec.rc.code = 0xFFFF_FFFF;
        // All-0xFF RC input triggers is_match=1, is_rep=0, long dist > 16 -> corrupt_dist in is_direct mode.
        let fake_rc = [0xFFu8; 128];
        let res = dec.decode_fast_fallback(&fake_rc, 512, false, false);
        assert!(res.is_ok());

        // Also cover copy_match_fallback non-default props with a valid 2KB incompressible+repeating pattern.
        let mut pat = Vec::with_capacity(2048);
        for i in 0..512 {
            pat.extend_from_slice(&(i as u32).to_le_bytes());
        }
        let enc = crate::lzma2::encode_to_vec(
            &pat,
            LzmaOptions {
                props,
                ..LzmaOptions::from_preset(1).unwrap()
            },
        )
        .unwrap();
        let dec_out =
            crate::lzma2::decode_to_vec(4096, &enc, &crate::Lzma2DecodeOptions::default()).unwrap();
        assert_eq!(dec_out, pat);
    }
}
