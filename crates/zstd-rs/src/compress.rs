// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Zstandard single-pass and streaming compressor across levels `-5..=22`.

use std::io::Write;

use crate::dict::Dictionary;
use crate::error::Error;
use crate::frame::{
    BLOCK_SIZE_MAX, BlockType, DEFAULT_COMPRESSION_LEVEL, MAX_COMPRESSION_LEVEL, WINDOW_SIZE_MIN,
    compress_bound, write_block_header, write_frame_header,
};
use crate::fse::FseCTable;
use crate::huffman::{
    HuffmanCTable, write_compressed_literals_header, write_raw_or_rle_literals_header,
};
use crate::sequences::{
    INITIAL_REPCODES, LL_MAX_CODE, ML_MAX_CODE, OF_MAX_CODE, PREDEFINED_LL_NORM,
    PREDEFINED_ML_NORM, PREDEFINED_OF_NORM, SeqCompressScratch, SeqStagingScratch, Sequence,
    encode_ll, encode_ml, encode_offset_value, encode_offset_with_rep,
    encode_sequences_staged_with_offvals,
};
use crate::xxhash64::XxHash64;

/// Configuration options for Zstandard compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressOptions {
    /// Compression level (`-5..=22`, `0` maps to default `3`).
    pub level: i32,
    /// Whether to append the 4-byte XXH64 content checksum trailer (default: false).
    pub checksum: bool,
    /// Optional explicit window size override (clamped to `[1 KiB, 128 MiB]`).
    pub window_size: Option<u64>,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            level: DEFAULT_COMPRESSION_LEVEL,
            checksum: false,
            window_size: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy {
    FastSkip {
        step: usize,
    },
    Fast {
        step_shift: u32,
        min_match: usize,
    },
    DoubleFast {
        short_log: u8,
        step_shift: u32,
        min_match: usize,
    },
    RowGreedy {
        row_log: u8,
        row_slots: u8,
        min_match: usize,
    },
    RowLazy {
        row_log: u8,
        row_slots: u8,
        min_match: usize,
        depth2: bool,
        sufficient_len: usize,
    },
    BtLazy2 {
        max_depth: usize,
        sufficient_len: usize,
    },
    BtOpt {
        max_depth: usize,
        sufficient_len: usize,
        two_pass: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct LevelParams {
    strategy: Strategy,
    hash_log: u8,
    window_log: u8,
    allow_huffman: bool,
}

fn params_for_level(raw_level: i32, input_len: usize) -> LevelParams {
    let level = if raw_level == 0 {
        DEFAULT_COMPRESSION_LEVEL
    } else {
        raw_level.clamp(-131_072, MAX_COMPRESSION_LEVEL)
    };

    let (strategy, base_hash_log, base_win_log, allow_huffman) = if level < 0 {
        let neg = (-level).min(8) as usize;
        (Strategy::FastSkip { step: 1 + neg }, 13, 18, false)
    } else {
        match level {
            1 => {
                let hlog = if input_len <= 1024 { 11 } else { 14 };
                let (step_shift, min_match) = if input_len <= 4096 { (4, 4) } else { (4, 5) };
                let wlog = 20;
                (
                    Strategy::Fast {
                        step_shift,
                        min_match,
                    },
                    hlog,
                    wlog,
                    true,
                )
            }
            2 => (
                Strategy::Fast {
                    step_shift: 4,
                    min_match: 5,
                },
                16,
                21,
                true,
            ),
            3 => (
                Strategy::DoubleFast {
                    short_log: 15,
                    step_shift: 6,
                    min_match: 4,
                },
                17,
                21,
                true,
            ),
            4 => (
                Strategy::DoubleFast {
                    short_log: 16,
                    step_shift: 6,
                    min_match: 4,
                },
                17,
                22,
                true,
            ),
            5 => (
                Strategy::RowGreedy {
                    row_log: 15,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                },
                15,
                22,
                true,
            ),
            6 => (
                Strategy::RowLazy {
                    row_log: 15,
                    row_slots: 8,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: false,
                    sufficient_len: 16,
                },
                15,
                22,
                true,
            ),
            7 => (
                Strategy::RowLazy {
                    row_log: 15,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: false,
                    sufficient_len: 20,
                },
                15,
                23,
                true,
            ),
            8 => (
                Strategy::RowLazy {
                    row_log: 16,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: false,
                    sufficient_len: 32,
                },
                16,
                23,
                true,
            ),
            9 => (
                Strategy::RowLazy {
                    row_log: 16,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: true,
                    sufficient_len: 24,
                },
                16,
                23,
                true,
            ),
            10 => (
                Strategy::RowLazy {
                    row_log: 14,
                    row_slots: 32,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: true,
                    sufficient_len: 28,
                },
                14,
                22,
                true,
            ),
            11 => (
                Strategy::RowLazy {
                    row_log: 15,
                    row_slots: 32,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: true,
                    sufficient_len: 36,
                },
                15,
                23,
                true,
            ),
            12 => (
                Strategy::RowLazy {
                    row_log: 15,
                    row_slots: 32,
                    min_match: 4,
                    depth2: true,
                    sufficient_len: 48,
                },
                15,
                23,
                true,
            ),
            13 => (
                Strategy::BtLazy2 {
                    max_depth: 8,
                    sufficient_len: 32,
                },
                18,
                22,
                true,
            ),
            14 => (
                Strategy::BtLazy2 {
                    max_depth: 14,
                    sufficient_len: 48,
                },
                19,
                23,
                true,
            ),
            15 => (
                Strategy::BtLazy2 {
                    max_depth: 18,
                    sufficient_len: 256,
                },
                20,
                24,
                true,
            ),
            16 => (
                Strategy::BtOpt {
                    max_depth: 8,
                    sufficient_len: 64,
                    two_pass: false,
                },
                19,
                24,
                true,
            ),
            17 => (
                Strategy::BtOpt {
                    max_depth: 11,
                    sufficient_len: 80,
                    two_pass: false,
                },
                20,
                24,
                true,
            ),
            18 => (
                Strategy::BtOpt {
                    max_depth: 12,
                    sufficient_len: 96,
                    two_pass: true,
                },
                21,
                25,
                true,
            ),
            _ => (
                Strategy::BtOpt {
                    max_depth: if level >= 20 { 44 } else { 14 },
                    sufficient_len: if level >= 20 { 1024 } else { 128 },
                    two_pass: true,
                },
                22,
                25 + u8::from(level >= 20) * 2,
                true,
            ),
        }
    };

    let min_win_log = if input_len <= 1024 {
        10
    } else {
        (usize::BITS - (input_len - 1).leading_zeros()).clamp(10, 27) as u8
    };
    let window_log = base_win_log.min(min_win_log.max(11));
    let hash_log = if input_len < (1 << base_hash_log) {
        (usize::BITS - (input_len.max(64) - 1).leading_zeros()).clamp(8, u32::from(base_hash_log))
            as u8
    } else {
        base_hash_log
    };

    let strategy = match strategy {
        Strategy::DoubleFast {
            short_log,
            step_shift,
            min_match,
        } => Strategy::DoubleFast {
            short_log: short_log.min(hash_log),
            step_shift,
            min_match,
        },
        Strategy::RowGreedy {
            row_log,
            row_slots,
            min_match,
        } => {
            let scaled = if input_len < (1 << 16) {
                row_log.min(10)
            } else {
                row_log
            };
            Strategy::RowGreedy {
                row_log: scaled,
                row_slots,
                min_match,
            }
        }
        Strategy::RowLazy {
            row_log,
            row_slots,
            min_match,
            depth2,
            sufficient_len,
        } => {
            let scaled = if input_len < (1 << 16) {
                row_log.min(10)
            } else {
                row_log
            };
            Strategy::RowLazy {
                row_log: scaled,
                row_slots,
                min_match,
                depth2,
                sufficient_len,
            }
        }
        Strategy::Fast {
            step_shift,
            min_match,
        } => Strategy::Fast {
            step_shift,
            min_match: if input_len < 1024 { 4 } else { min_match },
        },
        other => other,
    };

    LevelParams {
        strategy,
        hash_log,
        window_log,
        allow_huffman,
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn read_le32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn read_le64(buf: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash4_raw(buf: &[u8], pos: usize) -> u32 {
    read_le32(buf, pos).wrapping_mul(0x9E37_79B1)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash4(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    (hash4_raw(buf, pos) >> (32 - u32::from(hash_log))) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash3(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    let shift = 32 - u32::from(hash_log);
    let v = u32::from(buf[pos]) | (u32::from(buf[pos + 1]) << 8) | (u32::from(buf[pos + 2]) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> shift) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash_for_row(buf: &[u8], pos: usize, min_match: usize) -> u64 {
    if min_match >= 5 && pos + 8 <= buf.len() {
        (read_le64(buf, pos) << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629)
    } else {
        u64::from(hash4_raw(buf, pos)) << 32
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash_for_row_cur(cur64: u64, cur4: u32, min_match: usize, can8: bool) -> u64 {
    if min_match >= 5 && can8 {
        (cur64 << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629)
    } else {
        u64::from(cur4.wrapping_mul(0x9E37_79B1)) << 32
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash4_val(v: u32, hash_log: u8) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - u32::from(hash_log))) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash5_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash6_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 16).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash7_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 8).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash_n_val(min_match: usize, v: u64, hash_log: u8) -> usize {
    match min_match {
        4 => hash4_val(v as u32, hash_log),
        5 => hash5_val(v, hash_log),
        6 => hash6_val(v, hash_log),
        _ => hash7_val(v, hash_log),
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash8(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    (read_le64(buf, pos).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[inline(never)]
fn match_len_tail(buf: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let bs = &buf[b..limit];
    let as_ = &buf[a..limit];
    let mut len = 0usize;
    for (ca, cb) in as_.chunks_exact(8).zip(bs.chunks_exact(8)) {
        let va = u64::from_le_bytes(ca.try_into().unwrap());
        let vb = u64::from_le_bytes(cb.try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    for (&ba, &bb) in as_[len..].iter().zip(bs[len..].iter()) {
        if ba != bb {
            break;
        }
        len += 1;
    }
    len
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn match_len_from(buf: &[u8], a: usize, b: usize, limit: usize) -> usize {
    if a + 8 <= limit && b + 8 <= limit {
        let diff = read_le64(buf, a) ^ read_le64(buf, b);
        if diff != 0 {
            return (diff.trailing_zeros() >> 3) as usize;
        }
        return 8 + match_len_tail(buf, a + 8, b + 8, limit);
    }
    match_len_tail(buf, a, b, limit)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn match_len4(buf: &[u8], a: usize, b: usize, limit: usize) -> usize {
    4 + match_len_from(buf, a + 4, b + 4, limit)
}

#[inline]
fn score_match(len: usize, offset: usize, rep: &[u32; 3], ll_zero: bool) -> i32 {
    let off32 = offset as u32;
    let is_rep = if ll_zero {
        off32 == rep[1] || off32 == rep[2] || (rep[0] > 1 && off32 == rep[0] - 1)
    } else {
        off32 == rep[0] || off32 == rep[1] || off32 == rep[2]
    };
    let off_bits = if is_rep {
        5
    } else {
        (32 - off32.leading_zeros()) as i32
    };
    (len as i32) * 4 - off_bits
}

#[inline]
fn score_match_skew(len: usize, offset: usize, rep: &[u32; 3], ll_zero: bool) -> i32 {
    let off32 = offset as u32;
    let is_rep = if ll_zero {
        off32 == rep[1] || off32 == rep[2] || (rep[0] > 1 && off32 == rep[0] - 1)
    } else {
        off32 == rep[0] || off32 == rep[1] || off32 == rep[2]
    };
    if is_rep {
        (len as i32) * 3 - 4
    } else {
        let off_bits = (32 - off32.leading_zeros()) as i32;
        (len as i32) * 3 - off_bits - 6
    }
}

#[derive(Debug, Clone, Copy)]
struct BlockSpan {
    start: usize,
    end: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct RowBucket8 {
    vals: [u32; 8],
    tags: [u8; 8],
    head: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct RowBucket16 {
    vals: [u32; 16],
    tags: [u8; 16],
    head: u8,
}

#[derive(Default)]
struct MatchTables {
    head: Vec<u32>,
    head8: Vec<u32>,
    head3: Vec<u32>,
    row8: Vec<RowBucket8>,
    row16: Vec<RowBucket16>,
    row_tags: Vec<u8>,
    row_vals: Vec<u32>,
    row_heads: Vec<u8>,
    bt: Vec<u32>,
    bt_cap: usize,
    bt_mask: usize,
    hash_log: u8,
    short_log: u8,
    row_log: u8,
    row_slots: usize,
    window_size: usize,
    dict_len: usize,
}

impl MatchTables {
    fn prepare(&mut self, params: LevelParams, window_size: usize, dict_len: usize) {
        self.hash_log = params.hash_log;
        self.window_size = window_size;
        self.dict_len = dict_len;

        match params.strategy {
            Strategy::FastSkip { .. } | Strategy::Fast { .. } => {
                let hlen = 1usize << params.hash_log;
                self.head.clear();
                self.head.resize(hlen, 0);
            }
            Strategy::DoubleFast { short_log, .. } => {
                self.short_log = short_log;
                let slen = if short_log == 15 && params.hash_log == 16 {
                    1usize << 16
                } else {
                    1usize << short_log
                };
                let llen = 1usize << params.hash_log;
                self.head.clear();
                self.head.resize(slen, 0);
                self.head8.clear();
                self.head8.resize(llen, 0);
            }
            Strategy::RowGreedy {
                row_log, row_slots, ..
            }
            | Strategy::RowLazy {
                row_log, row_slots, ..
            } => {
                self.row_log = row_log;
                self.row_slots = usize::from(row_slots);
                let num_rows = 1usize << row_log;
                if self.row_slots == 8 {
                    self.row8.clear();
                    self.row8.resize(num_rows, RowBucket8::default());
                } else if self.row_slots == 16 {
                    self.row16.clear();
                    self.row16.resize(num_rows, RowBucket16::default());
                } else {
                    self.row_tags.clear();
                    self.row_tags.resize(num_rows * self.row_slots, 0);
                    self.row_vals.clear();
                    self.row_vals.resize(num_rows * self.row_slots, 0);
                    self.row_heads.clear();
                    self.row_heads.resize(num_rows, 0);
                }
            }
            Strategy::BtLazy2 { max_depth, .. } | Strategy::BtOpt { max_depth, .. } => {
                let hlen = 1usize << params.hash_log;
                self.head.clear();
                self.head.resize(hlen, 0);
                self.head3.clear();
                self.head3.resize(1 << 15, 0);
                let bt_max_bits = if (matches!(params.strategy, Strategy::BtOpt { .. })
                    && (max_depth >= 18 || params.hash_log >= 22))
                    || (matches!(params.strategy, Strategy::BtLazy2 { .. }) && max_depth >= 18)
                {
                    22
                } else {
                    20
                };
                let bt_cap = window_size
                    .min(1 << bt_max_bits)
                    .next_power_of_two()
                    .max(1024);
                self.bt_cap = bt_cap;
                self.bt_mask = bt_cap - 1;
                self.bt.clear();
                self.bt.resize(bt_cap * 2, 0);
            }
        }
    }

    #[inline]
    fn max_dist(&self, pos: usize) -> usize {
        let rel_pos = pos.saturating_sub(self.dict_len);
        if rel_pos <= self.window_size {
            pos
        } else {
            self.window_size
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn row_insert<S: RowSlotsPolicy>(&mut self, buf: &[u8], pos: usize, min_match: usize) {
        if pos + 4 <= buf.len() {
            let h = hash_for_row(buf, pos, min_match);
            let row_idx = (h >> (64 - u32::from(self.row_log))) as usize;
            let tag = ((h >> (56 - u32::from(self.row_log))) & 0xFF) as u8;
            let slots = S::slots(self.row_slots);
            if slots == 8 {
                let b = &mut self.row8[row_idx];
                let slot = usize::from(b.head.wrapping_sub(1) & 7);
                b.head = slot as u8;
                b.tags[slot] = tag;
                b.vals[slot] = (pos + 1) as u32;
            } else if slots == 16 {
                let b = &mut self.row16[row_idx];
                let slot = usize::from(b.head.wrapping_sub(1) & 15);
                b.head = slot as u8;
                b.tags[slot] = tag;
                b.vals[slot] = (pos + 1) as u32;
            } else {
                let mask = (slots - 1) as u8;
                let slot = usize::from(self.row_heads[row_idx].wrapping_sub(1) & mask);
                self.row_heads[row_idx] = slot as u8;
                let base = row_idx * slots;
                self.row_tags[base + slot] = tag;
                self.row_vals[base + slot] = (pos + 1) as u32;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn row_eval_cand_tail(
        buf: &[u8],
        cand: usize,
        pos: usize,
        block_end: usize,
        best_len: usize,
        cur4: u32,
    ) -> usize {
        if read_le32(buf, cand) != cur4 {
            return 0;
        }
        if best_len >= 4
            && (pos + best_len >= block_end || buf[cand + best_len] != buf[pos + best_len])
        {
            return 0;
        }
        4 + match_len_tail(buf, cand + 4, pos + 4, block_end)
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn row_eval_cand<M: RowMin5Policy, const CAN8: bool>(
        buf: &[u8],
        cand: usize,
        pos: usize,
        block_end: usize,
        best_len: usize,
        cur64: u64,
        cur4: u32,
    ) -> usize {
        if CAN8 {
            let diff = read_le64(buf, cand) ^ cur64;
            if M::miss(diff) {
                return 0;
            }
            if diff != 0 {
                let hit_len = (diff.trailing_zeros() >> 3) as usize;
                return if hit_len > best_len { hit_len } else { 0 };
            }
            if best_len >= 8
                && let Some(&pb) = buf.get(pos + best_len)
                && buf.get(cand + best_len).copied() != Some(pb)
            {
                return 0;
            }
            if pos + 16 <= block_end {
                let d2 = read_le64(buf, cand + 8) ^ read_le64(buf, pos + 8);
                if d2 != 0 {
                    return 8 + (d2.trailing_zeros() >> 3) as usize;
                }
                return 16 + match_len_inline_after8(buf, cand + 16, pos + 16, block_end);
            }
            return 8 + match_len_inline_after8(buf, cand + 8, pos + 8, block_end);
        }
        Self::row_eval_cand_tail(buf, cand, pos, block_end, best_len, cur4)
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn scan_row_16<M: RowMin5Policy, const CAN8: bool>(
        tags_row: [u8; 16],
        vals_row: &[u32; 16],
        head: usize,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: [u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        let t0 = u64::from_le_bytes(tags_row[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(tags_row[8..16].try_into().unwrap());
        let z0 = t0 ^ bcast;
        let z1 = t1 ^ bcast;
        let m0 = z0.wrapping_sub(0x0101_0101_0101_0101) & !z0 & 0x8080_8080_8080_8080;
        let m1 = z1.wrapping_sub(0x0101_0101_0101_0101) & !z1 & 0x8080_8080_8080_8080;
        let lo = (((m0 >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56) as u16;
        let hi = (((m1 >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56) as u16;
        let mask16 = lo | (hi << 8);
        if mask16 == 0 {
            return;
        }
        let mut rot = mask16.rotate_right(head as u32);
        let (fast_cap, hard_cap) = if sufficient_len <= 4 {
            (1usize, 1usize)
        } else if sufficient_len <= 8 {
            (2usize, 3usize)
        } else if sufficient_len <= 10 {
            (3, 4)
        } else if sufficient_len <= 18 {
            (3, 5)
        } else if sufficient_len <= 22 {
            (4, 7)
        } else if sufficient_len <= 24 {
            (6, 8)
        } else if sufficient_len <= 36 {
            (8, 12)
        } else {
            (12, 16)
        };
        let mut probes = 0usize;
        while rot != 0 {
            let tz = rot.trailing_zeros() as usize;
            rot &= rot - 1;
            let slot = (head + tz) & 15;
            let raw = vals_row[slot];
            if raw != 0 {
                if (probes >= fast_cap && *best_len >= 5) || probes >= hard_cap {
                    break;
                }
                probes += 1;
                let cand = (raw - 1) as usize;
                if cand < pos && pos - cand <= max_dist {
                    let off = pos - cand;
                    let ml = Self::row_eval_cand::<M, CAN8>(
                        buf, cand, pos, block_end, *best_len, cur64, cur4,
                    );
                    if ml == 0 || (M::MIN_M < 5 && ml == 4 && off > 16384) {
                        continue;
                    }
                    let sc = score_match(ml, off, &rep, ll_zero);
                    if sc > *best_score {
                        *best_score = sc;
                        *best_len = ml;
                        *best_off = off;
                        if *best_len >= sufficient_len {
                            break;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn row_best_match_slots16<M: RowMin5Policy>(
        &self,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        let Some(b) = self.row16.get(row_idx) else {
            return;
        };
        let tags_row = b.tags;
        let vals_row = &b.vals;
        let head = usize::from(b.head) & 15;
        if can8 {
            Self::scan_row_16::<M, true>(
                tags_row,
                vals_row,
                head,
                buf,
                pos,
                block_end,
                max_dist,
                sufficient_len,
                *rep,
                ll_zero,
                cur64,
                cur4,
                bcast,
                best_off,
                best_len,
                best_score,
            );
        } else {
            Self::scan_row_16::<M, false>(
                tags_row,
                vals_row,
                head,
                buf,
                pos,
                block_end,
                max_dist,
                sufficient_len,
                *rep,
                ll_zero,
                cur64,
                cur4,
                bcast,
                best_off,
                best_len,
                best_score,
            );
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn scan_row_8<M: RowMin5Policy, const CAN8: bool>(
        tags_row: [u8; 8],
        vals_row: &[u32; 8],
        head: usize,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: [u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        let t = u64::from_le_bytes(tags_row);
        let z = t ^ bcast;
        let m = z.wrapping_sub(0x0101_0101_0101_0101) & !z & 0x8080_8080_8080_8080;
        let m8 = (((m >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56) as u8;
        if m8 == 0 {
            return;
        }
        let mut rot = m8.rotate_right(head as u32);
        let (fast_cap, hard_cap) = if sufficient_len <= 10 {
            rot &= 0x0F;
            (2usize, 3usize)
        } else if sufficient_len <= 20 {
            rot &= 0x3F;
            (3, 4)
        } else if sufficient_len <= 24 {
            rot &= 0x3F;
            (4, 5)
        } else {
            (8, 8)
        };
        let mut probes = 0usize;
        while rot != 0 {
            let tz = rot.trailing_zeros() as usize;
            rot &= rot - 1;
            let slot = (head + tz) & 7;
            let raw = vals_row[slot];
            if raw != 0 {
                if (probes >= fast_cap && *best_len >= 5) || probes >= hard_cap {
                    break;
                }
                probes += 1;
                let cand = (raw - 1) as usize;
                if cand < pos && pos - cand <= max_dist {
                    let off = pos - cand;
                    let ml = Self::row_eval_cand::<M, CAN8>(
                        buf, cand, pos, block_end, *best_len, cur64, cur4,
                    );
                    if ml == 0 || (M::MIN_M < 5 && ml == 4 && off > 16384) {
                        continue;
                    }
                    let sc = score_match(ml, off, &rep, ll_zero);
                    if sc > *best_score {
                        *best_score = sc;
                        *best_len = ml;
                        *best_off = off;
                        if *best_len >= sufficient_len {
                            break;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn row_best_match_wide<M: RowMin5Policy>(
        &self,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        let slots = self.row_slots;
        let pos_u32 = pos as u32;
        let max_d_u32 = max_dist as u32;
        if slots == 16 {
            self.row_best_match_slots16::<M>(
                buf,
                pos,
                block_end,
                max_dist,
                sufficient_len,
                rep,
                ll_zero,
                cur64,
                cur4,
                can8,
                row_idx,
                bcast,
                best_off,
                best_len,
                best_score,
            );
            return;
        }
        if slots == 8 {
            let Some(b) = self.row8.get(row_idx) else {
                return;
            };
            let tags_row = b.tags;
            let vals_row = &b.vals;
            let head = usize::from(b.head) & 7;
            if can8 {
                Self::scan_row_8::<M, true>(
                    tags_row,
                    vals_row,
                    head,
                    buf,
                    pos,
                    block_end,
                    max_dist,
                    sufficient_len,
                    *rep,
                    ll_zero,
                    cur64,
                    cur4,
                    bcast,
                    best_off,
                    best_len,
                    best_score,
                );
            } else {
                Self::scan_row_8::<M, false>(
                    tags_row,
                    vals_row,
                    head,
                    buf,
                    pos,
                    block_end,
                    max_dist,
                    sufficient_len,
                    *rep,
                    ll_zero,
                    cur64,
                    cur4,
                    bcast,
                    best_off,
                    best_len,
                    best_score,
                );
            }
            return;
        }
        let base = row_idx * slots;
        let chunks = slots >> 3;
        'outer: for chunk_idx in 0..chunks {
            let off8 = chunk_idx * 8;
            let t = u64::from_le_bytes(
                self.row_tags[base + off8..base + off8 + 8]
                    .try_into()
                    .unwrap(),
            );
            let z = t ^ bcast;
            let mut m = z.wrapping_sub(0x0101_0101_0101_0101) & !z & 0x8080_8080_8080_8080;
            while m != 0 {
                let slot = off8 + (m.trailing_zeros() >> 3) as usize;
                m &= m - 1;
                let raw = self.row_vals[base + slot];
                if raw != 0 && raw <= pos_u32 && pos_u32 - raw < max_d_u32 {
                    let cand = (raw - 1) as usize;
                    let off = pos - cand;
                    let ml = if can8 {
                        Self::row_eval_cand::<M, true>(
                            buf, cand, pos, block_end, *best_len, cur64, cur4,
                        )
                    } else {
                        Self::row_eval_cand::<M, false>(
                            buf, cand, pos, block_end, *best_len, cur64, cur4,
                        )
                    };
                    if ml == 0 || (ml == 4 && off > 65536) {
                        continue;
                    }
                    let sc = score_match(ml, off, rep, ll_zero);
                    if sc > *best_score {
                        *best_score = sc;
                        *best_len = ml;
                        *best_off = off;
                        if *best_len >= sufficient_len {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::inline_always
    )]
    #[inline(always)]
    fn row_best_match_impl<S: RowSlotsPolicy, M: RowMin5Policy>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        check_rep: bool,
        check_all_reps: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)> {
        let block_end = buf.len();
        if pos + min_match > block_end {
            return None;
        }
        let max_dist = self.max_dist(pos);
        if max_dist == 0 {
            if do_insert {
                self.row_insert::<S>(buf, pos, min_match);
            }
            return None;
        }

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_score = 1i32;
        let can8 = pos + 8 <= block_end;
        let cur64 = if can8 { read_le64(buf, pos) } else { 0 };
        let cur4 = if can8 {
            cur64 as u32
        } else {
            read_le32(buf, pos)
        };

        if check_rep {
            if check_all_reps {
                let rep_cands = if ll_zero {
                    [rep[1], rep[2], rep[0].saturating_sub(1)]
                } else {
                    *rep
                };
                for r in rep_cands {
                    let off = r as usize;
                    if off > 0 && off <= max_dist {
                        let cand = pos - off;
                        if read_le32(buf, cand) == cur4 {
                            let ml = 4 + match_len_tail(buf, cand + 4, pos + 4, block_end);
                            let sc = score_match(ml, off, rep, ll_zero);
                            if sc > best_score {
                                best_score = sc;
                                best_len = ml;
                                best_off = off;
                                if best_len >= sufficient_len {
                                    if do_insert {
                                        self.row_insert::<S>(buf, pos, min_match);
                                    }
                                    return Some((best_off, best_len));
                                }
                            }
                        }
                    }
                }
            } else {
                let off = if ll_zero { rep[1] } else { rep[0] } as usize;
                if off > 0 && off <= max_dist {
                    let cand = pos - off;
                    if read_le32(buf, cand) == cur4 {
                        let ml = 4 + match_len_tail(buf, cand + 4, pos + 4, block_end);
                        let sc = score_match(ml, off, rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                if do_insert {
                                    self.row_insert::<S>(buf, pos, min_match);
                                }
                                return Some((best_off, best_len));
                            }
                        }
                    }
                }
            }
        }

        let h = hash_for_row_cur(cur64, cur4, min_match, can8);
        let row_idx = (h >> (64 - u32::from(self.row_log))) as usize;
        let tag = ((h >> (56 - u32::from(self.row_log))) & 0xFF) as u8;
        let slots = S::slots(self.row_slots);
        let base = row_idx * slots;
        let bcast = u64::from_ne_bytes([tag; 8]);

        S::scan_row::<M>(
            self,
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            can8,
            row_idx,
            bcast,
            &mut best_off,
            &mut best_len,
            &mut best_score,
        );

        if do_insert {
            if slots == 8 {
                let b = &mut self.row8[row_idx];
                let slot_w = usize::from(b.head.wrapping_sub(1) & 7);
                b.head = slot_w as u8;
                b.tags[slot_w] = tag;
                b.vals[slot_w] = (pos + 1) as u32;
            } else if slots == 16 {
                let b = &mut self.row16[row_idx];
                let slot_w = usize::from(b.head.wrapping_sub(1) & 15);
                b.head = slot_w as u8;
                b.tags[slot_w] = tag;
                b.vals[slot_w] = (pos + 1) as u32;
            } else {
                let mask = (slots - 1) as u8;
                let slot_w = usize::from(self.row_heads[row_idx].wrapping_sub(1) & mask);
                self.row_heads[row_idx] = slot_w as u8;
                self.row_tags[base + slot_w] = tag;
                self.row_vals[base + slot_w] = (pos + 1) as u32;
            }
        }

        if best_len >= 4 {
            Some((best_off, best_len))
        } else {
            None
        }
    }
}

trait RowAccess {
    fn max_dist_at(&self, pos: usize) -> usize;
    fn insert_at<S: RowSlotsPolicy>(&mut self, buf: &[u8], pos: usize, min_match: usize);
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn best_match<M: RowMin5Policy, S: RowSlotsPolicy, const CAN8: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: [u32; 3],
        ll_zero: bool,
        check_rep: bool,
        check_all_reps: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)>;
}

impl RowAccess for MatchTables {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_dist_at(&self, pos: usize) -> usize {
        self.max_dist(pos)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn insert_at<S: RowSlotsPolicy>(&mut self, buf: &[u8], pos: usize, min_match: usize) {
        self.row_insert::<S>(buf, pos, min_match);
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn best_match<M: RowMin5Policy, S: RowSlotsPolicy, const CAN8: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: [u32; 3],
        ll_zero: bool,
        check_rep: bool,
        check_all_reps: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)> {
        self.row_best_match_impl::<S, M>(
            buf,
            pos,
            sufficient_len,
            min_match,
            &rep,
            ll_zero,
            check_rep,
            check_all_reps,
            do_insert,
        )
    }
}

struct RowStatic<'a, const ROW_LOG: u8, const N: usize> {
    buckets: &'a mut [RowBucket16; N],
    win_sz: usize,
}

impl<'a, const ROW_LOG: u8, const N: usize> RowStatic<'a, ROW_LOG, N> {
    #[inline]
    fn try_from_tables(mf: &'a mut MatchTables) -> Option<Self> {
        if mf.dict_len != 0 || mf.row_log != ROW_LOG || mf.row_slots != 16 {
            return None;
        }
        let buckets: &mut [RowBucket16; N] = mf.row16.get_mut(..N)?.try_into().ok()?;
        Some(Self {
            buckets,
            win_sz: mf.window_size,
        })
    }
}

type Row15Static<'a> = RowStatic<'a, 15, 32768>;
type Row16Static<'a> = RowStatic<'a, 16, 65536>;

#[allow(clippy::inline_always)]
#[inline(always)]
fn eval_rep_cand_fast<const CAN8: bool>(
    buf: &[u8],
    cand: usize,
    pos: usize,
    block_end: usize,
    cur64: u64,
    cur4: u32,
) -> usize {
    if CAN8 {
        let diff = read_le64(buf, cand) ^ cur64;
        if (diff as u32) != 0 {
            return 0;
        }
        if diff != 0 {
            return (diff.trailing_zeros() >> 3) as usize;
        }
        if pos + 16 <= block_end {
            let d2 = read_le64(buf, cand + 8) ^ read_le64(buf, pos + 8);
            if d2 != 0 {
                return 8 + (d2.trailing_zeros() >> 3) as usize;
            }
            return 16 + match_len_inline_after8(buf, cand + 16, pos + 16, block_end);
        }
        return 8 + match_len_inline_after8(buf, cand + 8, pos + 8, block_end);
    }
    if read_le32(buf, cand) != cur4 {
        return 0;
    }
    4 + match_len_tail(buf, cand + 4, pos + 4, block_end)
}

impl<const ROW_LOG: u8, const N: usize> RowAccess for RowStatic<'_, ROW_LOG, N> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_dist_at(&self, pos: usize) -> usize {
        pos.min(self.win_sz)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn insert_at<S: RowSlotsPolicy>(&mut self, buf: &[u8], pos: usize, min_match: usize) {
        if pos + 4 <= buf.len() {
            let h = hash_for_row(buf, pos, min_match);
            let r_idx = (h >> (64 - ROW_LOG)) as usize;
            let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
            let b = &mut self.buckets[r_idx];
            let slot = usize::from(b.head.wrapping_sub(1) & 15);
            b.head = slot as u8;
            b.tags[slot] = tag;
            b.vals[slot] = (pos + 1) as u32;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn best_match<M: RowMin5Policy, S: RowSlotsPolicy, const CAN8: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: [u32; 3],
        ll_zero: bool,
        check_rep: bool,
        check_all_reps: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)> {
        let block_end = buf.len();
        if pos + min_match > block_end {
            return None;
        }
        let max_dist = pos.min(self.win_sz);
        if max_dist == 0 {
            if do_insert {
                self.insert_at::<S>(buf, pos, min_match);
            }
            return None;
        }

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_score = 1i32;
        let cur64 = if CAN8 { read_le64(buf, pos) } else { 0 };
        let cur4 = if CAN8 {
            cur64 as u32
        } else {
            read_le32(buf, pos)
        };

        if check_rep {
            if check_all_reps {
                let rep_cands = if ll_zero {
                    [rep[1], rep[2], rep[0].saturating_sub(1)]
                } else {
                    rep
                };
                for r in rep_cands {
                    let off = r as usize;
                    if off > 0 && off <= max_dist {
                        let cand = pos - off;
                        let ml = eval_rep_cand_fast::<CAN8>(buf, cand, pos, block_end, cur64, cur4);
                        if ml >= 4 {
                            let sc = score_match(ml, off, &rep, ll_zero);
                            if sc > best_score {
                                best_score = sc;
                                best_len = ml;
                                best_off = off;
                                if best_len >= sufficient_len {
                                    if do_insert {
                                        let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
                                        let r_idx = (h >> (64 - ROW_LOG)) as usize;
                                        let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
                                        let b = &mut self.buckets[r_idx];
                                        let slot = usize::from(b.head.wrapping_sub(1) & 15);
                                        b.head = slot as u8;
                                        b.tags[slot] = tag;
                                        b.vals[slot] = (pos + 1) as u32;
                                    }
                                    return Some((best_off, best_len));
                                }
                            }
                        }
                    }
                }
            } else {
                let off = if ll_zero { rep[1] } else { rep[0] } as usize;
                if off > 0 && off <= max_dist {
                    let cand = pos - off;
                    let ml = eval_rep_cand_fast::<CAN8>(buf, cand, pos, block_end, cur64, cur4);
                    if ml >= 4 {
                        let sc = score_match(ml, off, &rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                if do_insert {
                                    let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
                                    let r_idx = (h >> (64 - ROW_LOG)) as usize;
                                    let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
                                    let b = &mut self.buckets[r_idx];
                                    let slot = usize::from(b.head.wrapping_sub(1) & 15);
                                    b.head = slot as u8;
                                    b.tags[slot] = tag;
                                    b.vals[slot] = (pos + 1) as u32;
                                }
                                return Some((best_off, best_len));
                            }
                        }
                    }
                }
            }
        }

        let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
        let r_idx = (h >> (64 - ROW_LOG)) as usize;
        let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
        let bcast = u64::from_ne_bytes([tag; 8]);
        let b = &mut self.buckets[r_idx];
        let head = usize::from(b.head) & 15;
        let tags_row = b.tags;

        MatchTables::scan_row_16::<M, CAN8>(
            tags_row,
            &b.vals,
            head,
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            bcast,
            &mut best_off,
            &mut best_len,
            &mut best_score,
        );

        if do_insert {
            let slot_w = head.wrapping_sub(1) & 15;
            b.head = slot_w as u8;
            b.tags[slot_w] = tag;
            b.vals[slot_w] = (pos + 1) as u32;
        }

        if best_len >= 4 {
            Some((best_off, best_len))
        } else {
            None
        }
    }
}

struct RowStatic8<'a, const ROW_LOG: u8, const N: usize> {
    buckets: &'a mut [RowBucket8; N],
    win_sz: usize,
}

type Row15Static8<'a> = RowStatic8<'a, 15, 32768>;

impl<'a, const ROW_LOG: u8, const N: usize> RowStatic8<'a, ROW_LOG, N> {
    #[inline]
    fn try_from_tables(mf: &'a mut MatchTables) -> Option<Self> {
        if mf.dict_len != 0 || mf.row_log != ROW_LOG || mf.row_slots != 8 {
            return None;
        }
        let buckets: &mut [RowBucket8; N] = mf.row8.get_mut(..N)?.try_into().ok()?;
        Some(Self {
            buckets,
            win_sz: mf.window_size,
        })
    }
}

impl<const ROW_LOG: u8, const N: usize> RowAccess for RowStatic8<'_, ROW_LOG, N> {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_dist_at(&self, pos: usize) -> usize {
        pos.min(self.win_sz)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn insert_at<S: RowSlotsPolicy>(&mut self, buf: &[u8], pos: usize, min_match: usize) {
        if pos + 4 <= buf.len() {
            let h = hash_for_row(buf, pos, min_match);
            let r_idx = (h >> (64 - ROW_LOG)) as usize;
            let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
            let b = &mut self.buckets[r_idx];
            let slot = usize::from(b.head.wrapping_sub(1) & 7);
            b.head = slot as u8;
            b.tags[slot] = tag;
            b.vals[slot] = (pos + 1) as u32;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn best_match<M: RowMin5Policy, S: RowSlotsPolicy, const CAN8: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: [u32; 3],
        ll_zero: bool,
        check_rep: bool,
        check_all_reps: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)> {
        let block_end = buf.len();
        if pos + min_match > block_end {
            return None;
        }
        let max_dist = pos.min(self.win_sz);
        if max_dist == 0 {
            if do_insert {
                self.insert_at::<S>(buf, pos, min_match);
            }
            return None;
        }

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_score = 1i32;
        let cur64 = if CAN8 { read_le64(buf, pos) } else { 0 };
        let cur4 = if CAN8 {
            cur64 as u32
        } else {
            read_le32(buf, pos)
        };

        if check_rep {
            if check_all_reps {
                let rep_cands = if ll_zero {
                    [rep[1], rep[2], rep[0].saturating_sub(1)]
                } else {
                    rep
                };
                for r in rep_cands {
                    let off = r as usize;
                    if off > 0 && off <= max_dist {
                        let cand = pos - off;
                        let ml = eval_rep_cand_fast::<CAN8>(buf, cand, pos, block_end, cur64, cur4);
                        if ml >= 4 {
                            let sc = score_match(ml, off, &rep, ll_zero);
                            if sc > best_score {
                                best_score = sc;
                                best_len = ml;
                                best_off = off;
                                if best_len >= sufficient_len {
                                    if do_insert {
                                        let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
                                        let r_idx = (h >> (64 - ROW_LOG)) as usize;
                                        let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
                                        let b = &mut self.buckets[r_idx];
                                        let slot = usize::from(b.head.wrapping_sub(1) & 7);
                                        b.head = slot as u8;
                                        b.tags[slot] = tag;
                                        b.vals[slot] = (pos + 1) as u32;
                                    }
                                    return Some((best_off, best_len));
                                }
                            }
                        }
                    }
                }
            } else {
                let off = if ll_zero { rep[1] } else { rep[0] } as usize;
                if off > 0 && off <= max_dist {
                    let cand = pos - off;
                    let ml = eval_rep_cand_fast::<CAN8>(buf, cand, pos, block_end, cur64, cur4);
                    if ml >= 4 {
                        let sc = score_match(ml, off, &rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                if do_insert {
                                    let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
                                    let r_idx = (h >> (64 - ROW_LOG)) as usize;
                                    let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
                                    let b = &mut self.buckets[r_idx];
                                    let slot = usize::from(b.head.wrapping_sub(1) & 7);
                                    b.head = slot as u8;
                                    b.tags[slot] = tag;
                                    b.vals[slot] = (pos + 1) as u32;
                                }
                                return Some((best_off, best_len));
                            }
                        }
                    }
                }
            }
        }

        let h = hash_for_row_cur(cur64, cur4, min_match, CAN8);
        let r_idx = (h >> (64 - ROW_LOG)) as usize;
        let tag = ((h >> (56 - ROW_LOG)) & 0xFF) as u8;
        let bcast = u64::from_ne_bytes([tag; 8]);
        let b = &mut self.buckets[r_idx];
        let head = usize::from(b.head) & 7;
        let tags_row = b.tags;

        MatchTables::scan_row_8::<M, CAN8>(
            tags_row,
            &b.vals,
            head,
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            bcast,
            &mut best_off,
            &mut best_len,
            &mut best_score,
        );

        if do_insert {
            let slot_w = head.wrapping_sub(1) & 7;
            b.head = slot_w as u8;
            b.tags[slot_w] = tag;
            b.vals[slot_w] = (pos + 1) as u32;
        }

        if best_len >= 4 {
            Some((best_off, best_len))
        } else {
            None
        }
    }
}

impl MatchTables {
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn bt_insert_and_find<const USE_H3: bool, const CMP_CAP: usize, const ALLOW_M4: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_depth: usize,
        sufficient_len: usize,
        out_matches: &mut Vec<(u32, u32)>,
    ) {
        out_matches.clear();
        let max_dist = self.max_dist(pos);
        if max_dist == 0 || pos + 3 > block_end {
            return;
        }
        let min_allowed = pos - max_dist;

        let mut best_len = 0usize;
        let mut best_off = u32::MAX;
        if USE_H3 {
            // 3-byte quick match check for short offsets <= 64K.
            let h3 = hash3(buf, pos, 15);
            let c3 = self.head3[h3];
            self.head3[h3] = (pos + 1) as u32;
            if c3 != 0 {
                let cand = (c3 - 1) as usize;
                if cand >= min_allowed
                    && cand < pos
                    && pos - cand <= 65536
                    && buf[cand..cand + 3] == buf[pos..pos + 3]
                {
                    let off = (pos - cand) as u32;
                    let ml = if pos + 3 < block_end && buf[cand + 3] == buf[pos + 3] {
                        4 + match_len_inline_after8(buf, cand + 4, pos + 4, block_end)
                    } else {
                        3
                    };
                    best_len = ml;
                    best_off = off;
                    out_matches.push((ml as u32, off));
                }
            }
        }

        if pos + 4 > block_end {
            return;
        }
        let h4 = if !USE_H3 && !ALLOW_M4 && pos + 8 <= buf.len() {
            hash5_val(read_le64(buf, pos), self.hash_log)
        } else {
            hash4(buf, pos, self.hash_log)
        };
        let min_emit = if USE_H3 || ALLOW_M4 { 4 } else { 5 };
        let mut cur = self.head[h4];
        self.head[h4] = (pos + 1) as u32;

        let mut left_slot = (pos & self.bt_mask) * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let match_cap = block_end - pos;
        let cmp_cap = (buf.len() - pos).min(CMP_CAP);
        let max_cmp = (buf.len() - pos).min(match_cap.max(CMP_CAP));
        let min_bt_idx = pos.saturating_sub(self.bt_cap - 1);

        let can_splice = buf.len() - pos >= CMP_CAP;
        for _ in 0..max_depth {
            if cur == 0 {
                break;
            }
            let cand = (cur - 1) as usize;
            if cand < min_allowed || cand < min_bt_idx || cand >= pos {
                break;
            }
            let mut len = len_left.min(len_right);
            let mut is_lt = false;
            let mut have_words = false;
            let mut w_cand = 0u64;
            let mut w_pos = 0u64;
            if len + 8 <= max_cmp {
                w_cand = read_le64(buf, cand + len);
                w_pos = read_le64(buf, pos + len);
                let diff = w_cand ^ w_pos;
                if diff != 0 {
                    len += (diff.trailing_zeros() >> 3) as usize;
                    have_words = true;
                } else {
                    len += 8 + match_len_inline_after8(
                        buf,
                        cand + len + 8,
                        pos + len + 8,
                        pos + max_cmp,
                    );
                }
            } else if len < max_cmp && buf[cand + len] == buf[pos + len] {
                len +=
                    1 + match_len_inline_after8(buf, cand + len + 1, pos + len + 1, pos + max_cmp);
            }
            let emit_len = len.min(match_cap);
            let off32 = (pos - cand) as u32;
            if emit_len >= min_emit
                && (emit_len > best_len || (emit_len == best_len && off32 < best_off))
            {
                debug_assert_eq!(
                    &buf[cand..cand + emit_len],
                    &buf[pos..pos + emit_len],
                    "bt match mismatch at pos={pos} cand={cand} len={emit_len} len_left={len_left} len_right={len_right}"
                );
                if emit_len == best_len {
                    if let Some(last) = out_matches.last_mut() {
                        last.1 = off32;
                    }
                    best_off = off32;
                } else {
                    best_len = emit_len;
                    best_off = off32;
                    out_matches.push((emit_len as u32, off32));
                }
                if emit_len >= sufficient_len {
                    if len >= CMP_CAP && can_splice {
                        let cand_base = (cand & self.bt_mask) * 2;
                        self.bt[left_slot] = self.bt[cand_base];
                        self.bt[right_slot] = self.bt[cand_base + 1];
                    } else {
                        self.bt[left_slot] = 0;
                        self.bt[right_slot] = 0;
                    }
                    return;
                }
            }
            let cand_base = (cand & self.bt_mask) * 2;
            let len_tree = len.min(CMP_CAP);
            if len >= cmp_cap {
                if len >= CMP_CAP && can_splice {
                    self.bt[left_slot] = self.bt[cand_base];
                    self.bt[right_slot] = self.bt[cand_base + 1];
                } else {
                    self.bt[left_slot] = 0;
                    self.bt[right_slot] = 0;
                }
                return;
            }
            if have_words {
                is_lt = w_cand.swap_bytes() < w_pos.swap_bytes();
            } else if len < max_cmp {
                is_lt = buf[cand + len] < buf[pos + len];
            }
            if is_lt {
                self.bt[left_slot] = cur;
                left_slot = cand_base + 1;
                cur = self.bt[left_slot];
                len_left = len_tree;
            } else {
                self.bt[right_slot] = cur;
                right_slot = cand_base;
                cur = self.bt[right_slot];
                len_right = len_tree;
            }
        }
        self.bt[left_slot] = 0;
        self.bt[right_slot] = 0;
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn bt_insert_only<const USE_H3: bool, const CMP_CAP: usize, const ALLOW_M4: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        max_depth: usize,
    ) {
        if pos + 4 > buf.len() {
            return;
        }
        if USE_H3 {
            let h3 = hash3(buf, pos, 15);
            self.head3[h3] = (pos + 1) as u32;
        }
        let min_allowed = pos - self.max_dist(pos);
        let h4 = if !USE_H3 && !ALLOW_M4 && pos + 8 <= buf.len() {
            hash5_val(read_le64(buf, pos), self.hash_log)
        } else {
            hash4(buf, pos, self.hash_log)
        };
        let mut cur = self.head[h4];
        self.head[h4] = (pos + 1) as u32;

        let mut left_slot = (pos & self.bt_mask) * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let max_cmp = (buf.len() - pos).min(CMP_CAP);
        let min_bt_idx = pos.saturating_sub(self.bt_cap - 1);

        for _ in 0..max_depth {
            if cur == 0 {
                break;
            }
            let cand = (cur - 1) as usize;
            if cand < min_allowed || cand < min_bt_idx || cand >= pos {
                break;
            }
            let mut len = len_left.min(len_right);
            let mut reg_lt: Option<bool> = None;
            if len + 8 <= max_cmp {
                let w_cand = read_le64(buf, cand + len);
                let w_pos = read_le64(buf, pos + len);
                let diff = w_cand ^ w_pos;
                if diff != 0 {
                    let tz = diff.trailing_zeros();
                    len += (tz >> 3) as usize;
                    let sh = tz & 0x38;
                    reg_lt = Some(((w_cand >> sh) as u8) < ((w_pos >> sh) as u8));
                } else {
                    len += 8 + match_len_inline_after8(
                        buf,
                        cand + len + 8,
                        pos + len + 8,
                        pos + max_cmp,
                    );
                }
            } else if len < max_cmp && buf[cand + len] == buf[pos + len] {
                len +=
                    1 + match_len_inline_after8(buf, cand + len + 1, pos + len + 1, pos + max_cmp);
            }
            let cand_base = (cand & self.bt_mask) * 2;
            if len >= max_cmp {
                if len >= CMP_CAP && buf.len() - pos >= CMP_CAP {
                    self.bt[left_slot] = self.bt[cand_base];
                    self.bt[right_slot] = self.bt[cand_base + 1];
                } else {
                    self.bt[left_slot] = 0;
                    self.bt[right_slot] = 0;
                }
                return;
            } else if reg_lt.unwrap_or_else(|| buf[cand + len] < buf[pos + len]) {
                self.bt[left_slot] = cur;
                left_slot = cand_base + 1;
                cur = self.bt[left_slot];
                len_left = len;
            } else {
                self.bt[right_slot] = cur;
                right_slot = cand_base;
                cur = self.bt[right_slot];
                len_right = len;
            }
        }
        self.bt[left_slot] = 0;
        self.bt[right_slot] = 0;
    }

    fn seed_range(&mut self, buf: &[u8], start: usize, end: usize, strategy: Strategy) {
        let limit = end.min(buf.len());
        let mut p = start;
        match strategy {
            Strategy::FastSkip { .. } | Strategy::Fast { .. } => {
                while p + 4 <= limit {
                    let h = hash4(buf, p, self.hash_log);
                    self.head[h] = (p + 1) as u32;
                    p += 1;
                }
            }
            Strategy::DoubleFast { .. } => {
                while p + 8 <= limit {
                    let hs = hash4(buf, p, self.short_log);
                    self.head[hs] = (p + 1) as u32;
                    let hl = hash8(buf, p, self.hash_log);
                    self.head8[hl] = (p + 1) as u32;
                    p += 1;
                }
                while p + 4 <= limit {
                    let hs = hash4(buf, p, self.short_log);
                    self.head[hs] = (p + 1) as u32;
                    p += 1;
                }
            }
            Strategy::RowGreedy { min_match, .. } | Strategy::RowLazy { min_match, .. } => {
                while p + 4 <= limit {
                    if self.row_slots == 8 {
                        self.row_insert::<RowSlots8>(buf, p, min_match);
                    } else if self.row_slots == 16 {
                        self.row_insert::<RowSlots16>(buf, p, min_match);
                    } else {
                        self.row_insert::<RowSlotsWide>(buf, p, min_match);
                    }
                    p += 1;
                }
            }
            Strategy::BtLazy2 { max_depth, .. } => {
                let mut dummy = Vec::new();
                while p + 4 <= limit {
                    self.bt_insert_and_find::<false, 128, false>(
                        buf,
                        p,
                        limit,
                        max_depth.min(4),
                        128,
                        &mut dummy,
                    );
                    p += 1;
                }
            }
            Strategy::BtOpt { max_depth, .. } => {
                let mut dummy = Vec::new();
                while p + 4 <= limit {
                    self.bt_insert_and_find::<true, 512, false>(
                        buf,
                        p,
                        limit,
                        max_depth.min(4),
                        128,
                        &mut dummy,
                    );
                    p += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn bt_best_at<
        const USE_H3: bool,
        const CMP_CAP: usize,
        const ALLOW_M4: bool,
        const SKEW_SC: bool,
    >(
        &mut self,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_depth: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        tmp_matches: &mut Vec<(u32, u32)>,
    ) -> Option<(usize, usize)> {
        self.bt_insert_and_find::<USE_H3, CMP_CAP, ALLOW_M4>(
            buf,
            pos,
            block_end,
            max_depth,
            sufficient_len,
            tmp_matches,
        );
        let mut best_off = 0usize;
        let mut best_len = 0usize;
        let mut best_score = if SKEW_SC { 0i32 } else { i32::MIN };
        let m4_cap = if ALLOW_M4 { 16384 } else { 65536 };
        for &(ml_u32, off_u32) in tmp_matches.iter() {
            let ml = ml_u32 as usize;
            let off = off_u32 as usize;
            let sc = if SKEW_SC {
                score_match_skew(ml, off, rep, ll_zero)
            } else {
                score_match(ml, off, rep, ll_zero)
            };
            if (ml == 3 && sc <= 3) || (ml == 4 && off > m4_cap && sc < 15) {
                continue;
            }
            if sc > best_score {
                best_score = sc;
                best_len = ml;
                best_off = off;
            }
        }
        if best_len >= 3 {
            Some((best_off, best_len))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct DpNode {
    cost: u32,
    prev: u32,
    match_off: u32,
    litlen: u32,
    rep: [u32; 3],
}

#[derive(Default)]
struct OptimalScratch {
    cand_lens: Vec<u32>,
    cand_offs: Vec<u32>,
    cand_ranges: Vec<(u32, u32)>,
    skip_match: Vec<(u16, u32)>,
    tmp_matches: Vec<(u32, u32)>,
    dp: Vec<DpNode>,
    chosen: Vec<(u32, u32, u32)>,
}

struct CostModel {
    lits: [u32; 256],
    ll: [u32; LL_MAX_CODE + 1],
    ml: [u32; ML_MAX_CODE + 1],
    of: [u32; OF_MAX_CODE + 1],
    ll_lut: [u32; 64],
    ml_lut: [u32; 131],
    of_lut: [u32; 256],
}

fn log2_q8(val: u32) -> u32 {
    let v = val.max(1);
    let hb = v.ilog2();
    let frac = if hb == 0 {
        0
    } else {
        ((v - (1u32 << hb)) << 8) >> hb
    };
    (hb << 8) + frac
}

impl CostModel {
    fn build_luts(&mut self) {
        for i in 0..64 {
            let (code, _, extra_bits) = encode_ll(i as u32);
            self.ll_lut[i] = self.ll[usize::from(code)] + (u32::from(extra_bits) << 8);
        }
        for i in 0..131 {
            let (code, _, extra_bits) = encode_ml(i as u32);
            self.ml_lut[i] = self.ml[usize::from(code)] + (u32::from(extra_bits) << 8);
        }
        for i in 1..256 {
            let (code, _, extra_bits) = encode_offset_value(i as u32);
            self.of_lut[i] = self.of[usize::from(code)] + (u32::from(extra_bits) << 8);
        }
    }

    fn init_from_block(block: &[u8], min_lit_q8: u32) -> Self {
        let mut counts = [0u32; 256];
        for &b in block {
            counts[usize::from(b)] += 1;
        }
        let total_log = log2_q8(block.len().max(1) as u32);
        let mut lits = [8 * 256u32; 256];
        for (i, &c) in counts.iter().enumerate() {
            let p = total_log.saturating_sub(log2_q8(c.max(1)));
            lits[i] = p.clamp(min_lit_q8, 12 * 256);
        }

        let mut ll = [0u32; LL_MAX_CODE + 1];
        for (i, &n) in PREDEFINED_LL_NORM.iter().enumerate() {
            let w = n.unsigned_abs().max(1) as u32;
            ll[i] = (6u32 << 8).saturating_sub(log2_q8(w));
        }

        let mut ml = [0u32; ML_MAX_CODE + 1];
        for (i, &n) in PREDEFINED_ML_NORM.iter().enumerate() {
            let w = n.unsigned_abs().max(1) as u32;
            ml[i] = (6u32 << 8).saturating_sub(log2_q8(w));
        }

        let mut of = [0u32; OF_MAX_CODE + 1];
        for (i, &n) in PREDEFINED_OF_NORM.iter().enumerate() {
            let w = n.unsigned_abs().max(1) as u32;
            of[i] = (5u32 << 8).saturating_sub(log2_q8(w));
        }
        for p in &mut of[PREDEFINED_OF_NORM.len()..] {
            *p = 6 << 8;
        }

        let mut m = Self {
            lits,
            ll,
            ml,
            of,
            ll_lut: [0; 64],
            ml_lut: [0; 131],
            of_lut: [0; 256],
        };
        m.build_luts();
        m
    }

    fn refine_from_seqs(
        &mut self,
        seqs: &[Sequence],
        literals: &[u8],
        initial_rep: [u32; 3],
        min_lit_q8: u32,
    ) {
        if !literals.is_empty() {
            let mut lcounts = [0u32; 256];
            for &b in literals {
                lcounts[usize::from(b)] += 1;
            }
            let total_log = log2_q8(literals.len().max(1) as u32);
            for (i, &c) in lcounts.iter().enumerate() {
                let p = total_log.saturating_sub(log2_q8(c.max(1)));
                self.lits[i] = p.clamp(min_lit_q8, 12 * 256);
            }
        }
        if seqs.is_empty() {
            return;
        }
        let mut ll_c = [1u32; LL_MAX_CODE + 1];
        let mut of_c = [1u32; OF_MAX_CODE + 1];
        let mut ml_c = [1u32; ML_MAX_CODE + 1];
        let mut rep = initial_rep;
        for s in seqs {
            ll_c[usize::from(encode_ll(s.lit_length).0)] += 2;
            ml_c[usize::from(encode_ml(s.match_length).0)] += 2;
            let ov = encode_offset_with_rep(s.offset, s.lit_length, &mut rep);
            of_c[usize::from(encode_offset_value(ov).0)] += 2;
        }
        let ll_tot = log2_q8(ll_c.iter().sum());
        let of_tot = log2_q8(of_c.iter().sum());
        let ml_tot = log2_q8(ml_c.iter().sum());
        for (i, &c) in ll_c.iter().enumerate() {
            self.ll[i] = ll_tot.saturating_sub(log2_q8(c)).min(7 << 8);
        }
        for (i, &c) in of_c.iter().enumerate() {
            self.of[i] = of_tot.saturating_sub(log2_q8(c)).min(12 << 8);
        }
        for (i, &c) in ml_c.iter().enumerate() {
            self.ml[i] = ml_tot.saturating_sub(log2_q8(c)).min(12 << 8);
        }
        self.build_luts();
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn ll_cost(&self, ll: u32) -> u32 {
        if ll < 64 {
            return self.ll_lut[ll as usize];
        }
        let (code, _, extra_bits) = encode_ll(ll);
        self.ll[usize::from(code)] + (u32::from(extra_bits) << 8)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn ml_cost(&self, ml: u32) -> u32 {
        if ml < 131 {
            return self.ml_lut[ml as usize];
        }
        let (code, _, extra_bits) = encode_ml(ml);
        self.ml[usize::from(code)] + (u32::from(extra_bits) << 8)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn off_val_cost(&self, off_val: u32) -> u32 {
        if off_val < 256 {
            return self.of_lut[off_val as usize];
        }
        let (code, _, extra_bits) = encode_offset_value(off_val);
        self.of[usize::from(code)] + (u32::from(extra_bits) << 8)
    }
}

#[inline]
fn eval_rep_offset(offset: u32, lit_length: u32, rep: &[u32; 3]) -> (u32, [u32; 3]) {
    let mut nr = *rep;
    let ov = encode_offset_with_rep(offset, lit_length, &mut nr);
    (ov, nr)
}

fn find_sequences_fast_skip(
    buf: &[u8],
    span: BlockSpan,
    step: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    let block_start = span.start;
    let block_end = span.end;
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;

    while pos + 4 <= block_end {
        let h = hash4(buf, pos, mf.hash_log);
        let cur = mf.head[h];
        mf.head[h] = (pos + 1) as u32;
        let max_dist = mf.max_dist(pos);
        if cur != 0 {
            let cand = (cur - 1) as usize;
            if cand < pos && pos - cand <= max_dist && read_le32(buf, cand) == read_le32(buf, pos) {
                let len = match_len4(buf, cand, pos, block_end);
                let off = pos - cand;
                let ll = (pos - anchor) as u32;
                literals.extend_from_slice(&buf[anchor..pos]);
                seqs.push(Sequence {
                    lit_length: ll,
                    match_length: len as u32,
                    offset: off as u32,
                });
                encode_offset_with_rep(off as u32, ll, &mut rep);
                pos += len;
                anchor = pos;
                continue;
            }
        }
        pos += step.min(block_end - pos);
    }
    literals.extend_from_slice(&buf[anchor..block_end]);
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn match_len_inline_after8(buf: &[u8], cand8: usize, pos8: usize, limit: usize) -> usize {
    let ps = &buf[pos8..limit];
    let cs = &buf[cand8..cand8 + ps.len()];
    let mut matched = 0usize;
    if ps.len() >= 8 {
        let va = u64::from_le_bytes(cs[0..8].try_into().unwrap());
        let vb = u64::from_le_bytes(ps[0..8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return (diff.trailing_zeros() >> 3) as usize;
        }
        matched = 8;
        while matched + 32 <= ps.len() {
            let c32: &[u8; 32] = (&cs[matched..matched + 32]).try_into().unwrap();
            let p32: &[u8; 32] = (&ps[matched..matched + 32]).try_into().unwrap();
            if c32 == p32 {
                matched += 32;
                continue;
            }
            break;
        }
    }
    while matched + 8 <= ps.len() {
        let va = u64::from_le_bytes(cs[matched..matched + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(ps[matched..matched + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return matched + (diff.trailing_zeros() >> 3) as usize;
        }
        matched += 8;
    }
    while matched < ps.len() && cs[matched] == ps[matched] {
        matched += 1;
    }
    matched
}

#[cold]
#[inline(never)]
fn copy_long_literals(dst: &mut [u8], wp: usize, src: &[u8]) {
    dst[wp..wp + src.len()].copy_from_slice(src);
}

struct MatchOut<'a> {
    lit_dst: &'a mut [u8],
    lit_wp: usize,
    seq_dst: &'a mut [Sequence],
    off_dst: &'a mut [u32],
    seq_wp: usize,
}

#[allow(clippy::inline_always)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_match_out(
    buf: &[u8],
    anchor: usize,
    mstart: usize,
    ml: usize,
    off: usize,
    mut rep: [u32; 3],
    out: &mut MatchOut<'_>,
) -> [u32; 3] {
    emit_match_to_slices(
        buf,
        anchor,
        mstart,
        ml,
        off,
        &mut rep,
        out.lit_dst,
        &mut out.lit_wp,
        out.seq_dst,
        out.off_dst,
        &mut out.seq_wp,
    );
    rep
}

#[allow(clippy::inline_always)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_match_to_slices(
    buf: &[u8],
    anchor: usize,
    mstart: usize,
    ml: usize,
    off: usize,
    rep: &mut [u32; 3],
    lit_dst: &mut [u8],
    lit_wp: &mut usize,
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
    seq_wp: &mut usize,
) {
    let ll = mstart - anchor;
    if ll > 0 {
        let wp = *lit_wp;
        if ll <= 16 && anchor + 16 <= buf.len() && wp + 16 <= lit_dst.len() {
            let src16: [u8; 16] = buf[anchor..anchor + 16].try_into().unwrap();
            lit_dst[wp..wp + 16].copy_from_slice(&src16);
        } else if ll <= 32 && anchor + 32 <= buf.len() && wp + 32 <= lit_dst.len() {
            let src32: [u8; 32] = buf[anchor..anchor + 32].try_into().unwrap();
            lit_dst[wp..wp + 32].copy_from_slice(&src32);
        } else {
            copy_long_literals(lit_dst, wp, &buf[anchor..mstart]);
        }
        *lit_wp = wp + ll;
    }
    let swp = *seq_wp;
    if swp < seq_dst.len() && swp < off_vals_dst.len() {
        let off32 = off as u32;
        seq_dst[swp] = Sequence {
            lit_length: ll as u32,
            match_length: ml as u32,
            offset: off32,
        };
        let ov = if ll > 0 {
            if off32 == rep[0] {
                1
            } else if off32 == rep[1] {
                rep[1] = rep[0];
                rep[0] = off32;
                2
            } else if off32 == rep[2] {
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off32;
                3
            } else {
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off32;
                off32.saturating_add(3)
            }
        } else if off32 == rep[1] {
            rep[1] = rep[0];
            rep[0] = off32;
            1
        } else if off32 == rep[2] {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off32;
            2
        } else if off32 == rep[0].saturating_sub(1) {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off32;
            3
        } else {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off32;
            off32.saturating_add(3)
        };
        off_vals_dst[swp] = ov;
        *seq_wp = swp + 1;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn extend_back_fast(
    buf: &[u8],
    anchor: usize,
    min_c: usize,
    mstart: &mut usize,
    cand: &mut usize,
    ml: &mut usize,
) {
    let m = *mstart;
    let c = *cand;
    if m > anchor && c > min_c && m <= buf.len() && c <= m && buf[m - 1] == buf[c - 1] {
        let lim = (m - anchor).min(c - min_c);
        let ms = &buf[m - lim..m];
        let cs = &buf[c - lim..c];
        let mut back = 1usize;
        while back < lim && ms[lim - 1 - back] == cs[lim - 1 - back] {
            back += 1;
        }
        *mstart = m - back;
        *cand = c - back;
        *ml += back;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn calc_min_allowed(no_dict: bool, pos: usize, dict_len: usize, win_sz: usize) -> usize {
    if no_dict {
        pos.saturating_sub(win_sz)
    } else if pos.saturating_sub(dict_len) <= win_sz {
        0
    } else {
        pos - win_sz
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn pick_hash_log(compile_log: u8, rt_log: u8) -> u8 {
    if compile_log > 0 { compile_log } else { rt_log }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn pick_step_shift(compile_shift: u32, rt_shift: u32) -> u32 {
    if compile_shift > 0 {
        compile_shift
    } else {
        rt_shift
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_hash_mask(h: usize, mask: usize, compile_log: u8) -> usize {
    if compile_log == 0 {
        h & mask
    } else {
        h & ((1usize << compile_log) - 1)
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn hash_n_full(min_match: usize, v: u64) -> u64 {
    match min_match {
        4 => u64::from((v as u32).wrapping_mul(0x9E37_79B1)) << 32,
        5 => (v << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629),
        6 => (v << 16).wrapping_mul(0xCF1B_BCDC_BB7A_5629),
        _ => (v << 8).wrapping_mul(0xCF1B_BCDC_BB7A_5629),
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn fast_search_step(step_shift: u32, dist: usize) -> usize {
    1 + (dist >> step_shift)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn fast_do_post_match(min_match: usize, step_shift_c: u32, hash_log_c: u8) -> bool {
    (step_shift_c < 6
        && min_match <= 5
        && !(min_match == 5 && (step_shift_c == 5 || (step_shift_c == 4 && hash_log_c <= 15))))
        || (min_match == 7 && step_shift_c == 5)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn step_shift_c_allows_rep(min_match: usize, step_shift_c: u32, _hash_log_c: u8) -> bool {
    step_shift_c < 6 || min_match >= 6
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn fast_insert_pos<H: FastHitPolicy, T: TagPolicy, const HASH_LOG_C: u8>(
    head: &mut [u32],
    buf: &[u8],
    pt: usize,
    limit8: usize,
    hash_log: u8,
    hmask: usize,
) {
    let hv = hash_n_full(H::MIN_M, read_le64(buf, pt.min(limit8)));
    let ht = apply_hash_mask(
        (hv >> (64 - u32::from(hash_log))) as usize,
        hmask,
        HASH_LOG_C,
    );
    let tag = (((hv >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
    head[ht] = T::store(tag, pt);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_fast_tail(
    buf: &[u8],
    min_match: usize,
    hash_log: u8,
    step_shift: u32,
    no_dict: bool,
    dict_len: usize,
    win_sz: usize,
    head: &mut [u32],
    pos_io: &mut usize,
    anchor_io: &mut usize,
    rep: &mut [u32; 3],
    lit_dst: &mut [u8],
    lit_wp: &mut usize,
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
    seq_wp: &mut usize,
) {
    let block_end = buf.len();
    let hmask = head.len() - 1;
    let mut pos = *pos_io;
    let mut anchor = *anchor_io;
    while let Some(cur_chunk) = buf.get(pos..).and_then(|s| s.first_chunk::<8>()) {
        let cur64 = u64::from_le_bytes(*cur_chunk);
        let h = hash_n_val(min_match, cur64, hash_log) & hmask;
        let cur = head[h];
        head[h] = (pos + 1) as u32;
        if cur != 0 {
            let mut cand = (cur - 1) as usize;
            let in_window = cand < pos && cand >= calc_min_allowed(no_dict, pos, dict_len, win_sz);
            if in_window
                && let Some(cand_chunk) = buf.get(cand..).and_then(|s| s.first_chunk::<8>())
            {
                let cand64 = u64::from_le_bytes(*cand_chunk);
                let diff = cand64 ^ cur64;
                #[allow(clippy::verbose_bit_mask)]
                let hit = match min_match {
                    4 => (diff as u32) == 0,
                    5 => (diff & 0x00FF_FFFF_FFFF) == 0,
                    6 => (diff & 0xFFFF_FFFF_FFFF) == 0,
                    _ => (diff << 8) == 0,
                };
                if hit {
                    let mut ml = if diff != 0 {
                        (diff.trailing_zeros() >> 3) as usize
                    } else {
                        8 + match_len_tail(buf, cand + 8, pos + 8, block_end)
                    };
                    let mut mstart = pos;
                    if mstart > anchor && cand > 0 {
                        let min_c = calc_min_allowed(no_dict, mstart, dict_len, win_sz);
                        extend_back_fast(buf, anchor, min_c, &mut mstart, &mut cand, &mut ml);
                    }
                    emit_match_to_slices(
                        buf,
                        anchor,
                        mstart,
                        ml,
                        mstart - cand,
                        rep,
                        lit_dst,
                        lit_wp,
                        seq_dst,
                        off_dst,
                        seq_wp,
                    );
                    pos = mstart + ml;
                    anchor = pos;
                    continue;
                }
            }
        }
        pos += fast_search_step(step_shift, pos - anchor);
    }
    *pos_io = pos;
    *anchor_io = anchor;
}

trait DictPolicy {
    const IS_NO_DICT: bool;
    fn min_back_fast(pos: usize, dict_len: usize, win_sz: usize) -> usize;
    fn min_back_win(pos: usize, dict_len: usize, win_sz: usize) -> usize;
    fn max_d(pos: usize, dict_len: usize, win_sz: usize) -> usize;
    fn in_window(c: usize, pos: usize, dict_len: usize, win_sz: usize) -> bool;
    fn clamp_cand(cand: usize, limit: usize) -> usize;
    fn eq0_ml(buf: &[u8], cand_c: usize, cand: usize, pos: usize, block_end: usize) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn dispatch_fast_v3<
        H: FastHitPolicy,
        R: FastRepPolicy,
        const HASH_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3])
    where
        Self: Sized;
    #[allow(clippy::too_many_arguments)]
    fn dispatch_double_fast_v3<
        M: DfMinPolicy,
        R: DfRep0Policy,
        const SHORT_LOG_C: u8,
        const LONG_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        short_log_rt: u8,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3])
    where
        Self: Sized;
}

struct NoDict;
impl DictPolicy for NoDict {
    const IS_NO_DICT: bool = true;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn min_back_fast(_pos: usize, _dict_len: usize, _win_sz: usize) -> usize {
        0
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn min_back_win(pos: usize, _dict_len: usize, win_sz: usize) -> usize {
        pos.saturating_sub(win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_d(pos: usize, _dict_len: usize, win_sz: usize) -> usize {
        pos.min(win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn in_window(c: usize, pos: usize, _dict_len: usize, win_sz: usize) -> bool {
        c < pos && pos - c <= win_sz
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clamp_cand(cand: usize, limit: usize) -> usize {
        cand.min(limit)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn eq0_ml(buf: &[u8], cand_c: usize, cand: usize, pos: usize, block_end: usize) -> usize {
        let cur_hi = read_le64(buf, pos + 8);
        let cand_hi = read_le64(buf, cand_c + 8);
        let d2 = cand_hi ^ cur_hi;
        if d2 != 0 {
            8 + (d2.trailing_zeros() >> 3) as usize
        } else {
            16 + match_len_inline_after8(buf, cand + 16, pos + 16, block_end)
        }
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn dispatch_fast_v3<
        H: FastHitPolicy,
        R: FastRepPolicy,
        const HASH_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3]) {
        let hash_log = pick_hash_log(HASH_LOG_C, mf.hash_log);
        if span.end < (1 << 24) && hash_log <= 18 {
            crate::dispatch_v3!(
                level,
                (
                    buf,
                    span,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                ),
                |(buf, span, step_shift_rt, mf, initial_rep, lit_dst, seq_dst, off_dst)| {
                    find_sequences_fast_loop_impl::<H, NoDict, WithTag, R, HASH_LOG_C, STEP_SHIFT_C>(
                        buf,
                        span,
                        step_shift_rt,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_dst,
                    )
                }
            )
        } else {
            crate::dispatch_v3!(
                level,
                (
                    buf,
                    span,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                ),
                |(buf, span, step_shift_rt, mf, initial_rep, lit_dst, seq_dst, off_dst)| {
                    find_sequences_fast_loop_impl::<H, NoDict, NoTag, R, HASH_LOG_C, STEP_SHIFT_C>(
                        buf,
                        span,
                        step_shift_rt,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_dst,
                    )
                }
            )
        }
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn dispatch_double_fast_v3<
        M: DfMinPolicy,
        R: DfRep0Policy,
        const SHORT_LOG_C: u8,
        const LONG_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        short_log_rt: u8,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3]) {
        let short_log = pick_hash_log(SHORT_LOG_C, short_log_rt);
        let long_log = pick_hash_log(LONG_LOG_C, mf.hash_log);
        if span.end < (1 << 24) && short_log <= 18 && long_log <= 18 {
            crate::dispatch_v3!(
                level,
                (
                    buf,
                    span,
                    short_log_rt,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                ),
                |(
                    buf,
                    span,
                    short_log_rt,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                )| {
                    find_sequences_double_fast_loop_impl::<
                        M,
                        NoDict,
                        WithTag,
                        R,
                        SHORT_LOG_C,
                        LONG_LOG_C,
                        STEP_SHIFT_C,
                    >(
                        buf,
                        span,
                        short_log_rt,
                        step_shift_rt,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_dst,
                    )
                }
            )
        } else {
            crate::dispatch_v3!(
                level,
                (
                    buf,
                    span,
                    short_log_rt,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                ),
                |(
                    buf,
                    span,
                    short_log_rt,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                )| {
                    find_sequences_double_fast_loop_impl::<
                        M,
                        NoDict,
                        NoTag,
                        R,
                        SHORT_LOG_C,
                        LONG_LOG_C,
                        STEP_SHIFT_C,
                    >(
                        buf,
                        span,
                        short_log_rt,
                        step_shift_rt,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_dst,
                    )
                }
            )
        }
    }
}

struct WithDict;
impl DictPolicy for WithDict {
    const IS_NO_DICT: bool = false;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn min_back_fast(pos: usize, dict_len: usize, win_sz: usize) -> usize {
        calc_min_allowed(false, pos, dict_len, win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn min_back_win(pos: usize, dict_len: usize, win_sz: usize) -> usize {
        calc_min_allowed(false, pos, dict_len, win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn max_d(pos: usize, dict_len: usize, win_sz: usize) -> usize {
        pos - calc_min_allowed(false, pos, dict_len, win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn in_window(c: usize, pos: usize, dict_len: usize, win_sz: usize) -> bool {
        c < pos && c >= calc_min_allowed(false, pos, dict_len, win_sz)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clamp_cand(cand: usize, limit: usize) -> usize {
        cand.min(limit)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn eq0_ml(buf: &[u8], _cand_c: usize, cand: usize, pos: usize, block_end: usize) -> usize {
        8 + match_len_tail(buf, cand + 8, pos + 8, block_end)
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn dispatch_fast_v3<
        H: FastHitPolicy,
        R: FastRepPolicy,
        const HASH_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3]) {
        crate::dispatch_v3!(
            level,
            (
                buf,
                span,
                step_shift_rt,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_dst,
            ),
            |(buf, span, step_shift_rt, mf, initial_rep, lit_dst, seq_dst, off_dst)| {
                find_sequences_fast_loop_impl::<H, WithDict, NoTag, R, HASH_LOG_C, STEP_SHIFT_C>(
                    buf,
                    span,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                )
            }
        )
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn dispatch_double_fast_v3<
        M: DfMinPolicy,
        R: DfRep0Policy,
        const SHORT_LOG_C: u8,
        const LONG_LOG_C: u8,
        const STEP_SHIFT_C: u32,
    >(
        level: tiff_simd::SimdLevel,
        buf: &[u8],
        span: BlockSpan,
        short_log_rt: u8,
        step_shift_rt: u32,
        mf: &mut MatchTables,
        initial_rep: [u32; 3],
        lit_dst: &mut [u8],
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
    ) -> (usize, usize, [u32; 3]) {
        crate::dispatch_v3!(
            level,
            (
                buf,
                span,
                short_log_rt,
                step_shift_rt,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_dst,
            ),
            |(
                buf,
                span,
                short_log_rt,
                step_shift_rt,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_dst,
            )| {
                find_sequences_double_fast_loop_impl::<
                    M,
                    WithDict,
                    NoTag,
                    R,
                    SHORT_LOG_C,
                    LONG_LOG_C,
                    STEP_SHIFT_C,
                >(
                    buf,
                    span,
                    short_log_rt,
                    step_shift_rt,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_dst,
                )
            }
        )
    }
}

trait TagPolicy {
    fn store(tag: u32, pos: usize) -> u32;
    fn lookup<D: DictPolicy>(
        cur: u32,
        tag: u32,
        cur_pos: usize,
        dict_len: usize,
        win_sz: usize,
    ) -> Option<usize>;
}

struct WithTag;
impl TagPolicy for WithTag {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn store(tag: u32, pos: usize) -> u32 {
        tag | (pos as u32)
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn lookup<D: DictPolicy>(
        cur: u32,
        tag: u32,
        cur_pos: usize,
        _dict_len: usize,
        win_sz: usize,
    ) -> Option<usize> {
        let x = (cur ^ tag) as usize;
        (x < cur_pos && cur_pos - x <= win_sz).then_some(x)
    }
}

struct NoTag;
impl TagPolicy for NoTag {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn store(_tag: u32, pos: usize) -> u32 {
        (pos + 1) as u32
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn lookup<D: DictPolicy>(
        cur: u32,
        _tag: u32,
        cur_pos: usize,
        dict_len: usize,
        win_sz: usize,
    ) -> Option<usize> {
        if cur != 0 {
            let c = (cur - 1) as usize;
            D::in_window(c, cur_pos, dict_len, win_sz).then_some(c)
        } else {
            None
        }
    }
}

trait FastHitPolicy {
    const MIN_M: usize;
    const R0_ADV: usize;
    fn hit(diff: u64) -> bool;
    fn diff_ml(diff: u64) -> usize;
}

struct FastHit4;
impl FastHitPolicy for FastHit4 {
    const MIN_M: usize = 4;
    const R0_ADV: usize = 2;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn hit(diff: u64) -> bool {
        (diff as u32) == 0
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn diff_ml(diff: u64) -> usize {
        (diff.trailing_zeros() >> 3) as usize
    }
}

struct FastHit5;
impl FastHitPolicy for FastHit5 {
    const MIN_M: usize = 5;
    const R0_ADV: usize = 2;
    #[allow(clippy::inline_always, clippy::verbose_bit_mask)]
    #[inline(always)]
    fn hit(diff: u64) -> bool {
        (diff & 0x00FF_FFFF_FFFF) == 0
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn diff_ml(diff: u64) -> usize {
        (diff.trailing_zeros() >> 3) as usize
    }
}

struct FastHit6;
impl FastHitPolicy for FastHit6 {
    const MIN_M: usize = 6;
    const R0_ADV: usize = 1;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn hit(diff: u64) -> bool {
        (diff << 16) == 0
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn diff_ml(diff: u64) -> usize {
        (diff.trailing_zeros() >> 3) as usize
    }
}

struct FastHit7;
impl FastHitPolicy for FastHit7 {
    const MIN_M: usize = 7;
    const R0_ADV: usize = 1;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn hit(diff: u64) -> bool {
        (diff << 8) == 0
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn diff_ml(_diff: u64) -> usize {
        7
    }
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn try_match_rep1<D: DictPolicy>(
    buf: &[u8],
    block_end: usize,
    win_sz: usize,
    dict_len: usize,
    pos: &mut usize,
    anchor: &mut usize,
    rep: &mut [u32; 3],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
    seq_wp: &mut usize,
) -> bool {
    let off1 = rep[1] as usize;
    let max_d0 = D::max_d(*pos, dict_len, win_sz);
    if off1 > 0 && off1 <= max_d0 {
        let cand1 = *pos - off1;
        let diff1 = read_le64(buf, cand1) ^ read_le64(buf, *pos);
        if (diff1 as u32) == 0 {
            let rml = if diff1 != 0 {
                (diff1.trailing_zeros() >> 3) as usize
            } else {
                8 + match_len_tail(buf, cand1 + 8, *pos + 8, block_end)
            };
            if *seq_wp < seq_dst.len() && *seq_wp < off_dst.len() {
                seq_dst[*seq_wp] = Sequence {
                    lit_length: 0,
                    match_length: rml as u32,
                    offset: rep[1],
                };
                off_dst[*seq_wp] = 1;
                *seq_wp += 1;
            }
            rep.swap(0, 1);
            *pos += rml;
            *anchor = *pos;
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn try_match_rep1_out<D: DictPolicy>(
    buf: &[u8],
    block_end: usize,
    win_sz: usize,
    dict_len: usize,
    pos: &mut usize,
    anchor: &mut usize,
    rep: &mut [u32; 3],
    out: &mut MatchOut<'_>,
) -> bool {
    try_match_rep1::<D>(
        buf,
        block_end,
        win_sz,
        dict_len,
        pos,
        anchor,
        rep,
        out.seq_dst,
        out.off_dst,
        &mut out.seq_wp,
    )
}

trait FastRepPolicy {
    #[allow(clippy::too_many_arguments)]
    fn run_post_rep<D: DictPolicy>(
        buf: &[u8],
        block_end: usize,
        limit8: usize,
        win_sz: usize,
        dict_len: usize,
        pos: &mut usize,
        anchor: &mut usize,
        rep: [u32; 3],
        out: &mut MatchOut<'_>,
        r0_adv: usize,
    ) -> [u32; 3];
}

struct FastRep<const TRY_REP1: bool>;
type FastRepOn = FastRep<true>;

impl<const TRY_REP1: bool> FastRepPolicy for FastRep<TRY_REP1> {
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn run_post_rep<D: DictPolicy>(
        buf: &[u8],
        block_end: usize,
        limit8: usize,
        win_sz: usize,
        dict_len: usize,
        pos: &mut usize,
        anchor: &mut usize,
        mut rep: [u32; 3],
        out: &mut MatchOut<'_>,
        r0_adv: usize,
    ) -> [u32; 3] {
        while *pos <= limit8 {
            if TRY_REP1
                && try_match_rep1_out::<D>(
                    buf, block_end, win_sz, dict_len, pos, anchor, &mut rep, out,
                )
            {
                continue;
            }
            let off0 = rep[0] as usize;
            let r0_pos = *pos + r0_adv;
            let max_d = D::max_d(r0_pos, dict_len, win_sz);
            if off0 > 0
                && off0 <= max_d
                && r0_pos <= limit8
                && read_le32(buf, r0_pos - off0) == read_le32(buf, r0_pos)
            {
                let rml =
                    4 + match_len_inline_after8(buf, r0_pos - off0 + 4, r0_pos + 4, block_end);
                if out.lit_wp + r0_adv <= out.lit_dst.len() {
                    if r0_adv == 1 {
                        out.lit_dst[out.lit_wp] = buf[*pos];
                    } else {
                        out.lit_dst[out.lit_wp..out.lit_wp + r0_adv]
                            .copy_from_slice(&buf[*pos..*pos + r0_adv]);
                    }
                    out.lit_wp += r0_adv;
                }
                if out.seq_wp < out.seq_dst.len() && out.seq_wp < out.off_dst.len() {
                    out.seq_dst[out.seq_wp] = Sequence {
                        lit_length: r0_adv as u32,
                        match_length: rml as u32,
                        offset: rep[0],
                    };
                    out.off_dst[out.seq_wp] = 1;
                    out.seq_wp += 1;
                }
                *pos = r0_pos + rml;
                *anchor = *pos;
                continue;
            }
            break;
        }
        rep
    }
}

struct FastRepOff;
impl FastRepPolicy for FastRepOff {
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn run_post_rep<D: DictPolicy>(
        _buf: &[u8],
        _block_end: usize,
        _limit8: usize,
        _win_sz: usize,
        _dict_len: usize,
        _pos: &mut usize,
        _anchor: &mut usize,
        rep: [u32; 3],
        _out: &mut MatchOut<'_>,
        _r0_adv: usize,
    ) -> [u32; 3] {
        rep
    }
}

#[inline]
fn skewed_residual_stats(buf: &[u8], start: usize, end: usize) -> (u8, u8, u8, u8) {
    let n = end.saturating_sub(start);
    if n < 256 {
        return (0, 0, 64, 0);
    }
    let step = ((n - 1) >> 5).max(2) & !1;
    let mut bins = [0u8; 32];
    let mut same_adj = 0u8;
    let mut e_zero = 0u8;
    let mut o_zero = 0u8;
    let mut p = start;
    for _ in 0..32 {
        let b0 = buf[p];
        let b1 = buf[p + 1];
        let idx0 = usize::from(b0.wrapping_add(4) >> 3);
        let idx1 = usize::from(b1.wrapping_add(4) >> 3);
        bins[idx0] += 1;
        bins[idx1] += 1;
        e_zero += u8::from(idx0 == 0);
        o_zero += u8::from(idx1 == 0);
        same_adj += u8::from(b0 == b1) + u8::from(p + 2 < end && b1 == buf[p + 2]);
        p += step;
    }
    let mut m1 = 0u8;
    let mut m2 = 0u8;
    for &c in &bins {
        if c >= m1 {
            m2 = m1;
            m1 = c;
        } else if c > m2 {
            m2 = c;
        }
    }
    (m1, m1 + m2, same_adj, e_zero.abs_diff(o_zero))
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_fast_loop_impl<
    H: FastHitPolicy,
    D: DictPolicy,
    T: TagPolicy,
    R: FastRepPolicy,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    buf: &[u8],
    span: BlockSpan,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let buf = &buf[..span.end];
    let block_start = span.start;
    let block_end = buf.len();
    let seq_cap = seq_dst.len().min(off_dst.len());
    let mut out = MatchOut {
        lit_dst,
        lit_wp: 0,
        seq_dst: &mut seq_dst[..seq_cap],
        off_dst: &mut off_dst[..seq_cap],
        seq_wp: 0,
    };
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let hash_log = pick_hash_log(HASH_LOG_C, mf.hash_log);
    let step_shift = pick_step_shift(STEP_SHIFT_C, step_shift_rt);
    let dict_len = mf.dict_len;
    let win_sz = mf.window_size;
    let head = &mut mf.head[..1usize << hash_log];
    let hmask = head.len() - 1;

    if block_end >= 16 {
        let limit16 = block_end - 16;
        let limit8 = block_end - 8;
        while pos <= limit16 {
            let cur64 = read_le64(buf, pos);
            let hv = hash_n_full(H::MIN_M, cur64);
            let h = apply_hash_mask(
                (hv >> (64 - u32::from(hash_log))) as usize,
                hmask,
                HASH_LOG_C,
            );
            let tag = (((hv >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
            let cur = head[h];
            head[h] = T::store(tag, pos);

            if let Some(mut cand) = T::lookup::<D>(cur, tag, pos, dict_len, win_sz) {
                let cand_c = D::clamp_cand(cand, limit16);
                let cand64 = read_le64(buf, cand_c);
                let diff = cand64 ^ cur64;
                if H::hit(diff) {
                    let mut ml = if diff != 0 {
                        H::diff_ml(diff)
                    } else {
                        D::eq0_ml(buf, cand_c, cand, pos, block_end)
                    };
                    let skip_incomp = ml == 5
                        && H::MIN_M == 5
                        && (STEP_SHIFT_C == 5
                            || (STEP_SHIFT_C == 6 && HASH_LOG_C >= 16)
                            || (STEP_SHIFT_C == 4 && HASH_LOG_C >= 16))
                        && pos - cand > 16_384
                        && pos - block_start >= 4096
                        && out.lit_wp * 10 > (pos - block_start) * 7;
                    if !skip_incomp {
                        let mut mstart = pos;
                        if mstart > anchor && cand > 0 && buf[mstart - 1] == buf[cand - 1] {
                            let min_c = D::min_back_fast(mstart, dict_len, win_sz);
                            extend_back_fast(buf, anchor, min_c, &mut mstart, &mut cand, &mut ml);
                        }

                        rep = emit_match_out(buf, anchor, mstart, ml, mstart - cand, rep, &mut out);
                        pos = mstart + ml;
                        anchor = pos;
                        let do_pm = fast_do_post_match(H::MIN_M, STEP_SHIFT_C, HASH_LOG_C);
                        if step_shift_c_allows_rep(H::MIN_M, STEP_SHIFT_C, HASH_LOG_C) {
                            rep = R::run_post_rep::<D>(
                                buf,
                                block_end,
                                limit8,
                                win_sz,
                                dict_len,
                                &mut pos,
                                &mut anchor,
                                rep,
                                &mut out,
                                H::R0_ADV,
                            );
                        }
                        if do_pm && pos <= limit8 {
                            if H::MIN_M < 7
                                && STEP_SHIFT_C != 4
                                && mstart + 1 < pos
                                && mstart + 1 != pos - 2
                            {
                                fast_insert_pos::<H, T, HASH_LOG_C>(
                                    head,
                                    buf,
                                    mstart + 1,
                                    limit8,
                                    hash_log,
                                    hmask,
                                );
                            }
                            if mstart + 1 < pos && pos >= 2 {
                                fast_insert_pos::<H, T, HASH_LOG_C>(
                                    head,
                                    buf,
                                    pos - 2,
                                    limit8,
                                    hash_log,
                                    hmask,
                                );
                            }
                        }
                        continue;
                    }
                }
            } else if H::MIN_M == 7
                && (STEP_SHIFT_C == 6 || STEP_SHIFT_C == 15)
                && pos > anchor
                && pos - anchor < 16
            {
                let off0 = rep[0] as usize;
                let rp = pos + 1;
                let max_d = D::max_d(rp, dict_len, win_sz);
                if off0 > 0 && off0 <= max_d && read_le32(buf, rp - off0) == read_le32(buf, rp) {
                    let rml = 4 + match_len_inline_after8(buf, rp - off0 + 4, rp + 4, block_end);
                    rep = emit_match_out(buf, anchor, rp, rml, off0, rep, &mut out);
                    pos = rp + rml;
                    anchor = pos;
                    if step_shift_c_allows_rep(H::MIN_M, STEP_SHIFT_C, HASH_LOG_C) {
                        rep = R::run_post_rep::<D>(
                            buf,
                            block_end,
                            limit8,
                            win_sz,
                            dict_len,
                            &mut pos,
                            &mut anchor,
                            rep,
                            &mut out,
                            H::R0_ADV,
                        );
                    }
                    continue;
                }
            }

            let step = if (H::MIN_M == 5 || H::MIN_M == 4) && STEP_SHIFT_C == 4 && HASH_LOG_C >= 16
            {
                let d = pos - anchor;
                if pos - block_start >= 4096 && out.lit_wp * 10 > (pos - block_start) * 7 {
                    (2 + (d >> 3)).min(64)
                } else if d >= 16 {
                    (2 + (d >> 3)).min(32)
                } else if d >= 8 {
                    2
                } else {
                    1
                }
            } else if H::MIN_M == 5 && STEP_SHIFT_C == 4 && HASH_LOG_C <= 15 {
                let d = pos - anchor;
                if d >= 48
                    && pos - block_start >= 4096
                    && ((out.lit_wp + d) * 6 > (pos - block_start) * 5 || d >= 80)
                {
                    96
                } else if d >= 16 {
                    (2 + (d >> 2)).min(64)
                } else {
                    1 + (d >> 3)
                }
            } else if H::MIN_M == 7 && STEP_SHIFT_C == 4 {
                let d = pos - anchor;
                if d >= 160 && (out.lit_wp + d) * 6 > (pos - block_start) * 5 {
                    96
                } else if d >= 32 {
                    (2 + (d >> 3)).min(32)
                } else {
                    1 + (d >> 5)
                }
            } else if H::MIN_M >= 6 && STEP_SHIFT_C == 4 {
                let d = pos - anchor;
                if d >= 48
                    && pos - block_start >= 4096
                    && ((out.lit_wp + d) * 6 > (pos - block_start) * 5 || d >= 80)
                {
                    96
                } else if d >= 16 {
                    2 + (d >> 3)
                } else {
                    1 + (d >> 3)
                }
            } else if H::MIN_M >= 6 && STEP_SHIFT_C == 5 {
                let d = pos - anchor;
                if d >= 160 && (out.lit_wp + d) * 6 > (pos - block_start) * 5 {
                    96
                } else if d < 16 {
                    1 + (d >> 3)
                } else {
                    (2 + (d >> 2)).min(64)
                }
            } else if H::MIN_M == 7 && STEP_SHIFT_C == 15 {
                let d = pos - anchor;
                if d >= 160 && (out.lit_wp + d) * 8 > (pos - block_start) * 7 {
                    96
                } else if d >= 24 {
                    2 + (d >> 6)
                } else {
                    1
                }
            } else if H::MIN_M == 7 && STEP_SHIFT_C == 6 {
                let d = pos - anchor;
                if HASH_LOG_C <= 14 {
                    if d >= 96 && (out.lit_wp + d) * 8 > (pos - block_start) * 7 {
                        96
                    } else if d >= 48 {
                        (1 + (d >> 6)).max(2)
                    } else {
                        1 + (d >> 6)
                    }
                } else {
                    1 + (d >> 7)
                }
            } else if H::MIN_M >= 6 && STEP_SHIFT_C == 6 {
                let d = pos - anchor;
                if d >= 256 { 1 + (d >> 4) } else { 1 + (d >> 5) }
            } else {
                fast_search_step(step_shift, pos - anchor)
            };
            pos += step;
        }
    }
    if pos + 8 <= block_end {
        find_sequences_fast_tail(
            buf,
            H::MIN_M,
            hash_log,
            step_shift,
            D::IS_NO_DICT,
            dict_len,
            win_sz,
            head,
            &mut pos,
            &mut anchor,
            &mut rep,
            out.lit_dst,
            &mut out.lit_wp,
            out.seq_dst,
            out.off_dst,
            &mut out.seq_wp,
        );
    }
    if out.seq_wp == 0 {
        return (block_end - block_start, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        copy_long_literals(out.lit_dst, out.lit_wp, &buf[anchor..block_end]);
        out.lit_wp += rem;
    }
    (out.lit_wp, out.seq_wp, rep)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_fast_core<
    H: FastHitPolicy,
    D: DictPolicy,
    R: FastRepPolicy,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    buf: &[u8],
    span: BlockSpan,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    dispatch_fast_core_at::<H, D, R, HASH_LOG_C, STEP_SHIFT_C>(
        tiff_simd::SimdLevel::detect(),
        buf,
        span,
        step_shift_rt,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fast_core_at<
    H: FastHitPolicy,
    D: DictPolicy,
    R: FastRepPolicy,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    D::dispatch_fast_v3::<H, R, HASH_LOG_C, STEP_SHIFT_C>(
        level,
        buf,
        span,
        step_shift_rt,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_sequences_fast(
    buf: &[u8],
    span: BlockSpan,
    hash_log: u8,
    step_shift: u32,
    min_match: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let eff_hlog = hash_log.min(mf.hash_log);
    match (min_match, eff_hlog, step_shift, mf.dict_len == 0) {
        (5, 14, 4, true) => {
            let (skew_m1, _, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            if skew_m1 >= 52
                && ((21..=28).contains(&same_adj)
                    || (skew_m1 <= 61 && (29..=34).contains(&same_adj)))
                && parity_diff <= 2
            {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOn, 14, 6>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 >= 56 && same_adj >= 56 && parity_diff <= 2 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOn, 14, 5>(
                    buf,
                    span,
                    5,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 >= 56
                && parity_diff <= 6
                && !((8..=15).contains(&same_adj) && parity_diff == 0)
            {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 14, 5>(
                    buf,
                    span,
                    5,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 <= 20 && same_adj >= 32 && parity_diff <= 4 {
                dispatch_fast_core::<FastHit6, NoDict, FastRepOff, 14, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if parity_diff >= 20
                && ((1..=6).contains(&same_adj) || (parity_diff >= 28 && skew_m1 >= 30))
            {
                dispatch_fast_core::<FastHit6, NoDict, FastRepOn, 14, 6>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 <= 34 && same_adj <= 24 && (1..=6).contains(&parity_diff) {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOn, 14, 15>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 <= 18 && same_adj <= 15 && parity_diff <= 6 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 14, 6>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 14, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            }
        }
        (5, 15, 4, true) => {
            let (skew_m1, _, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            if skew_m1 >= 56 && same_adj <= 20 && parity_diff <= 6 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 15, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 >= 26 && same_adj <= 6 && parity_diff >= 10 {
                dispatch_fast_core::<FastHit6, NoDict, FastRepOff, 15, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else {
                dispatch_fast_core::<FastHit5, NoDict, FastRepOff, 15, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            }
        }
        (5, 16, 4, true) => {
            let (skew_m1, m1_plus_m2, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            if skew_m1 >= 52 && (22..=28).contains(&same_adj) && parity_diff <= 2 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOn, 16, 6>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 >= 56 && parity_diff <= 6 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 16, 5>(
                    buf,
                    span,
                    5,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if (same_adj >= 32 && parity_diff <= 4)
                || (parity_diff <= 4 && m1_plus_m2 >= 50 && same_adj <= 15 && skew_m1 <= 40)
            {
                dispatch_fast_core::<FastHit5, NoDict, FastRepOff, 16, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 <= 34 && same_adj <= 24 && parity_diff <= 6 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOn, 16, 6>(
                    buf,
                    span,
                    6,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if (parity_diff >= 10 && same_adj >= 1) || (parity_diff >= 28 && skew_m1 >= 30) {
                dispatch_fast_core::<FastHit5, NoDict, FastRepOff, 16, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else if skew_m1 >= 24 && same_adj == 0 && parity_diff >= 10 {
                dispatch_fast_core::<FastHit7, NoDict, FastRepOff, 16, 4>(
                    buf,
                    span,
                    step_shift,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else {
                dispatch_fast_core::<FastHit6, NoDict, FastRepOff, 16, 5>(
                    buf,
                    span,
                    5,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            }
        }
        (4, _, _, true) => dispatch_fast_core::<FastHit4, NoDict, FastRepOn, 0, 0>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, true) => dispatch_fast_core::<FastHit5, NoDict, FastRepOn, 0, 0>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (4, _, _, false) => dispatch_fast_core::<FastHit4, WithDict, FastRepOn, 0, 0>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, false) => dispatch_fast_core::<FastHit5, WithDict, FastRepOn, 0, 0>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_double_fast_tail(
    buf: &[u8],
    short_log: u8,
    no_dict: bool,
    dict_len: usize,
    win_sz: usize,
    head: &mut [u32],
    pos_io: &mut usize,
    anchor_io: &mut usize,
    rep: &mut [u32; 3],
    lit_dst: &mut [u8],
    lit_wp: &mut usize,
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
    seq_wp: &mut usize,
) {
    let block_end = buf.len();
    let smask = head.len() - 1;
    let mut pos = *pos_io;
    let mut anchor = *anchor_io;
    while pos + 4 <= block_end {
        let min_d = calc_min_allowed(no_dict, pos, dict_len, win_sz);
        let hs = hash4(buf, pos, short_log) & smask;
        let cur_s = head[hs];
        head[hs] = (pos + 1) as u32;
        if cur_s != 0 {
            let cand = (cur_s - 1) as usize;
            if cand >= min_d && cand < pos && read_le32(buf, cand) == read_le32(buf, pos) {
                let ml = match_len4(buf, cand, pos, block_end);
                emit_match_to_slices(
                    buf,
                    anchor,
                    pos,
                    ml,
                    pos - cand,
                    rep,
                    lit_dst,
                    lit_wp,
                    seq_dst,
                    off_dst,
                    seq_wp,
                );
                pos += ml;
                anchor = pos;
                continue;
            }
        }
        pos += 1;
    }
    *pos_io = pos;
    *anchor_io = anchor;
}

trait DfMinPolicy {
    fn short_ok(diff_s: u64, pos: usize, cand_s: usize) -> bool;
}

struct DfMin4;
impl DfMinPolicy for DfMin4 {
    #[allow(clippy::inline_always, clippy::verbose_bit_mask)]
    #[inline(always)]
    fn short_ok(diff_s: u64, pos: usize, cand_s: usize) -> bool {
        (diff_s as u32) == 0 && (pos - cand_s <= 65536 || (diff_s & 0x00FF_FFFF_FFFF) == 0)
    }
}

trait DfRep0Policy {
    const TRY_REP1: bool;
    #[allow(clippy::too_many_arguments)]
    fn try_rep0<D: DictPolicy>(
        buf: &[u8],
        block_end: usize,
        end8: usize,
        win_sz: usize,
        dict_len: usize,
        pos: &mut usize,
        anchor: &mut usize,
        rep: &[u32; 3],
        lit_dst: &mut [u8],
        lit_wp: &mut usize,
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
        seq_wp: &mut usize,
    ) -> bool;
}

struct DfRep0On;
impl DfRep0Policy for DfRep0On {
    const TRY_REP1: bool = true;
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn try_rep0<D: DictPolicy>(
        buf: &[u8],
        block_end: usize,
        end8: usize,
        win_sz: usize,
        dict_len: usize,
        pos: &mut usize,
        anchor: &mut usize,
        rep: &[u32; 3],
        lit_dst: &mut [u8],
        lit_wp: &mut usize,
        seq_dst: &mut [Sequence],
        off_dst: &mut [u32],
        seq_wp: &mut usize,
    ) -> bool {
        let off0 = rep[0] as usize;
        let max_d = D::max_d(*pos + 1, dict_len, win_sz);
        if off0 > 0
            && off0 <= 65536
            && off0 <= max_d
            && *pos < end8
            && read_le32(buf, *pos + 1 - off0) == read_le32(buf, *pos + 1)
        {
            let rml = 4 + match_len_tail(buf, *pos + 5 - off0, *pos + 5, block_end);
            if *lit_wp < lit_dst.len() {
                lit_dst[*lit_wp] = buf[*anchor];
                *lit_wp += 1;
            }
            if *seq_wp < seq_dst.len() && *seq_wp < off_dst.len() {
                seq_dst[*seq_wp] = Sequence {
                    lit_length: 1,
                    match_length: rml as u32,
                    offset: rep[0],
                };
                off_dst[*seq_wp] = 1;
                *seq_wp += 1;
            }
            *pos = *pos + 1 + rml;
            *anchor = *pos;
            return true;
        }
        false
    }
}

struct DfRep0Off;
impl DfRep0Policy for DfRep0Off {
    const TRY_REP1: bool = false;
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn try_rep0<D: DictPolicy>(
        _buf: &[u8],
        _block_end: usize,
        _end8: usize,
        _win_sz: usize,
        _dict_len: usize,
        _pos: &mut usize,
        _anchor: &mut usize,
        _rep: &[u32; 3],
        _lit_dst: &mut [u8],
        _lit_wp: &mut usize,
        _seq_dst: &mut [Sequence],
        _off_dst: &mut [u32],
        _seq_wp: &mut usize,
    ) -> bool {
        false
    }
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_double_fast_loop_impl<
    M: DfMinPolicy,
    D: DictPolicy,
    T: TagPolicy,
    R: DfRep0Policy,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    buf: &[u8],
    span: BlockSpan,
    short_log_rt: u8,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let buf = &buf[..span.end];
    let block_start = span.start;
    let block_end = buf.len();
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let short_log = pick_hash_log(SHORT_LOG_C, short_log_rt);
    let long_log = pick_hash_log(LONG_LOG_C, mf.hash_log);
    let step_shift = pick_step_shift(STEP_SHIFT_C, step_shift_rt);
    let dict_len = mf.dict_len;
    let win_sz = mf.window_size;
    let head = &mut mf.head[..1usize << short_log];
    let head8 = &mut mf.head8[..1usize << long_log];
    let smask = head.len() - 1;
    let lmask = head8.len() - 1;
    let mut lit_wp = 0usize;
    let mut seq_wp = 0usize;
    let end8 = block_end.saturating_sub(8);
    let end16 = block_end.saturating_sub(16);

    while let Some(tail) = buf.get(pos..) {
        if tail.len() < 16 {
            break;
        }
        let cur64 = u64::from_le_bytes(tail[..8].try_into().unwrap());
        let use_short = true;
        let hv_l = cur64.wrapping_mul(0xCF1B_BCDC_BB7A_5629);
        let hl = apply_hash_mask(
            (hv_l >> (64 - u32::from(long_log))) as usize,
            lmask,
            LONG_LOG_C,
        );
        let tag_l = (((hv_l >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
        let cur_l = head8[hl];
        head8[hl] = T::store(tag_l, pos);

        // 1. Check long (8-byte hash) match first.
        let mut match_cand = None;
        let mut match_fwd_ml = 0usize;
        if let Some(cand_l) = T::lookup::<D>(cur_l, tag_l, pos, dict_len, win_sz) {
            let cand_c = D::clamp_cand(cand_l, end16);
            let diff = u64::from_le_bytes(buf[cand_c..cand_c + 8].try_into().unwrap()) ^ cur64;
            if (diff as u32) == 0 {
                match_fwd_ml = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    D::eq0_ml(buf, cand_c, cand_l, pos, block_end)
                };
                match_cand = Some((pos, cand_l));
            }
        }
        // 2. Otherwise check short hash match, with 1-step long-hash lookahead at pos + 1.
        if match_cand.is_none() && use_short {
            let hv_s = hash_n_full(4, cur64);
            let hs = apply_hash_mask(
                (hv_s >> (64 - u32::from(short_log))) as usize,
                smask,
                SHORT_LOG_C,
            );
            let tag_s = (((hv_s >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
            let cur_s = head[hs];
            head[hs] = T::store(tag_s, pos);
            if let Some(cand_s) = T::lookup::<D>(cur_s, tag_s, pos, dict_len, win_sz) {
                let cand_sc = D::clamp_cand(cand_s, end16);
                let diff_s =
                    u64::from_le_bytes(buf[cand_sc..cand_sc + 8].try_into().unwrap()) ^ cur64;
                if M::short_ok(diff_s, pos, cand_s) {
                    if (diff_s & 0xFFFF_FFFF_FFFF) != 0 && pos < end16 {
                        let cur1_64 = read_le64(buf, pos + 1);
                        let hv_l1 = cur1_64.wrapping_mul(0xCF1B_BCDC_BB7A_5629);
                        let hl1 = apply_hash_mask(
                            (hv_l1 >> (64 - u32::from(long_log))) as usize,
                            lmask,
                            LONG_LOG_C,
                        );
                        let tag_l1 = (((hv_l1 >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                        let cur_l1 = head8[hl1];
                        head8[hl1] = T::store(tag_l1, pos + 1);
                        if let Some(cand_l1) =
                            T::lookup::<D>(cur_l1, tag_l1, pos + 1, dict_len, win_sz)
                        {
                            let cand_l1c = D::clamp_cand(cand_l1, end16);
                            let diff1 =
                                u64::from_le_bytes(buf[cand_l1c..cand_l1c + 8].try_into().unwrap())
                                    ^ cur1_64;
                            if (diff1 as u32) == 0 {
                                match_fwd_ml = if diff1 != 0 {
                                    (diff1.trailing_zeros() >> 3) as usize
                                } else {
                                    8 + match_len_tail(buf, cand_l1 + 8, pos + 9, block_end)
                                };
                                match_cand = Some((pos + 1, cand_l1));
                            }
                        }
                    }
                    if match_cand.is_none() {
                        match_fwd_ml = if diff_s != 0 {
                            (diff_s.trailing_zeros() >> 3) as usize
                        } else {
                            D::eq0_ml(buf, cand_sc, cand_s, pos, block_end)
                        };
                        match_cand = Some((pos, cand_s));
                    }
                }
            }
        }

        if let Some((mut mstart, mut cand)) = match_cand {
            let mut ml = match_fwd_ml;
            if mstart > anchor && cand > 0 {
                let min_a = D::min_back_win(mstart, dict_len, win_sz);
                extend_back_fast(buf, anchor, min_a, &mut mstart, &mut cand, &mut ml);
            }
            emit_match_to_slices(
                buf,
                anchor,
                mstart,
                ml,
                mstart - cand,
                &mut rep,
                lit_dst,
                &mut lit_wp,
                seq_dst,
                off_dst,
                &mut seq_wp,
            );
            pos = mstart + ml;
            anchor = pos;
            if pos <= end8 && mstart + 1 < pos && pos >= 2 && STEP_SHIFT_C > 5 {
                let pt = pos - 2;
                let vb = read_le64(buf, pt);
                let hv_sb = hash_n_full(4, vb);
                let hv_lb = vb.wrapping_mul(0xCF1B_BCDC_BB7A_5629);
                let hs_b = apply_hash_mask(
                    (hv_sb >> (64 - u32::from(short_log))) as usize,
                    smask,
                    SHORT_LOG_C,
                );
                let hl_b = apply_hash_mask(
                    (hv_lb >> (64 - u32::from(long_log))) as usize,
                    lmask,
                    LONG_LOG_C,
                );
                let tag_sb = (((hv_sb >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                let tag_lb = (((hv_lb >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                head[hs_b] = T::store(tag_sb, pt);
                head8[hl_b] = T::store(tag_lb, pt);
            }
            while R::TRY_REP1 && pos <= end8 {
                if try_match_rep1::<D>(
                    buf,
                    block_end,
                    win_sz,
                    dict_len,
                    &mut pos,
                    &mut anchor,
                    &mut rep,
                    seq_dst,
                    off_dst,
                    &mut seq_wp,
                ) {
                    continue;
                }
                if R::try_rep0::<D>(
                    buf,
                    block_end,
                    end8,
                    win_sz,
                    dict_len,
                    &mut pos,
                    &mut anchor,
                    &rep,
                    lit_dst,
                    &mut lit_wp,
                    seq_dst,
                    off_dst,
                    &mut seq_wp,
                ) {
                    continue;
                }
                break;
            }
            continue;
        }

        let step = 1 + ((pos - anchor) >> step_shift);
        pos += step;
    }

    if pos + 4 <= block_end {
        find_sequences_double_fast_tail(
            buf,
            short_log,
            D::IS_NO_DICT,
            dict_len,
            win_sz,
            head,
            &mut pos,
            &mut anchor,
            &mut rep,
            lit_dst,
            &mut lit_wp,
            seq_dst,
            off_dst,
            &mut seq_wp,
        );
    }
    if seq_wp == 0 {
        return (block_end - block_start, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        copy_long_literals(lit_dst, lit_wp, &buf[anchor..block_end]);
        lit_wp += rem;
    }
    (lit_wp, seq_wp, rep)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_double_fast_core<
    M: DfMinPolicy,
    D: DictPolicy,
    R: DfRep0Policy,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    buf: &[u8],
    span: BlockSpan,
    short_log_rt: u8,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    dispatch_double_fast_core_at::<M, D, R, SHORT_LOG_C, LONG_LOG_C, STEP_SHIFT_C>(
        tiff_simd::SimdLevel::detect(),
        buf,
        span,
        short_log_rt,
        step_shift_rt,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_double_fast_core_at<
    M: DfMinPolicy,
    D: DictPolicy,
    R: DfRep0Policy,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
>(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    short_log_rt: u8,
    step_shift_rt: u32,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    D::dispatch_double_fast_v3::<M, R, SHORT_LOG_C, LONG_LOG_C, STEP_SHIFT_C>(
        level,
        buf,
        span,
        short_log_rt,
        step_shift_rt,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_sequences_double_fast(
    buf: &[u8],
    span: BlockSpan,
    short_log: u8,
    long_log: u8,
    step_shift: u32,
    min_match: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let eff_slog = short_log.min(mf.short_log);
    let eff_llog = long_log.min(mf.hash_log);
    match (
        min_match.min(6),
        eff_slog,
        eff_llog,
        step_shift,
        mf.dict_len == 0,
    ) {
        (4, 15, 16, 6, true) => dispatch_double_fast_core::<DfMin4, NoDict, DfRep0Off, 15, 16, 6>(
            buf,
            span,
            short_log,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (4, 15, 17, 6, true) => dispatch_double_fast_core::<DfMin4, NoDict, DfRep0On, 15, 17, 6>(
            buf,
            span,
            short_log,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (4, 16, 17, 6, true) => dispatch_double_fast_core::<DfMin4, NoDict, DfRep0Off, 16, 17, 6>(
            buf,
            span,
            short_log,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, _, true) => dispatch_double_fast_core::<DfMin4, NoDict, DfRep0On, 0, 0, 0>(
            buf,
            span,
            short_log,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, _, false) => dispatch_double_fast_core::<DfMin4, WithDict, DfRep0On, 0, 0, 0>(
            buf,
            span,
            short_log,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
    }
}

trait RowMin5Policy {
    const MIN_M: usize;
    fn miss(diff: u64) -> bool;
}

struct RowMin4;
impl RowMin5Policy for RowMin4 {
    const MIN_M: usize = 4;
    #[allow(clippy::inline_always, clippy::verbose_bit_mask)]
    #[inline(always)]
    fn miss(diff: u64) -> bool {
        (diff as u32) != 0
    }
}

struct RowMin5;
impl RowMin5Policy for RowMin5 {
    const MIN_M: usize = 5;
    #[allow(clippy::inline_always, clippy::verbose_bit_mask)]
    #[inline(always)]
    fn miss(diff: u64) -> bool {
        (diff & 0x00FF_FFFF_FFFF) != 0
    }
}

trait RowSlotsPolicy {
    const SLOTS: usize;
    fn slots(row_slots: usize) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn scan_row<M: RowMin5Policy>(
        tables: &MatchTables,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    );
}

struct RowSlots8;
impl RowSlotsPolicy for RowSlots8 {
    const SLOTS: usize = 8;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn slots(_row_slots: usize) -> usize {
        8
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn scan_row<M: RowMin5Policy>(
        tables: &MatchTables,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        tables.row_best_match_wide::<M>(
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            can8,
            row_idx,
            bcast,
            best_off,
            best_len,
            best_score,
        );
    }
}

struct RowSlots16;
impl RowSlotsPolicy for RowSlots16 {
    const SLOTS: usize = 16;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn slots(_row_slots: usize) -> usize {
        16
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn scan_row<M: RowMin5Policy>(
        tables: &MatchTables,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        tables.row_best_match_slots16::<M>(
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            can8,
            row_idx,
            bcast,
            best_off,
            best_len,
            best_score,
        );
    }
}

struct RowSlotsWide;
impl RowSlotsPolicy for RowSlotsWide {
    const SLOTS: usize = 0;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn slots(row_slots: usize) -> usize {
        row_slots
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn scan_row<M: RowMin5Policy>(
        tables: &MatchTables,
        buf: &[u8],
        pos: usize,
        block_end: usize,
        max_dist: usize,
        sufficient_len: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        cur64: u64,
        cur4: u32,
        can8: bool,
        row_idx: usize,
        bcast: u64,
        best_off: &mut usize,
        best_len: &mut usize,
        best_score: &mut i32,
    ) {
        tables.row_best_match_wide::<M>(
            buf,
            pos,
            block_end,
            max_dist,
            sufficient_len,
            rep,
            ll_zero,
            cur64,
            cur4,
            can8,
            row_idx,
            bcast,
            best_off,
            best_len,
            best_score,
        );
    }
}

trait RowDepthPolicy {
    const MISS_SHIFT: usize;
    fn p1_limit(sufficient_len: usize, best_off: usize, best_len: usize) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn check_p2<A: RowAccess, S: RowSlotsPolicy, M: RowMin5Policy, const CAN8: bool>(
        mf: &mut A,
        buf: &[u8],
        pos: &mut usize,
        checked_p1: bool,
        block_end: usize,
        min_match: usize,
        sufficient_len: usize,
        rep: [u32; 3],
        cur_score: i32,
        best_off: &mut usize,
        best_len: &mut usize,
    );
    fn ins_step(best_len: usize) -> usize;
}

struct RowDepth1;
impl RowDepthPolicy for RowDepth1 {
    const MISS_SHIFT: usize = 5;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn p1_limit(sufficient_len: usize, _best_off: usize, _best_len: usize) -> usize {
        sufficient_len.min(12)
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn check_p2<A: RowAccess, S: RowSlotsPolicy, M: RowMin5Policy, const CAN8: bool>(
        _mf: &mut A,
        _buf: &[u8],
        _pos: &mut usize,
        _checked_p1: bool,
        _block_end: usize,
        _min_match: usize,
        _sufficient_len: usize,
        _rep: [u32; 3],
        _cur_score: i32,
        _best_off: &mut usize,
        _best_len: &mut usize,
    ) {
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn ins_step(best_len: usize) -> usize {
        if best_len > 10 {
            4
        } else if best_len > 4 {
            2
        } else {
            1
        }
    }
}

struct RowDepth2;
impl RowDepthPolicy for RowDepth2 {
    const MISS_SHIFT: usize = 6;
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn p1_limit(sufficient_len: usize, _best_off: usize, _best_len: usize) -> usize {
        sufficient_len
    }
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn check_p2<A: RowAccess, S: RowSlotsPolicy, M: RowMin5Policy, const CAN8: bool>(
        mf: &mut A,
        buf: &[u8],
        pos: &mut usize,
        checked_p1: bool,
        block_end: usize,
        min_match: usize,
        sufficient_len: usize,
        rep: [u32; 3],
        cur_score: i32,
        best_off: &mut usize,
        best_len: &mut usize,
    ) {
        if *best_len < sufficient_len.min(if sufficient_len >= 40 { 24 } else { 14 }) {
            let p2 = *pos + 1 + usize::from(checked_p1);
            if p2 + min_match <= block_end
                && let Some((o2, l2)) = mf.best_match::<M, S, CAN8>(
                    buf,
                    p2,
                    sufficient_len,
                    min_match,
                    rep,
                    false,
                    true,
                    false,
                    true,
                )
                && score_match(l2, o2, &rep, false) > cur_score + 6
            {
                *pos = p2;
                *best_off = o2;
                *best_len = l2;
            }
        }
    }
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn ins_step(best_len: usize) -> usize {
        if best_len > 14 { 2 } else { 1 }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_lazy_scalar<D: RowDepthPolicy, S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    find_sequences_row_lazy_core::<D, S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_row_lazy_core_at<D: RowDepthPolicy, S: RowSlotsPolicy, M: RowMin5Policy>(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        |(
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )| {
            find_sequences_row_lazy_core::<D, S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            )
        },
        |(
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )| {
            find_sequences_row_lazy_scalar::<D, S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            )
        },
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_greedy_scalar<S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    find_sequences_row_greedy_core::<S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_row_greedy_core_at<S: RowSlotsPolicy, M: RowMin5Policy>(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        |(
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )| {
            find_sequences_row_greedy_core::<S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            )
        },
        |(
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )| {
            find_sequences_row_greedy_scalar::<S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                mf,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_row_greedy_at(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    if min_match >= 5 {
        let (skew_m1, _, same_adj, parity_diff) = skewed_residual_stats(buf, span.start, span.end);
        let g_suff = if parity_diff >= 10 && same_adj <= 6 {
            11
        } else if skew_m1 >= 42 && parity_diff <= 6 {
            if same_adj <= 15 {
                4
            } else if same_adj <= 20 {
                14
            } else if skew_m1 <= 55 && parity_diff <= 2 && same_adj >= 21 {
                20
            } else if (56..=60).contains(&skew_m1) && same_adj <= 25 {
                14
            } else if (56..=59).contains(&skew_m1) && same_adj <= 28 {
                18
            } else {
                24
            }
        } else if (18..36).contains(&skew_m1) && (12..=28).contains(&same_adj) && parity_diff <= 4 {
            20
        } else if skew_m1 <= 30 && same_adj >= 32 && parity_diff <= 4 {
            8
        } else {
            12
        };
        dispatch_row_greedy_core_at::<RowSlots16, RowMin5>(
            level,
            buf,
            span,
            min_match,
            g_suff,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )
    } else {
        dispatch_row_greedy_core_at::<RowSlots16, RowMin4>(
            level,
            buf,
            span,
            min_match,
            15,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_row_lazy_at(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    depth2: bool,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    match (depth2, mf.row_slots == 16, min_match >= 5) {
        (false, true, true) => {
            enum Lazy16Choice {
                Greedy(usize),
                Depth1(usize),
                Depth2(usize),
            }
            let (skew_m1, _, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            let choice = if skew_m1 <= 24 && same_adj >= 32 && parity_diff <= 6 {
                if sufficient_len >= 28 && !(skew_m1 <= 12 && parity_diff <= 4) {
                    Lazy16Choice::Depth1(sufficient_len)
                } else {
                    Lazy16Choice::Greedy(8)
                }
            } else if sufficient_len < 28 && parity_diff >= 10 && same_adj <= 6 {
                Lazy16Choice::Greedy(28)
            } else if skew_m1 >= 60 && same_adj >= 20 && parity_diff <= 6 {
                let l_suff = if sufficient_len < 28 {
                    if same_adj >= 48 { 28 } else { 22 }
                } else {
                    sufficient_len.max(24)
                };
                Lazy16Choice::Depth2(l_suff)
            } else if sufficient_len < 28 && skew_m1 >= 40 && same_adj >= 30 && parity_diff <= 8 {
                let l_suff = if block_sample_stats(&buf[span.start..span.end])
                    .is_some_and(|(ssq, _, z, _)| ssq >= 400_000 && z >= 600)
                {
                    24
                } else {
                    18
                };
                Lazy16Choice::Depth2(l_suff)
            } else {
                Lazy16Choice::Depth1(sufficient_len)
            };
            match choice {
                Lazy16Choice::Greedy(suff) => dispatch_row_greedy_core_at::<RowSlots16, RowMin5>(
                    level,
                    buf,
                    span,
                    min_match,
                    suff,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                ),
                Lazy16Choice::Depth1(suff) => {
                    dispatch_row_lazy_core_at::<RowDepth1, RowSlots16, RowMin5>(
                        level,
                        buf,
                        span,
                        min_match,
                        suff,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                }
                Lazy16Choice::Depth2(suff) => {
                    dispatch_row_lazy_core_at::<RowDepth2, RowSlots16, RowMin5>(
                        level,
                        buf,
                        span,
                        min_match,
                        suff,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                }
            }
        }
        (false, true, false) => dispatch_row_lazy_core_at::<RowDepth1, RowSlots16, RowMin4>(
            level,
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (false, false, true) => {
            let (skew_m1, _, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            if skew_m1 <= 12 && same_adj >= 32 && parity_diff <= 4 {
                dispatch_row_greedy_core_at::<RowSlots8, RowMin5>(
                    level,
                    buf,
                    span,
                    min_match,
                    sufficient_len,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else {
                let d2_suff = if skew_m1 >= 56 && same_adj >= 48 && parity_diff <= 6 {
                    Some(sufficient_len.max(28))
                } else if skew_m1 >= 40 && same_adj >= 30 && parity_diff <= 8 {
                    Some(sufficient_len.max(24))
                } else if parity_diff >= 10 && same_adj <= 6 {
                    Some(sufficient_len.min(18))
                } else {
                    None
                };
                if let Some(suff) = d2_suff {
                    dispatch_row_lazy_core_at::<RowDepth2, RowSlots8, RowMin5>(
                        level,
                        buf,
                        span,
                        min_match,
                        suff,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                } else {
                    dispatch_row_lazy_core_at::<RowDepth1, RowSlots8, RowMin5>(
                        level,
                        buf,
                        span,
                        min_match,
                        sufficient_len,
                        mf,
                        initial_rep,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                }
            }
        }
        (false, false, false) => dispatch_row_lazy_core_at::<RowDepth1, RowSlots8, RowMin4>(
            level,
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (true, true, true) => {
            let (skew_m1, _, same_adj, parity_diff) =
                skewed_residual_stats(buf, span.start, span.end);
            let greedy_suff = if skew_m1 <= 12 && same_adj >= 32 && parity_diff <= 4 {
                Some(8)
            } else if parity_diff >= 10 && same_adj <= 6 {
                Some(32)
            } else {
                None
            };
            if let Some(suff) = greedy_suff {
                dispatch_row_greedy_core_at::<RowSlots16, RowMin5>(
                    level,
                    buf,
                    span,
                    min_match,
                    suff,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            } else {
                let d2_suff = if skew_m1 <= 24 && same_adj >= 32 && parity_diff <= 6 {
                    8
                } else if (36..=55).contains(&skew_m1) && same_adj >= 18 && parity_diff <= 2 {
                    if block_sample_stats(&buf[span.start..span.end])
                        .is_some_and(|(ssq, _, z, _)| ssq >= 440_000 && z >= 600)
                    {
                        24
                    } else {
                        14
                    }
                } else if skew_m1 >= 56 && same_adj >= 56 && parity_diff <= 6 {
                    sufficient_len.max(48)
                } else if skew_m1 >= 56
                    && parity_diff <= 4
                    && (same_adj <= 22 || (skew_m1 <= 61 && same_adj <= 26))
                {
                    18
                } else {
                    sufficient_len
                };
                dispatch_row_lazy_core_at::<RowDepth2, RowSlots16, RowMin5>(
                    level,
                    buf,
                    span,
                    min_match,
                    d2_suff,
                    mf,
                    initial_rep,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            }
        }
        (true, true, false) => dispatch_row_lazy_core_at::<RowDepth2, RowSlots16, RowMin4>(
            level,
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (true, false, true) => dispatch_row_lazy_core_at::<RowDepth2, RowSlotsWide, RowMin5>(
            level,
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (true, false, false) => dispatch_row_lazy_core_at::<RowDepth2, RowSlotsWide, RowMin4>(
            level,
            buf,
            span,
            min_match,
            sufficient_len,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_row_match_out(
    buf: &[u8],
    anchor: usize,
    mut pos: usize,
    mut best_len: usize,
    best_off: usize,
    max_dist: usize,
    rep: &mut [u32; 3],
    out: &mut MatchOut<'_>,
) -> (usize, usize) {
    let mut cand = pos - best_off;
    let min_a = pos - max_dist;
    let min_pos = if best_off == rep[0] as usize && pos > anchor {
        anchor + 1
    } else {
        anchor
    };
    if pos > anchor && cand > 0 && buf[pos - 1] == buf[cand - 1] {
        extend_back_fast(buf, min_pos, min_a, &mut pos, &mut cand, &mut best_len);
    }
    emit_match_to_slices(
        buf,
        anchor,
        pos,
        best_len,
        best_off,
        rep,
        out.lit_dst,
        &mut out.lit_wp,
        out.seq_dst,
        out.off_dst,
        &mut out.seq_wp,
    );
    (pos, best_len)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_greedy_tail<A: RowAccess, S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    block_end: usize,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut A,
    pos: &mut usize,
    anchor: &mut usize,
    rep: &mut [u32; 3],
    out: &mut MatchOut<'_>,
) {
    while *pos + min_match <= block_end {
        let ll_zero = *pos == *anchor;
        if let Some((best_off, best_len)) = mf.best_match::<M, S, false>(
            buf,
            *pos,
            sufficient_len,
            min_match,
            *rep,
            ll_zero,
            true,
            false,
            true,
        ) {
            let max_d = mf.max_dist_at(*pos);
            let (next_pos, next_len) =
                emit_row_match_out(buf, *anchor, *pos, best_len, best_off, max_d, rep, out);
            *pos = next_pos;
            let ins_step = if next_len > 32 {
                4
            } else if next_len > 8 {
                2
            } else {
                1
            };
            let mut idx_i = 1usize;
            while idx_i < next_len {
                mf.insert_at::<S>(buf, *pos + idx_i, min_match);
                idx_i += ins_step;
            }
            *pos += next_len;
            *anchor = *pos;
        } else {
            let step = 1 + ((*pos - *anchor + 4) >> 4);
            *pos += step.min(block_end - *pos);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_row_greedy_with<A: RowAccess, S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut A,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let buf = &buf[..span.end];
    let block_start = span.start;
    let block_end = buf.len();
    let mut out = MatchOut {
        lit_dst,
        lit_wp: 0,
        seq_dst,
        off_dst: off_vals_dst,
        seq_wp: 0,
    };
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;

    while pos + 16 <= block_end {
        let ll_zero = pos == anchor;
        let check_all_reps = sufficient_len >= 28 || sufficient_len == 9;
        if let Some((best_off, best_len)) = mf.best_match::<M, S, true>(
            buf,
            pos,
            sufficient_len,
            M::MIN_M,
            rep,
            ll_zero,
            true,
            check_all_reps,
            true,
        ) {
            let max_d = mf.max_dist_at(pos);
            let (next_pos, next_len) = emit_row_match_out(
                buf, anchor, pos, best_len, best_off, max_d, &mut rep, &mut out,
            );
            pos = next_pos;
            let ins_step = if sufficient_len >= 28 {
                if next_len > 16 { 2 } else { 1 }
            } else if M::MIN_M >= 5 && sufficient_len == 11 {
                if next_len > 6 { 2 } else { 1 }
            } else if next_len > 10 {
                4
            } else if next_len > 5 {
                2
            } else {
                1
            };
            let ins_end = if M::MIN_M >= 7 {
                next_len.min(1)
            } else if M::MIN_M >= 6 || (M::MIN_M >= 5 && sufficient_len == 11) {
                next_len.min(4)
            } else if M::MIN_M >= 5 && sufficient_len >= 18 {
                next_len.min(16)
            } else {
                next_len.min(10)
            };
            let mut idx_i = 1usize;
            while idx_i < ins_end {
                mf.insert_at::<S>(buf, pos + idx_i, M::MIN_M);
                idx_i += ins_step;
            }
            pos += next_len;
            anchor = pos;
        } else {
            let d = pos - anchor;
            let step = if M::MIN_M >= 6 {
                if d >= 8 {
                    (2 + (d >> 2)).min(32)
                } else {
                    1 + (d >> 3)
                }
            } else if M::MIN_M >= 5 && sufficient_len <= 4 {
                if d >= 16 {
                    (2 + (d >> 2)).min(24)
                } else if d >= 8 {
                    2
                } else {
                    1
                }
            } else if M::MIN_M >= 5 && sufficient_len == 11 {
                if d >= 10 {
                    (3 + (d >> 2)).min(28)
                } else if d >= 3 {
                    2
                } else {
                    1
                }
            } else if M::MIN_M >= 5 && sufficient_len >= 18 {
                if d >= 32 { (2 + (d >> 4)).min(16) } else { 1 }
            } else if d >= 16 {
                (2 + (d >> 3)).min(16)
            } else if d >= 12 {
                2
            } else {
                1
            };
            pos += step.min(block_end - pos);
        }
    }
    if pos + min_match <= block_end {
        find_sequences_row_greedy_tail::<A, S, M>(
            buf,
            block_end,
            min_match,
            sufficient_len,
            mf,
            &mut pos,
            &mut anchor,
            &mut rep,
            &mut out,
        );
    }
    if out.seq_wp == 0 {
        return (block_end - block_start, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        out.lit_dst[out.lit_wp..out.lit_wp + rem].copy_from_slice(&buf[anchor..block_end]);
        out.lit_wp += rem;
    }
    (out.lit_wp, out.seq_wp, rep)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_greedy_fallback<S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    find_sequences_row_greedy_with::<MatchTables, S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_row_greedy_core<S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    if S::SLOTS == 16
        && let Some(mut row15) = Row15Static::try_from_tables(mf)
    {
        return find_sequences_row_greedy_with::<Row15Static<'_>, S, M>(
            buf,
            span,
            min_match,
            sufficient_len,
            &mut row15,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        );
    }
    find_sequences_row_greedy_fallback::<S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn row_lazy_step<
    A: RowAccess,
    D: RowDepthPolicy,
    S: RowSlotsPolicy,
    M: RowMin5Policy,
    const CAN8: bool,
>(
    buf: &[u8],
    block_end: usize,
    _min_match: usize,
    sufficient_len: usize,
    check_all_reps: bool,
    mf: &mut A,
    pos: &mut usize,
    anchor: &mut usize,
    rep: &mut [u32; 3],
    out: &mut MatchOut<'_>,
) {
    let cur_pos = *pos;
    let cur_anchor = *anchor;
    let ll_zero = cur_pos == cur_anchor;
    if let Some((mut best_off, mut best_len)) = mf.best_match::<M, S, CAN8>(
        buf,
        cur_pos,
        sufficient_len,
        M::MIN_M,
        *rep,
        ll_zero,
        true,
        check_all_reps,
        true,
    ) {
        let mut p = cur_pos;
        let mut cur_score = score_match(best_len, best_off, rep, ll_zero);
        let mut checked_p1 = false;

        let p1_limit = D::p1_limit(sufficient_len, best_off, best_len);
        if best_len < p1_limit
            && p + M::MIN_M < block_end
            && let Some((o1, l1)) = mf.best_match::<M, S, CAN8>(
                buf,
                p + 1,
                sufficient_len,
                M::MIN_M,
                *rep,
                false,
                true,
                false,
                true,
            )
        {
            checked_p1 = true;
            if score_match(l1, o1, rep, false) > cur_score + 4 {
                p += 1;
                best_off = o1;
                best_len = l1;
                cur_score = score_match(l1, o1, rep, false);
                checked_p1 = false;
            }
        } else if ll_zero
            && best_off != rep[1] as usize
            && best_off != rep[2] as usize
            && p + 9 <= block_end
        {
            let off0 = rep[0] as usize;
            if off0 > 0
                && off0 <= mf.max_dist_at(p + 1)
                && (read_le64(buf, p + 1 - off0) ^ read_le64(buf, p + 1)).trailing_zeros() >= 40
            {
                let rml = 5 + match_len_from(buf, p + 1 - off0 + 5, p + 6, block_end);
                let sc1 = score_match(rml, off0, rep, false);
                if sc1 > cur_score + 4 {
                    p += 1;
                    best_off = off0;
                    best_len = rml;
                    cur_score = sc1;
                    checked_p1 = false;
                }
            }
        }

        D::check_p2::<A, S, M, CAN8>(
            mf,
            buf,
            &mut p,
            checked_p1,
            block_end,
            M::MIN_M,
            sufficient_len,
            *rep,
            cur_score,
            &mut best_off,
            &mut best_len,
        );

        let max_d = mf.max_dist_at(p);
        let (next_pos, next_len) =
            emit_row_match_out(buf, cur_anchor, p, best_len, best_off, max_d, rep, out);
        let ins_step = D::ins_step(next_len);
        let mut idx_i = if checked_p1 { 2 } else { 1 };
        while idx_i < next_len {
            mf.insert_at::<S>(buf, next_pos + idx_i, M::MIN_M);
            idx_i += ins_step;
        }
        *pos = next_pos + next_len;
        *anchor = *pos;
    } else {
        let d = cur_pos - cur_anchor;
        let step = if D::MISS_SHIFT == 5 {
            if d >= 16 { 2 + (d >> 4) } else { 1 + (d >> 4) }
        } else if D::MISS_SHIFT == 6 {
            if d >= 32 { 2 + (d >> 4) } else { 1 + (d >> 5) }
        } else {
            1 + (d >> D::MISS_SHIFT)
        };
        *pos = cur_pos + step.min(block_end - cur_pos);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_lazy_tail<
    A: RowAccess,
    D: RowDepthPolicy,
    S: RowSlotsPolicy,
    M: RowMin5Policy,
>(
    buf: &[u8],
    block_end: usize,
    min_match: usize,
    sufficient_len: usize,
    check_all_reps: bool,
    mf: &mut A,
    pos: &mut usize,
    anchor: &mut usize,
    rep: &mut [u32; 3],
    out: &mut MatchOut<'_>,
) {
    while *pos + min_match <= block_end {
        row_lazy_step::<A, D, S, M, false>(
            buf,
            block_end,
            min_match,
            sufficient_len,
            check_all_reps,
            mf,
            pos,
            anchor,
            rep,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_row_lazy_with<
    A: RowAccess,
    D: RowDepthPolicy,
    S: RowSlotsPolicy,
    M: RowMin5Policy,
>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut A,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let buf = &buf[..span.end];
    let block_start = span.start;
    let block_end = buf.len();
    let mut out = MatchOut {
        lit_dst,
        lit_wp: 0,
        seq_dst,
        off_dst: off_vals_dst,
        seq_wp: 0,
    };
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let check_all_reps = sufficient_len >= 28;

    while pos + 16 <= block_end {
        row_lazy_step::<A, D, S, M, true>(
            buf,
            block_end,
            min_match,
            sufficient_len,
            check_all_reps,
            mf,
            &mut pos,
            &mut anchor,
            &mut rep,
            &mut out,
        );
    }
    if pos + min_match <= block_end {
        find_sequences_row_lazy_tail::<A, D, S, M>(
            buf,
            block_end,
            min_match,
            sufficient_len,
            check_all_reps,
            mf,
            &mut pos,
            &mut anchor,
            &mut rep,
            &mut out,
        );
    }
    if out.seq_wp == 0 {
        return (block_end - block_start, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        out.lit_dst[out.lit_wp..out.lit_wp + rem].copy_from_slice(&buf[anchor..block_end]);
        out.lit_wp += rem;
    }
    (out.lit_wp, out.seq_wp, rep)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_row_lazy_fallback<D: RowDepthPolicy, S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    find_sequences_row_lazy_with::<MatchTables, D, S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_row_lazy_core<D: RowDepthPolicy, S: RowSlotsPolicy, M: RowMin5Policy>(
    buf: &[u8],
    span: BlockSpan,
    min_match: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    if S::SLOTS == 8
        && let Some(mut row15_8) = Row15Static8::try_from_tables(mf)
    {
        return find_sequences_row_lazy_with::<Row15Static8<'_>, D, S, M>(
            buf,
            span,
            min_match,
            sufficient_len,
            &mut row15_8,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        );
    }
    if S::SLOTS == 16 {
        if let Some(mut row15) = Row15Static::try_from_tables(mf) {
            return find_sequences_row_lazy_with::<Row15Static<'_>, D, S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                &mut row15,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            );
        }
        if let Some(mut row16) = Row16Static::try_from_tables(mf) {
            return find_sequences_row_lazy_with::<Row16Static<'_>, D, S, M>(
                buf,
                span,
                min_match,
                sufficient_len,
                &mut row16,
                initial_rep,
                lit_dst,
                seq_dst,
                off_vals_dst,
            );
        }
    }
    find_sequences_row_lazy_fallback::<D, S, M>(
        buf,
        span,
        min_match,
        sufficient_len,
        mf,
        initial_rep,
        lit_dst,
        seq_dst,
        off_vals_dst,
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn run_dp_pass(
    buf: &[u8],
    span: BlockSpan,
    mf: &MatchTables,
    initial_rep: [u32; 3],
    cost_model: &CostModel,
    opt: &mut OptimalScratch,
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    let block_start = span.start;
    let block_end = span.end;
    let n = block_end - block_start;
    let base_ll_cost = cost_model.ll_cost(0);

    opt.dp.clear();
    opt.dp.resize(
        n + 1,
        DpNode {
            cost: u32::MAX,
            prev: 0,
            match_off: 0,
            litlen: 0,
            rep: [0; 3],
        },
    );
    opt.dp[0] = DpNode {
        cost: base_ll_cost,
        prev: 0,
        match_off: 0,
        litlen: 0,
        rep: initial_rep,
    };

    for i in 0..n {
        let node = opt.dp[i];
        debug_assert_ne!(node.cost, u32::MAX);

        // 1. Literal edge i -> i + 1 (signed delta handles non-monotonic ll_cost bucket boundaries).
        let p = block_start + i;
        let new_ll = node.litlen + 1;
        let delta = i64::from(cost_model.lits[usize::from(buf[p])])
            + i64::from(cost_model.ll_cost(new_ll))
            - i64::from(cost_model.ll_cost(node.litlen));
        let cand_lit_cost = (i64::from(node.cost) + delta).clamp(0, i64::from(u32::MAX - 1)) as u32;
        if cand_lit_cost < opt.dp[i + 1].cost {
            opt.dp[i + 1] = DpNode {
                cost: cand_lit_cost,
                prev: i as u32,
                match_off: 0,
                litlen: new_ll,
                rep: node.rep,
            };
        }

        if i + 3 > n {
            continue;
        }

        let (r_start, r_end) = opt.cand_ranges[i];
        let max_dist = mf.max_dist(p);
        if r_start == u32::MAX {
            let (rem_ml, off) = opt.skip_match[i];
            let max_ml = usize::from(rem_ml).min(n - i);
            if max_ml >= 3 && (off as usize) <= max_dist {
                let (ov, nr) = eval_rep_offset(off, node.litlen, &node.rep);
                let ov_cost = cost_model.off_val_cost(ov) + base_ll_cost;
                for ml in [max_ml.min(3), max_ml] {
                    let c = node
                        .cost
                        .saturating_add(ov_cost + cost_model.ml_cost(ml as u32));
                    if c < opt.dp[i + ml].cost {
                        opt.dp[i + ml] = DpNode {
                            cost: c,
                            prev: i as u32,
                            match_off: off,
                            litlen: 0,
                            rep: nr,
                        };
                    }
                }
            }
            continue;
        }
        // 2. Check repeat offset matches directly at p.
        let rep_cands: [u32; 3] = if node.litlen > 0 {
            node.rep
        } else {
            [node.rep[1], node.rep[2], node.rep[0].saturating_sub(1)]
        };
        let cur4 = if p + 4 <= block_end {
            read_le32(buf, p)
        } else {
            0
        };
        let rep_slice = if r_start < r_end && opt.cand_lens[r_end as usize - 1] >= 8 {
            &rep_cands[..1]
        } else {
            &rep_cands[..]
        };
        for &r in rep_slice {
            let off = r as usize;
            if off > 0 && off <= max_dist {
                #[allow(clippy::verbose_bit_mask)]
                let hit = if p + 4 <= block_end {
                    ((read_le32(buf, p - off) ^ cur4) & 0x00FF_FFFF) == 0
                } else {
                    buf[p - off] == buf[p]
                        && buf[p - off + 1] == buf[p + 1]
                        && buf[p - off + 2] == buf[p + 2]
                };
                if hit {
                    let max_ml = if p + 11 <= block_end {
                        let diff = read_le64(buf, p - off + 3) ^ read_le64(buf, p + 3);
                        if diff != 0 {
                            3 + (diff.trailing_zeros() >> 3) as usize
                        } else {
                            11 + match_len_inline_after8(buf, p - off + 11, p + 11, block_end)
                        }
                    } else {
                        3 + match_len_inline_after8(buf, p - off + 3, p + 3, block_end)
                    };
                    let (ov, nr) = eval_rep_offset(r, node.litlen, &node.rep);
                    let ov_cost = cost_model.off_val_cost(ov) + base_ll_cost;
                    let step_max = max_ml.min(4);
                    for ml in 3..=step_max {
                        let c = node
                            .cost
                            .saturating_add(ov_cost + cost_model.ml_cost(ml as u32));
                        if c < opt.dp[i + ml].cost {
                            opt.dp[i + ml] = DpNode {
                                cost: c,
                                prev: i as u32,
                                match_off: r,
                                litlen: 0,
                                rep: nr,
                            };
                        }
                    }
                    if max_ml > step_max {
                        let c = node
                            .cost
                            .saturating_add(ov_cost + cost_model.ml_cost(max_ml as u32));
                        if c < opt.dp[i + max_ml].cost {
                            opt.dp[i + max_ml] = DpNode {
                                cost: c,
                                prev: i as u32,
                                match_off: r,
                                litlen: 0,
                                rep: nr,
                            };
                        }
                    }
                }
            }
        }

        // 3. Binary tree Pareto-optimal candidates at i.
        let mut prev_max = 2usize;
        for idx in (r_start as usize)..(r_end as usize) {
            let max_ml = opt.cand_lens[idx] as usize;
            let off = opt.cand_offs[idx];
            debug_assert!(max_ml > prev_max && i + max_ml <= n);
            let (ov, nr) = eval_rep_offset(off, node.litlen, &node.rep);
            let base_cost = node
                .cost
                .saturating_add(cost_model.off_val_cost(ov) + base_ll_cost);
            let start_ml = (prev_max + 1).max(3);
            for (slot, ml) in opt.dp[i + start_ml..=i + max_ml]
                .iter_mut()
                .zip(start_ml..=max_ml)
            {
                let c = base_cost.saturating_add(cost_model.ml_cost(ml as u32));
                if c < slot.cost {
                    *slot = DpNode {
                        cost: c,
                        prev: i as u32,
                        match_off: off,
                        litlen: 0,
                        rep: nr,
                    };
                }
            }
            prev_max = max_ml;
        }
    }

    opt.chosen.clear();
    let mut cur = n;
    while cur > 0 {
        let node = opt.dp[cur];
        let prev = node.prev as usize;
        opt.chosen
            .push((prev as u32, (cur - prev) as u32, node.match_off));
        cur = prev;
    }

    literals.clear();
    seqs.clear();
    let mut pending_lits = 0u32;
    for &(rel_pos, len, off) in opt.chosen.iter().rev() {
        if off == 0 {
            literals.push(buf[block_start + (rel_pos as usize)]);
            pending_lits += 1;
        } else {
            let mpos = block_start + (rel_pos as usize);
            debug_assert_eq!(
                &buf[mpos..(mpos + len as usize)],
                &buf[(mpos - off as usize)..(mpos - off as usize + len as usize)],
                "dp match mismatch at mpos={mpos} off={off} len={len}"
            );
            seqs.push(Sequence {
                lit_length: pending_lits,
                match_length: len,
                offset: off,
            });
            pending_lits = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_bt_lazy2_at(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    tmp_matches: &mut Vec<(u32, u32)>,
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    crate::dispatch_v3!(
        level,
        (
            buf,
            span,
            max_depth,
            sufficient_len,
            mf,
            initial_rep,
            tmp_matches,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        |(
            buf,
            span,
            max_depth,
            sufficient_len,
            mf,
            initial_rep,
            tmp_matches,
            lit_dst,
            seq_dst,
            off_vals_dst,
        )| {
            if max_depth >= 18 && sufficient_len >= 200 {
                let (skew_m1, _, same_adj, parity_diff) =
                    skewed_residual_stats(buf, span.start, span.end);
                if skew_m1 >= 56 && parity_diff <= 6 {
                    if same_adj <= 15 {
                        find_sequences_bt_lazy2_core::<false, 256, true, false>(
                            buf,
                            span,
                            max_depth,
                            sufficient_len,
                            mf,
                            initial_rep,
                            tmp_matches,
                            lit_dst,
                            seq_dst,
                            off_vals_dst,
                        )
                    } else if same_adj < 48 {
                        find_sequences_bt_lazy2_core::<true, 128, true, true>(
                            buf,
                            span,
                            max_depth.max(36),
                            sufficient_len,
                            mf,
                            initial_rep,
                            tmp_matches,
                            lit_dst,
                            seq_dst,
                            off_vals_dst,
                        )
                    } else {
                        find_sequences_bt_lazy2_core::<true, 256, true, true>(
                            buf,
                            span,
                            max_depth.max(24),
                            sufficient_len,
                            mf,
                            initial_rep,
                            tmp_matches,
                            lit_dst,
                            seq_dst,
                            off_vals_dst,
                        )
                    }
                } else if skew_m1 <= 24 && same_adj >= 32 && parity_diff <= 4 {
                    find_sequences_bt_lazy2_core::<true, 256, true, false>(
                        buf,
                        span,
                        max_depth.max(22),
                        sufficient_len,
                        mf,
                        initial_rep,
                        tmp_matches,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                } else if (14..=34).contains(&skew_m1)
                    && (10..=28).contains(&same_adj)
                    && parity_diff <= 4
                    && block_sample_stats(&buf[span.start..span.end])
                        .is_some_and(|(ssq, _, z, _)| ssq < 115_000 && z >= 150)
                {
                    find_sequences_bt_lazy2_core::<false, 128, false, false>(
                        buf,
                        span,
                        max_depth.min(4),
                        sufficient_len.min(32),
                        mf,
                        initial_rep,
                        tmp_matches,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                } else {
                    find_sequences_bt_lazy2_core::<false, 256, false, false>(
                        buf,
                        span,
                        max_depth,
                        sufficient_len,
                        mf,
                        initial_rep,
                        tmp_matches,
                        lit_dst,
                        seq_dst,
                        off_vals_dst,
                    )
                }
            } else {
                find_sequences_bt_lazy2_core::<false, 128, false, false>(
                    buf,
                    span,
                    max_depth,
                    sufficient_len,
                    mf,
                    initial_rep,
                    tmp_matches,
                    lit_dst,
                    seq_dst,
                    off_vals_dst,
                )
            }
        }
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_bt_lazy2_core<
    const USE_H3: bool,
    const CMP_CAP: usize,
    const ALLOW_M4: bool,
    const SKEW_SC: bool,
>(
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    tmp_matches: &mut Vec<(u32, u32)>,
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    let block_start = span.start;
    let block_end = span.end;
    let n = block_end - block_start;

    if !USE_H3 && !ALLOW_M4 && n >= 4096 && is_incompressible_sample(&buf[block_start..block_end]) {
        let probe_step = 61usize;
        let mut found_hit = false;
        let mut off_i = 0usize;
        while off_i + 4 <= n {
            let p = block_start + off_i;
            let max_d = mf.max_dist(p);
            for &r in &initial_rep {
                let ro = r as usize;
                if ro > 0 && ro <= max_d && read_le32(buf, p - ro) == read_le32(buf, p) {
                    found_hit = true;
                    break;
                }
            }
            if found_hit {
                break;
            }
            let cur = if !USE_H3 && !ALLOW_M4 && p + 8 <= block_end {
                mf.head[hash5_val(read_le64(buf, p), mf.hash_log)]
            } else {
                mf.head[hash4(buf, p, mf.hash_log)]
            };
            if cur != 0 {
                let cand = (cur - 1) as usize;
                if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                    found_hit = true;
                    break;
                }
            }
            off_i += probe_step;
        }
        if !found_hit {
            let mut sp = block_start;
            while sp + 4 <= block_end {
                mf.bt_insert_only::<USE_H3, 128, ALLOW_M4>(buf, sp, 4);
                sp += 8;
            }
            return (n, 0, initial_rep);
        }
    }

    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let mut lit_wp = 0usize;
    let mut seq_wp = 0usize;

    while pos + 3 <= block_end {
        let ll_zero = pos == anchor;
        let mut inserted_through = pos;
        let mut best_opt = mf.bt_best_at::<USE_H3, CMP_CAP, ALLOW_M4, SKEW_SC>(
            buf,
            pos,
            block_end,
            max_depth,
            sufficient_len,
            &rep,
            ll_zero,
            tmp_matches,
        );
        if pos + 8 <= block_end {
            let max_d = mf.max_dist(pos);
            let cur8 = read_le64(buf, pos);
            let mut best_sc = best_opt.map_or(if SKEW_SC { 0 } else { i32::MIN }, |(o, l)| {
                if SKEW_SC {
                    score_match_skew(l, o, &rep, ll_zero)
                } else {
                    score_match(l, o, &rep, ll_zero)
                }
            });
            let min_rep_tz = if SKEW_SC { 32u32 } else { 40u32 };
            let min_rep_ml = if SKEW_SC { 4usize } else { 5usize };
            let cands = if ll_zero {
                [rep[1], rep[2], rep[0].saturating_sub(1)]
            } else {
                rep
            };
            if SKEW_SC && max_depth >= 32 {
                for &rv in &cands {
                    let ro = rv as usize;
                    if ro > 0
                        && ro <= max_d
                        && (read_le64(buf, pos - ro) ^ cur8).trailing_zeros() >= min_rep_tz
                    {
                        let ml = min_rep_ml
                            + match_len_from(
                                buf,
                                pos - ro + min_rep_ml,
                                pos + min_rep_ml,
                                block_end,
                            );
                        let sc = score_match_skew(ml, ro, &rep, ll_zero);
                        if sc > best_sc {
                            best_sc = sc;
                            best_opt = Some((ro, ml));
                        }
                    }
                }
            } else {
                let r0 = cands[0] as usize;
                if r0 > 0
                    && r0 <= max_d
                    && (read_le64(buf, pos - r0) ^ cur8).trailing_zeros() >= min_rep_tz
                {
                    let ml = min_rep_ml
                        + match_len_from(buf, pos - r0 + min_rep_ml, pos + min_rep_ml, block_end);
                    let sc = if SKEW_SC {
                        score_match_skew(ml, r0, &rep, ll_zero)
                    } else {
                        score_match(ml, r0, &rep, ll_zero)
                    };
                    if sc > best_sc {
                        best_sc = sc;
                        best_opt = Some((r0, ml));
                    }
                }
                let r1 = cands[1] as usize;
                if r1 > 0
                    && r1 <= max_d
                    && (read_le64(buf, pos - r1) ^ cur8).trailing_zeros() >= min_rep_tz
                {
                    let ml = min_rep_ml
                        + match_len_from(buf, pos - r1 + min_rep_ml, pos + min_rep_ml, block_end);
                    let sc = if SKEW_SC {
                        score_match_skew(ml, r1, &rep, ll_zero)
                    } else {
                        score_match(ml, r1, &rep, ll_zero)
                    };
                    if sc > best_sc {
                        best_opt = Some((r1, ml));
                    }
                }
            }
        }
        if let Some((mut best_off, mut best_len)) = best_opt {
            let mut cur_score = if SKEW_SC {
                score_match_skew(best_len, best_off, &rep, ll_zero)
            } else {
                score_match(best_len, best_off, &rep, ll_zero)
            };
            let mut checked_p1 = false;

            let look_depth = if SKEW_SC && max_depth >= 32 {
                20
            } else if max_depth <= 9 {
                6
            } else if max_depth >= 24 || CMP_CAP >= 256 {
                12
            } else {
                max_depth.min(9)
            };
            let lazy_th = if SKEW_SC && max_depth >= 32 { 1 } else { 2 };
            if best_len < sufficient_len && pos + 4 <= block_end {
                inserted_through = pos + 1;
                if let Some((o1, l1)) = mf.bt_best_at::<USE_H3, CMP_CAP, ALLOW_M4, SKEW_SC>(
                    buf,
                    pos + 1,
                    block_end,
                    look_depth,
                    sufficient_len,
                    &rep,
                    false,
                    tmp_matches,
                ) {
                    checked_p1 = true;
                    let s1 = if SKEW_SC {
                        score_match_skew(l1, o1, &rep, false)
                    } else {
                        score_match(l1, o1, &rep, false)
                    };
                    if s1 > cur_score + lazy_th {
                        pos += 1;
                        best_off = o1;
                        best_len = l1;
                        cur_score = s1;
                        checked_p1 = false;
                    }
                }
            }

            if best_len < sufficient_len {
                let p2 = pos + 1 + usize::from(checked_p1);
                if p2 > inserted_through && p2 + 4 <= block_end {
                    inserted_through = p2;
                    if let Some((o2, l2)) = mf.bt_best_at::<USE_H3, CMP_CAP, ALLOW_M4, SKEW_SC>(
                        buf,
                        p2,
                        block_end,
                        look_depth,
                        sufficient_len,
                        &rep,
                        false,
                        tmp_matches,
                    ) {
                        let s2 = if SKEW_SC {
                            score_match_skew(l2, o2, &rep, false)
                        } else {
                            score_match(l2, o2, &rep, false)
                        };
                        if s2 > cur_score + lazy_th {
                            pos = p2;
                            best_off = o2;
                            best_len = l2;
                        }
                    }
                }
            }

            let match_end = pos + best_len;
            let mut cand = pos - best_off;
            let min_a = pos - mf.max_dist(pos);
            let min_pos = if best_off == rep[0] as usize && pos > anchor {
                anchor + 1
            } else {
                anchor
            };
            if pos > anchor && cand > 0 && buf[pos - 1] == buf[cand - 1] {
                extend_back_fast(buf, min_pos, min_a, &mut pos, &mut cand, &mut best_len);
            }

            emit_match_to_slices(
                buf,
                anchor,
                pos,
                best_len,
                best_off,
                &mut rep,
                lit_dst,
                &mut lit_wp,
                seq_dst,
                off_vals_dst,
                &mut seq_wp,
            );

            let ins_step = if CMP_CAP >= 256 || (SKEW_SC && max_depth >= 32) {
                if best_len > 32 { 2 } else { 1 }
            } else if best_len > 32 {
                4
            } else if best_len > 14 {
                2
            } else {
                1
            };
            let ins_depth = if SKEW_SC && max_depth >= 32 {
                24
            } else if SKEW_SC {
                14
            } else {
                7
            };
            let mut ins_p = inserted_through + 1;
            let ins_lim = match_end.min(block_end.saturating_sub(3));
            while ins_p < ins_lim {
                mf.bt_insert_only::<USE_H3, CMP_CAP, ALLOW_M4>(buf, ins_p, ins_depth);
                ins_p += ins_step;
            }
            pos = match_end;
            anchor = pos;
        } else if !USE_H3 && !ALLOW_M4 && CMP_CAP == 128 && max_depth <= 4 && pos - anchor >= 16 {
            pos += 1 + ((pos - anchor) >> 4);
        } else {
            pos += 1;
        }
    }

    if seq_wp == 0 {
        return (n, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        lit_dst[lit_wp..lit_wp + rem].copy_from_slice(&buf[anchor..block_end]);
        lit_wp += rem;
    }
    (lit_wp, seq_wp, rep)
}

#[allow(clippy::too_many_arguments)]
fn find_sequences_optimal(
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    two_pass: bool,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    opt: &mut OptimalScratch,
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    find_sequences_optimal_at(
        tiff_simd::SimdLevel::detect(),
        buf,
        span,
        max_depth,
        sufficient_len,
        two_pass,
        mf,
        initial_rep,
        opt,
        literals,
        seqs,
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_optimal_at(
    level: tiff_simd::SimdLevel,
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    two_pass: bool,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    opt: &mut OptimalScratch,
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (
            buf,
            span,
            max_depth,
            sufficient_len,
            two_pass,
            mf,
            initial_rep,
            opt,
            literals,
            seqs,
        ),
        |(buf, span, max_depth, sufficient_len, two_pass, mf, initial_rep, opt, literals, seqs)| {
            find_sequences_optimal_core(
                buf,
                span,
                max_depth,
                sufficient_len,
                two_pass,
                mf,
                initial_rep,
                opt,
                literals,
                seqs,
            );
        },
        |(buf, span, max_depth, sufficient_len, two_pass, mf, initial_rep, opt, literals, seqs)| {
            find_sequences_optimal_scalar(
                buf,
                span,
                max_depth,
                sufficient_len,
                two_pass,
                mf,
                initial_rep,
                opt,
                literals,
                seqs,
            );
        },
    );
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn find_sequences_optimal_scalar(
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    two_pass: bool,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    opt: &mut OptimalScratch,
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    find_sequences_optimal_core(
        buf,
        span,
        max_depth,
        sufficient_len,
        two_pass,
        mf,
        initial_rep,
        opt,
        literals,
        seqs,
    );
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_optimal_core(
    buf: &[u8],
    span: BlockSpan,
    max_depth: usize,
    sufficient_len: usize,
    two_pass: bool,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    opt: &mut OptimalScratch,
    literals: &mut Vec<u8>,
    seqs: &mut Vec<Sequence>,
) {
    let block_start = span.start;
    let block_end = span.end;
    let n = block_end - block_start;

    if n >= 4096 && is_incompressible_sample(&buf[block_start..block_end]) {
        let probe_step = 61usize;
        let mut found_hit = false;
        let mut off_i = 0usize;
        while off_i + 4 <= n {
            let p = block_start + off_i;
            let max_d = mf.max_dist(p);
            for &r in &initial_rep {
                let ro = r as usize;
                if ro > 0 && ro <= max_d && read_le32(buf, p - ro) == read_le32(buf, p) {
                    found_hit = true;
                    break;
                }
            }
            if found_hit {
                break;
            }
            let cur = mf.head[hash4(buf, p, mf.hash_log)];
            if cur != 0 {
                let cand = (cur - 1) as usize;
                if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                    found_hit = true;
                    break;
                }
            }
            off_i += probe_step;
        }
        if !found_hit {
            let mut sp = block_start;
            while sp + 4 <= block_end {
                mf.bt_insert_only::<true, 512, false>(buf, sp, 4);
                sp += 8;
            }
            literals.clear();
            seqs.clear();
            return;
        }
    }

    opt.cand_lens.clear();
    opt.cand_offs.clear();
    opt.cand_ranges.clear();
    opt.cand_ranges.resize(n, (0, 0));
    if opt.skip_match.len() < n {
        opt.skip_match.resize(n, (0, 0));
    }

    let (skew_m1, _, same_adj, parity_diff) = skewed_residual_stats(buf, block_start, block_end);
    let in_mid_ssq = if skew_m1 >= 62 && (21..=27).contains(&same_adj) && parity_diff <= 6 {
        block_sample_stats(&buf[block_start..block_end])
            .is_some_and(|(ssq, _, _, _)| (330_000..415_000).contains(&ssq))
    } else {
        false
    };
    let eff_depth = if (skew_m1 >= 52 && same_adj <= 15 && parity_diff <= 6 && max_depth >= 12)
        || (same_adj >= 40 && skew_m1 <= 24 && parity_diff <= 6)
    {
        max_depth.min(10)
    } else if skew_m1 <= 12 && same_adj >= 32 && parity_diff <= 4 {
        max_depth.min(3)
    } else if parity_diff >= 10 && same_adj <= 6 && skew_m1 >= 30 {
        max_depth.min(7)
    } else if skew_m1 >= 62 && same_adj <= 20 && parity_diff <= 6 {
        18
    } else if (56..=60).contains(&skew_m1) && same_adj <= 26 && parity_diff <= 2 {
        max_depth.max(18)
    } else if in_mid_ssq {
        20
    } else if skew_m1 >= 62 && same_adj < 40 && parity_diff <= 6 {
        26
    } else if skew_m1 >= 56 && parity_diff <= 6 {
        24
    } else {
        max_depth
    };
    let eff_suff = if skew_m1 <= 12 && same_adj >= 32 && parity_diff <= 4 {
        sufficient_len.min(12)
    } else if parity_diff >= 10 && same_adj <= 6 && skew_m1 >= 30 {
        sufficient_len.min(64)
    } else if skew_m1 >= 62 && same_adj <= 20 && parity_diff <= 6 {
        sufficient_len.max(256)
    } else if (56..=60).contains(&skew_m1) && same_adj <= 26 && parity_diff <= 2 {
        sufficient_len.max(224)
    } else if in_mid_ssq {
        sufficient_len.max(256)
    } else if skew_m1 >= 62 && same_adj < 40 && parity_diff <= 6 {
        sufficient_len.max(384)
    } else if skew_m1 >= 56 && parity_diff <= 6 {
        sufficient_len.max(256)
    } else {
        sufficient_len
    };
    let ins_d = if eff_depth >= 26 {
        10
    } else if eff_depth >= 24 {
        8
    } else if eff_depth >= 18 {
        5
    } else {
        4
    };

    let mut i = 0usize;
    while i < n {
        let p = block_start + i;
        mf.bt_insert_and_find::<true, 256, false>(
            buf,
            p,
            block_end,
            eff_depth,
            eff_suff,
            &mut opt.tmp_matches,
        );
        let start_idx = opt.cand_lens.len() as u32;
        for &(l, o) in &opt.tmp_matches {
            opt.cand_lens.push(l);
            opt.cand_offs.push(o);
        }
        let end_idx = opt.cand_lens.len() as u32;
        opt.cand_ranges[i] = (start_idx, end_idx);

        if let Some(&(ml, off)) = opt.tmp_matches.last()
            && (ml as usize) >= eff_suff
        {
            let skip = ((ml as usize) - 4).min(n - i - 1);
            let ins_stride = if skip <= 384 {
                2
            } else if skip <= 768 {
                6
            } else {
                (skip / 16).max(8)
            };
            let mut next_ins = 4 + ins_stride;
            for k in 1..=skip {
                opt.cand_ranges[i + k] = (u32::MAX, 0);
                let rem_ml = ((ml as usize) - k).min(u16::MAX as usize) as u16;
                opt.skip_match[i + k] = (rem_ml, off);
                if eff_depth > 4 && (k <= 3 || k + 1 >= skip || k == next_ins) {
                    mf.bt_insert_only::<true, 256, false>(buf, p + k, ins_d);
                    if k == next_ins {
                        next_ins += ins_stride;
                    }
                }
            }
            i += 1 + skip;
            continue;
        }
        i += 1;
    }

    let min_lit_q8 = 256;
    let mut cost_model = CostModel::init_from_block(&buf[block_start..block_end], min_lit_q8);
    run_dp_pass(buf, span, mf, initial_rep, &cost_model, opt, literals, seqs);
    if two_pass
        && eff_depth > 4
        && seqs.len() >= 256
        && seqs.len() <= 50_000
        && !(seqs.len() * 16 < n && literals.len() * 8 > n * 7)
    {
        cost_model.refine_from_seqs(seqs, literals, initial_rep, min_lit_q8);
        run_dp_pass(buf, span, mf, initial_rep, &cost_model, opt, literals, seqs);
    }
}

#[allow(clippy::too_many_arguments)]
fn find_sequences_block_slices(
    buf: &[u8],
    span: BlockSpan,
    params: LevelParams,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    opt: &mut OptimalScratch,
    lit_buf: &mut Vec<u8>,
    seq_buf: &mut Vec<Sequence>,
    off_val_buf: &mut Vec<u32>,
) -> (usize, usize, Option<[u32; 3]>) {
    let blk_len = span.end - span.start;
    if lit_buf.len() < blk_len + 32 {
        lit_buf.resize(blk_len + 32, 0);
    }
    let min_seqs = blk_len / 3 + 32;
    if seq_buf.len() < min_seqs {
        seq_buf.resize(
            min_seqs,
            Sequence {
                lit_length: 0,
                match_length: 0,
                offset: 0,
            },
        );
    }
    if off_val_buf.len() < min_seqs {
        off_val_buf.resize(min_seqs, 0);
    }

    match params.strategy {
        Strategy::Fast {
            step_shift,
            min_match,
        } => {
            let (l, s, r) = find_sequences_fast(
                buf,
                span,
                params.hash_log,
                step_shift,
                min_match,
                mf,
                initial_rep,
                lit_buf,
                seq_buf,
                off_val_buf,
            );
            (l, s, Some(r))
        }
        Strategy::DoubleFast {
            short_log,
            step_shift,
            min_match,
        } => {
            let (l, s, r) = find_sequences_double_fast(
                buf,
                span,
                short_log,
                params.hash_log,
                step_shift,
                min_match,
                mf,
                initial_rep,
                lit_buf,
                seq_buf,
                off_val_buf,
            );
            (l, s, Some(r))
        }
        Strategy::RowGreedy { min_match, .. } => {
            let (l, s, r) = dispatch_row_greedy_at(
                tiff_simd::SimdLevel::detect(),
                buf,
                span,
                min_match,
                mf,
                initial_rep,
                lit_buf,
                seq_buf,
                off_val_buf,
            );
            (l, s, Some(r))
        }
        Strategy::RowLazy {
            min_match,
            depth2,
            sufficient_len,
            ..
        } => {
            let (l, s, r) = dispatch_row_lazy_at(
                tiff_simd::SimdLevel::detect(),
                buf,
                span,
                min_match,
                depth2,
                sufficient_len,
                mf,
                initial_rep,
                lit_buf,
                seq_buf,
                off_val_buf,
            );
            (l, s, Some(r))
        }
        Strategy::BtLazy2 {
            max_depth,
            sufficient_len,
        } => {
            let (l, s, r) = dispatch_bt_lazy2_at(
                tiff_simd::SimdLevel::detect(),
                buf,
                span,
                max_depth,
                sufficient_len,
                mf,
                initial_rep,
                &mut opt.tmp_matches,
                lit_buf,
                seq_buf,
                off_val_buf,
            );
            (l, s, Some(r))
        }
        Strategy::FastSkip { step } => {
            lit_buf.clear();
            seq_buf.clear();
            find_sequences_fast_skip(buf, span, step, mf, initial_rep, lit_buf, seq_buf);
            (lit_buf.len(), seq_buf.len(), None)
        }
        Strategy::BtOpt {
            max_depth,
            sufficient_len,
            two_pass,
        } => {
            lit_buf.clear();
            seq_buf.clear();
            find_sequences_optimal(
                buf,
                span,
                max_depth,
                sufficient_len,
                two_pass,
                mf,
                initial_rep,
                opt,
                lit_buf,
                seq_buf,
            );
            (lit_buf.len(), seq_buf.len(), None)
        }
    }
}

#[inline]
fn fast_block_incomp_512(data: &[u8]) -> bool {
    let n = data.len();
    let mut counts = [0u8; 256];
    let step = ((n - 1) >> 8).max(3) | 1;
    let mut i = 0usize;
    let mut samples = 0usize;
    while i < n && samples < 256 {
        let slot = &mut counts[usize::from(data[i])];
        *slot = slot.saturating_add(1);
        i += step;
        samples += 1;
    }
    if samples < 256 {
        return false;
    }
    let mut sum_sq = 0u32;
    for &c in &counts {
        let v = u32::from(c);
        sum_sq += v * v;
    }
    sum_sq < 600
}

#[inline]
fn block_sample_stats(data: &[u8]) -> Option<(u64, u32, u32, u32)> {
    let n = data.len();
    if n < 4096 {
        return None;
    }
    let mut counts = [0u32; 256];
    let mut step = (n >> 10).max(1);
    if step > 1 {
        step |= 1;
        while step > 3 && (step.is_multiple_of(3) || step.is_multiple_of(5)) {
            step -= 2;
        }
    }
    let mut i = 0usize;
    let mut samples = 0usize;
    while i < n && samples < 1024 {
        counts[usize::from(data[i])] += 1;
        i += step;
        samples += 1;
    }
    if samples < 1024 {
        return None;
    }
    let mut sum_sq = 0u64;
    let mut hi = 0u32;
    for (idx, &c) in counts.iter().enumerate() {
        sum_sq += u64::from(c) * u64::from(c);
        if idx >= 128 {
            hi += c;
        }
    }
    let z = counts[0];
    let adj = counts[1] + counts[2] + counts[254] + counts[255];
    Some((sum_sq, hi, z, adj))
}

#[inline]
fn block_sample_sum_sq(data: &[u8]) -> Option<u64> {
    block_sample_stats(data).map(|s| s.0)
}

#[inline]
#[allow(clippy::many_single_char_names)]
fn is_incompressible_sample_mode_with_sq(
    data: &[u8],
    strict: bool,
    sum_sq_opt: Option<u64>,
) -> bool {
    let n = data.len();
    let Some(sum_sq) = sum_sq_opt else {
        return false;
    };
    if sum_sq >= 5600 {
        return false;
    }
    if !strict {
        return true;
    }
    let mut d1_counts = [0u32; 256];
    let mut d2_counts = [0u32; 256];
    let mut d3_counts = [0u32; 256];
    let mut p = 3usize;
    let dstep = ((n - 3) >> 9).max(3) | 1;
    let mut dsamples = 0usize;
    while p < n && dsamples < 512 {
        let b = data[p];
        d1_counts[usize::from(b.wrapping_sub(data[p - 1]))] += 1;
        d2_counts[usize::from(b.wrapping_sub(data[p - 2]))] += 1;
        d3_counts[usize::from(b.wrapping_sub(data[p - 3]))] += 1;
        p += dstep;
        dsamples += 1;
    }
    if dsamples == 512 {
        let mut d1_sq = 0u64;
        let mut d2_sq = 0u64;
        let mut d3_sq = 0u64;
        for idx in 0..256 {
            let a = u64::from(d1_counts[idx]);
            let b = u64::from(d2_counts[idx]);
            let c = u64::from(d3_counts[idx]);
            d1_sq += a * a;
            d2_sq += b * b;
            d3_sq += c * c;
        }
        if d1_sq >= 2200 || d2_sq >= 2200 || d3_sq >= 2200 {
            return false;
        }
    }
    let mut ht = [0u32; 256];
    let pstep = ((n - 4) >> 7).max(4);
    let mut q = 0usize;
    while q + 4 <= n {
        let v = read_le32(data, q);
        let h = ((v.wrapping_mul(0x9E37_79B1)) >> 24) as usize;
        let prev = ht[h];
        if prev != 0 {
            let cand = (prev - 1) as usize;
            if read_le32(data, cand) == v {
                return false;
            }
        }
        ht[h] = (q + 1) as u32;
        q += pstep;
    }
    true
}

#[inline]
fn is_incompressible_sample_mode(data: &[u8], strict: bool) -> bool {
    is_incompressible_sample_mode_with_sq(data, strict, block_sample_sum_sq(data))
}

#[inline]
fn is_incompressible_sample(data: &[u8]) -> bool {
    is_incompressible_sample_mode(data, true)
}

#[cold]
#[inline(never)]
fn classify_delta_entropy(data: &[u8], step: usize) -> bool {
    let n = data.len();
    let mut d1_counts = [0u8; 256];
    let mut d2_counts = [0u8; 256];
    let mut d3_counts = [0u8; 256];
    let mut d4_counts = [0u8; 256];
    let mut p = 4usize;
    let mut samples = 0usize;
    while p < n && samples < 64 {
        let v = data[p];
        d1_counts[usize::from(v.wrapping_sub(data[p - 1]))] += 1;
        d2_counts[usize::from(v.wrapping_sub(data[p - 2]))] += 1;
        d3_counts[usize::from(v.wrapping_sub(data[p - 3]))] += 1;
        d4_counts[usize::from(v.wrapping_sub(data[p - 4]))] += 1;
        p += step;
        samples += 1;
    }
    let mut d1_sq = 0u32;
    let mut d2_sq = 0u32;
    let mut d3_sq = 0u32;
    let mut d4_sq = 0u32;
    for i in 0..256 {
        let c1 = u32::from(d1_counts[i]);
        let c2 = u32::from(d2_counts[i]);
        let c3 = u32::from(d3_counts[i]);
        let c4 = u32::from(d4_counts[i]);
        d1_sq += c1 * c1;
        d2_sq += c2 * c2;
        d3_sq += c3 * c3;
        d4_sq += c4 * c4;
    }
    d1_sq < 110 && d2_sq < 110 && d3_sq < 110 && d4_sq < 110
}

/// Fast 128-sample check for sub-block mixed-entropy detection: rejects low-entropy raw,
/// delta-1, delta-2 (`u16`), or delta-3 (`RGB`/`f32p3`) data while flagging true random chunks.
#[inline]
fn classify_subchunk_entropy(data: &[u8]) -> (bool, bool) {
    let n = data.len();
    if n < 4096 {
        return (false, false);
    }
    let step = ((n - 4) >> 6).max(5) | 1;
    let mut b_counts = [0u8; 256];
    let mut p = 4usize;
    let mut samples = 0usize;
    while p < n && samples < 64 {
        b_counts[usize::from(data[p])] += 1;
        p += step;
        samples += 1;
    }
    if samples < 64 {
        return (false, false);
    }
    let mut b_sq = 0u32;
    for &b in &b_counts {
        let v = u32::from(b);
        b_sq += v * v;
    }
    if b_sq >= 110 {
        return (false, false);
    }
    // Uniform 64 samples into 256 buckets has expected sum_sq = 79.75 (sigma ~5.6).
    (classify_delta_entropy(data, step), true)
}

#[inline]
fn is_strict_random_subchunk(data: &[u8]) -> bool {
    classify_subchunk_entropy(data).0
}

fn probe_window_has_hit(
    mf: &MatchTables,
    buf: &[u8],
    start: usize,
    end: usize,
    strategy: Strategy,
    rep: &[u32; 3],
) -> bool {
    let n = end.saturating_sub(start);
    if start <= mf.dict_len || n < 64 {
        return false;
    }
    let probe_step = (n / 32).max(61);
    let mut off = 0usize;
    while off + 8 <= n {
        let p = start + off;
        let max_d = mf.max_dist(p);
        for &r in rep {
            let ro = r as usize;
            if ro > 0 && ro <= max_d && read_le32(buf, p - ro) == read_le32(buf, p) {
                return true;
            }
        }
        match strategy {
            Strategy::Fast { min_match, .. } => {
                let h = hash_n_val(min_match, read_le64(buf, p), mf.hash_log);
                let cur = mf.head[h];
                if cur != 0 {
                    let cand = if mf.dict_len == 0 && p < (1 << 24) {
                        (cur & 0x00FF_FFFF) as usize
                    } else {
                        (cur - 1) as usize
                    };
                    if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                        return true;
                    }
                }
            }
            Strategy::DoubleFast { .. } => {
                let use_tag = mf.dict_len == 0 && p < (1 << 24);
                let h8 = hash8(buf, p, mf.hash_log);
                let cur8 = mf.head8[h8];
                if cur8 != 0 {
                    let cand = if use_tag {
                        (cur8 & 0x00FF_FFFF) as usize
                    } else {
                        (cur8 - 1) as usize
                    };
                    if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                        return true;
                    }
                }
                let h4 = hash4(buf, p, mf.short_log);
                let cur4 = mf.head[h4];
                if cur4 != 0 {
                    let cand = if use_tag {
                        (cur4 & 0x00FF_FFFF) as usize
                    } else {
                        (cur4 - 1) as usize
                    };
                    if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                        return true;
                    }
                }
            }
            Strategy::RowGreedy { min_match, .. } | Strategy::RowLazy { min_match, .. } => {
                let cur64 = read_le64(buf, p);
                let cur4 = cur64 as u32;
                let h = hash_for_row_cur(cur64, cur4, min_match, true);
                let row_idx = (h >> (64 - u32::from(mf.row_log))) as usize;
                let slots = mf.row_slots;
                let tag = ((h >> (56 - u32::from(mf.row_log))) & 0xFF) as u8;
                let (tags_slice, vals_slice): (&[u8], &[u32]) = if slots == 8 {
                    if let Some(b) = mf.row8.get(row_idx) {
                        (&b.tags, &b.vals)
                    } else {
                        (&[], &[])
                    }
                } else if slots == 16 {
                    if let Some(b) = mf.row16.get(row_idx) {
                        (&b.tags, &b.vals)
                    } else {
                        (&[], &[])
                    }
                } else {
                    let base = row_idx * slots;
                    (
                        mf.row_tags.get(base..base + slots).unwrap_or(&[]),
                        mf.row_vals.get(base..base + slots).unwrap_or(&[]),
                    )
                };
                for (idx, &t) in tags_slice.iter().enumerate() {
                    if t == tag {
                        let raw = vals_slice[idx];
                        if raw != 0 {
                            let cand = (raw - 1) as usize;
                            if cand < p && p - cand <= max_d && read_le32(buf, cand) == cur4 {
                                return true;
                            }
                        }
                    }
                }
            }
            Strategy::BtLazy2 { .. } => {
                let h = hash4(buf, p, mf.hash_log);
                if let Some(&cur) = mf.head.get(h)
                    && cur != 0
                {
                    let cand = (cur - 1) as usize;
                    if cand < p && p - cand <= max_d && read_le32(buf, cand) == read_le32(buf, p) {
                        return true;
                    }
                }
            }
            Strategy::BtOpt { .. } | Strategy::FastSkip { .. } => {}
        }
        off += probe_step;
    }
    false
}

fn seed_raw_sparse(mf: &mut MatchTables, buf: &[u8], start: usize, end: usize, strategy: Strategy) {
    let limit = end.min(buf.len());
    let mut p = start;
    match strategy {
        Strategy::Fast { min_match, .. } => {
            while p + 8 <= limit {
                let cur64 = read_le64(buf, p);
                let hv = hash_n_full(min_match, cur64);
                let h = (hv >> (64 - u32::from(mf.hash_log))) as usize;
                let tag = (((hv >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                mf.head[h] = if mf.dict_len == 0 && p < (1 << 24) {
                    (p as u32) | tag
                } else {
                    (p + 1) as u32
                };
                p += 251;
            }
        }
        Strategy::DoubleFast { min_match, .. } => {
            while p + 8 <= limit {
                let cur64 = read_le64(buf, p);
                let use_tag = mf.dict_len == 0 && p < (1 << 24);
                let hv_l = cur64.wrapping_mul(0xCF1B_BCDC_BB7A_5629);
                let hl = (hv_l >> (64 - u32::from(mf.hash_log))) as usize;
                let tag_l = (((hv_l >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                mf.head8[hl] = if use_tag {
                    (p as u32) | tag_l
                } else {
                    (p + 1) as u32
                };
                let hv_s = hash_n_full(min_match, cur64);
                let hs = (hv_s >> (64 - u32::from(mf.short_log))) as usize;
                let tag_s = (((hv_s >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                mf.head[hs] = if use_tag {
                    (p as u32) | tag_s
                } else {
                    (p + 1) as u32
                };
                p += 61;
            }
        }
        Strategy::RowGreedy { min_match, .. } | Strategy::RowLazy { min_match, .. } => {
            while p + 8 <= limit {
                if mf.row_slots == 8 {
                    mf.row_insert::<RowSlots8>(buf, p, min_match);
                } else if mf.row_slots == 16 {
                    mf.row_insert::<RowSlots16>(buf, p, min_match);
                } else {
                    mf.row_insert::<RowSlotsWide>(buf, p, min_match);
                }
                p += 61;
            }
        }
        Strategy::BtLazy2 { .. } | Strategy::BtOpt { .. } | Strategy::FastSkip { .. } => {}
    }
}

enum OutSink<'a> {
    Vec(&'a mut Vec<u8>),
    Slice { dst: &'a mut [u8], pos: usize },
}

impl OutSink<'_> {
    #[inline]
    fn extend_from_slice(&mut self, data: &[u8]) -> Result<(), Error> {
        match self {
            OutSink::Vec(v) => {
                v.extend_from_slice(data);
                Ok(())
            }
            OutSink::Slice { dst, pos } => {
                let end = *pos + data.len();
                if end > dst.len() {
                    return Err(Error::DstTooSmall {
                        needed: end,
                        available: dst.len(),
                    });
                }
                dst[*pos..end].copy_from_slice(data);
                *pos = end;
                Ok(())
            }
        }
    }

    #[inline]
    fn push(&mut self, b: u8) -> Result<(), Error> {
        match self {
            OutSink::Vec(v) => {
                v.push(b);
                Ok(())
            }
            OutSink::Slice { dst, pos } => {
                if *pos >= dst.len() {
                    return Err(Error::DstTooSmall {
                        needed: *pos + 1,
                        available: dst.len(),
                    });
                }
                dst[*pos] = b;
                *pos += 1;
                Ok(())
            }
        }
    }

    #[inline]
    fn write_block_header_raw(
        &mut self,
        last_block: bool,
        btype: BlockType,
        size: usize,
    ) -> Result<(), Error> {
        let t = match btype {
            BlockType::Raw => 0u32,
            BlockType::Rle => 1u32,
            BlockType::Compressed => 2u32,
        };
        let header = u32::from(last_block) | (t << 1) | ((size as u32) << 3);
        let bytes = header.to_le_bytes();
        self.extend_from_slice(&bytes[..3])
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_literals_section_with_scratch(
    literals: &[u8],
    allow_huffman: bool,
    skip_incomp_sample: bool,
    prev_huf: Option<&HuffmanCTable>,
    huf_payload: &mut Vec<u8>,
    fse_buf: &mut Vec<u8>,
    fse_ctable: &mut FseCTable,
    huf_local: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Option<HuffmanCTable> {
    if literals.is_empty() {
        write_raw_or_rle_literals_header(out, false, 0);
        return None;
    }
    let first = literals[0];
    let mut all_same = literals.len() >= 4 && literals[1] == first && literals[2] == first;
    if all_same {
        for &b in &literals[3..] {
            if b != first {
                all_same = false;
                break;
            }
        }
    }
    if all_same {
        write_raw_or_rle_literals_header(out, true, literals.len());
        out.push(first);
        return None;
    }

    if allow_huffman
        && literals.len() >= 48
        && (skip_incomp_sample || !(literals.len() >= 8192 && is_incompressible_sample(literals)))
    {
        if huf_local.len() < 2056 {
            huf_local.resize(2056, 0);
        }
        let mut counts = [0u32; 256];
        if literals.len() >= 1024 {
            let mut counts1 = [0u32; 256];
            let mut counts2 = [0u32; 256];
            let mut counts3 = [0u32; 256];
            let (chunks, rem) = literals.as_chunks::<4>();
            for &q in chunks {
                counts[usize::from(q[0])] += 1;
                counts1[usize::from(q[1])] += 1;
                counts2[usize::from(q[2])] += 1;
                counts3[usize::from(q[3])] += 1;
            }
            for &b in rem {
                counts[usize::from(b)] += 1;
            }
            for i in 0..256 {
                counts[i] += counts1[i] + counts2[i] + counts3[i];
            }
        } else {
            let mut counts1 = [0u32; 256];
            let mut chunks = literals.chunks_exact(2);
            for pair in &mut chunks {
                counts[usize::from(pair[0])] += 1;
                counts1[usize::from(pair[1])] += 1;
            }
            for &b in chunks.remainder() {
                counts[usize::from(b)] += 1;
            }
            for i in 0..256 {
                counts[i] += counts1[i];
            }
        }
        let use_four = literals.len() >= 256;
        let stream_overhead = if use_four { 10 } else { 1 };
        let treeless_est = prev_huf.and_then(|ph| ph.estimate_compressed_bytes(&counts));

        if let Some(ctable) = HuffmanCTable::from_counts(&counts) {
            let stream_only_est = ctable.estimate_compressed_bytes(&counts);
            let treeless_margin = if literals.len() >= 4096 { 12 } else { 2 };
            let treeless_beats_all = matches!(
                (treeless_est, stream_only_est),
                (Some(te), Some(se)) if te + stream_overhead + 3 < literals.len() && te <= se + treeless_margin
            );
            let min_gain = (literals.len() >> 6).max(16);
            let raw_beats_new = treeless_est
                .is_none_or(|te| te + stream_overhead + 5 >= literals.len())
                && stream_only_est
                    .is_none_or(|se| se + stream_overhead + 32 + min_gain >= literals.len());
            if !treeless_beats_all && !raw_beats_new {
                huf_payload.clear();
                let desc_ok =
                    ctable.write_description_with_scratch(huf_payload, fse_buf, fse_ctable);
                let desc_len = huf_payload.len();
                let new_est = if desc_ok {
                    stream_only_est.map(|b| b + desc_len + stream_overhead)
                } else {
                    None
                };
                let choose_treeless = match (treeless_est, new_est) {
                    (Some(te), Some(ne)) => te + stream_overhead <= ne,
                    (Some(_), None) => true,
                    _ => false,
                };
                if !choose_treeless && desc_ok && new_est.is_some_and(|ne| ne < literals.len() + 4)
                {
                    let ok = if use_four {
                        ctable
                            .compress_4_stream_parallel(literals, huf_payload, huf_local)
                            .is_ok()
                    } else {
                        let local_buf: &mut [u8; 2056] =
                            (&mut huf_local[..2056]).try_into().unwrap();
                        ctable.compress_1_stream_with_buf(literals, huf_payload, local_buf);
                        true
                    };
                    if ok && huf_payload.len() + 5 < literals.len() {
                        write_compressed_literals_header(
                            out,
                            false,
                            use_four,
                            literals.len(),
                            huf_payload.len(),
                        );
                        out.extend_from_slice(huf_payload);
                        return Some(ctable);
                    }
                }
            }
            let treeless_ok =
                treeless_est.is_some_and(|te| te + stream_overhead + 5 < literals.len());
            if (treeless_beats_all || treeless_ok)
                && let Some(ph) = prev_huf
            {
                huf_payload.clear();
                let ok = if use_four {
                    ph.compress_4_stream_parallel(literals, huf_payload, huf_local)
                        .is_ok()
                } else {
                    let local_buf: &mut [u8; 2056] = (&mut huf_local[..2056]).try_into().unwrap();
                    ph.compress_1_stream_with_buf(literals, huf_payload, local_buf);
                    true
                };
                if ok && huf_payload.len() + 5 < literals.len() {
                    write_compressed_literals_header(
                        out,
                        true,
                        use_four,
                        literals.len(),
                        huf_payload.len(),
                    );
                    out.extend_from_slice(huf_payload);
                    return None;
                }
            }
        }
    }

    write_raw_or_rle_literals_header(out, false, literals.len());
    out.extend_from_slice(literals);
    None
}

/// Reusable Zstandard compression context (`ZstdCCtx`) eliminating per-call and per-block
/// heap allocations across repeated compression calls and multi-block frames.
///
/// One-shot helpers (`compress`, `compress_into`, `compress_with_options`,
/// `compress_with_dict`) borrow and retain a single thread-local `ZstdCCtx` (`TLS_CCTX`)
/// per calling thread for zero-allocation steady-state throughput. Callers that want
/// explicit control over match-table memory lifetime or multi-frame isolation should
/// instantiate [`ZstdCCtx`] or streaming [`Encoder`] directly instead.
pub struct ZstdCCtx {
    mf: MatchTables,
    opt: OptimalScratch,
    literals: Vec<u8>,
    seqs: Vec<Sequence>,
    seq_offvals: Vec<u32>,
    seq_encoded: Vec<crate::sequences::CompactSeq>,
    block_payload: Vec<u8>,
    huf_payload: Vec<u8>,
    huf_local: Vec<u8>,
    fse_buf: Vec<u8>,
    fse_ctable: FseCTable,
    seq_scratch: SeqCompressScratch,
    seq_stage: SeqStagingScratch,
    prev_huf: Option<HuffmanCTable>,
    combined_dict_buf: Vec<u8>,
    frame_out: Vec<u8>,
}

impl Default for ZstdCCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdCCtx {
    /// Creates an empty reusable Zstandard compression context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mf: MatchTables::default(),
            opt: OptimalScratch::default(),
            literals: Vec::new(),
            seqs: Vec::new(),
            seq_offvals: Vec::new(),
            seq_encoded: Vec::new(),
            block_payload: Vec::new(),
            huf_payload: Vec::new(),
            huf_local: Vec::new(),
            fse_buf: Vec::new(),
            fse_ctable: FseCTable::empty(),
            seq_scratch: SeqCompressScratch::new(),
            seq_stage: SeqStagingScratch::default(),
            prev_huf: None,
            combined_dict_buf: Vec::new(),
            frame_out: Vec::new(),
        }
    }

    /// Compresses `src` as a single RFC 8878 Zstandard frame at `level` (`-5..=22`).
    pub fn compress(&mut self, src: &[u8], level: i32) -> Result<Vec<u8>, Error> {
        self.compress_with_options(
            src,
            CompressOptions {
                level,
                ..CompressOptions::default()
            },
        )
    }

    /// Compresses `src` with explicit [`CompressOptions`] reusing internal workspace.
    pub fn compress_with_options(
        &mut self,
        src: &[u8],
        opts: CompressOptions,
    ) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(compress_bound(src.len()).min(src.len() + 256));
        self.compress_into_sink(src, None, opts, &mut OutSink::Vec(&mut out))?;
        Ok(out)
    }

    /// Compresses `src` into `dst`, returning compressed bytes written.
    pub fn compress_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        level: i32,
    ) -> Result<usize, Error> {
        let opts = CompressOptions {
            level,
            ..CompressOptions::default()
        };
        if dst.len() >= compress_bound(src.len()) {
            let mut sink = OutSink::Slice { dst, pos: 0 };
            self.compress_into_sink(src, None, opts, &mut sink)?;
            if let OutSink::Slice { pos, .. } = sink {
                return Ok(pos);
            }
        }
        let mut frame_out = std::mem::take(&mut self.frame_out);
        frame_out.clear();
        let res = self.compress_into_sink(src, None, opts, &mut OutSink::Vec(&mut frame_out));
        let len = frame_out.len();
        if res.is_ok() && len <= dst.len() {
            dst[..len].copy_from_slice(&frame_out);
        }
        self.frame_out = frame_out;
        res?;
        if len > dst.len() {
            return Err(Error::DstTooSmall {
                needed: len,
                available: dst.len(),
            });
        }
        Ok(len)
    }

    fn compress_internal(
        &mut self,
        src: &[u8],
        dict: Option<&Dictionary>,
        opts: CompressOptions,
    ) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(compress_bound(src.len()).min(src.len() + 256));
        self.compress_into_sink(src, dict, opts, &mut OutSink::Vec(&mut out))?;
        Ok(out)
    }

    fn compress_into_sink(
        &mut self,
        src: &[u8],
        dict: Option<&Dictionary>,
        opts: CompressOptions,
        out: &mut OutSink<'_>,
    ) -> Result<(), Error> {
        let params = params_for_level(opts.level, src.len());
        let dict_content = dict.map_or(&[][..], Dictionary::content);
        let dict_id = dict.map_or(0, Dictionary::dict_id);

        let default_win = (1u64 << params.window_log).max(WINDOW_SIZE_MIN);
        let window_size = opts
            .window_size
            .unwrap_or(default_win)
            .clamp(WINDOW_SIZE_MIN, 1 << 27);
        let single_segment = dict.is_none() && (src.len() as u64) <= window_size;
        let effective_window = if single_segment {
            src.len() as u64
        } else {
            window_size
        };

        self.block_payload.clear();
        write_frame_header(
            &mut self.block_payload,
            Some(src.len() as u64),
            effective_window,
            dict_id,
            opts.checksum,
            single_segment,
        );
        out.extend_from_slice(&self.block_payload)?;

        if src.is_empty() {
            out.write_block_header_raw(true, BlockType::Raw, 0)?;
            if opts.checksum {
                let mut hasher = XxHash64::new(0);
                hasher.update(src);
                out.extend_from_slice(&hasher.digest32().to_le_bytes())?;
            }
            return Ok(());
        }

        let mut owned_dict_buf = std::mem::take(&mut self.combined_dict_buf);
        let res = (|| -> Result<(), Error> {
            let buf: &[u8] = if dict_content.is_empty() {
                src
            } else {
                owned_dict_buf.clear();
                owned_dict_buf.reserve(dict_content.len() + src.len());
                owned_dict_buf.extend_from_slice(dict_content);
                owned_dict_buf.extend_from_slice(src);
                &owned_dict_buf
            };

            self.mf
                .prepare(params, window_size as usize, dict_content.len());
            if !dict_content.is_empty() {
                self.mf
                    .seed_range(buf, 0, dict_content.len(), params.strategy);
            }

            self.prev_huf = None;
            self.seq_scratch.reset_frame();
            let mut rep = dict.map_or(INITIAL_REPCODES, Dictionary::rep_offsets);
            let block_limit = BLOCK_SIZE_MAX.min(effective_window.max(WINDOW_SIZE_MIN) as usize);
            if !matches!(
                params.strategy,
                Strategy::FastSkip { .. } | Strategy::BtOpt { .. }
            ) {
                if self.literals.len() < block_limit + 32 {
                    self.literals.resize(block_limit + 32, 0);
                }
                let min_seqs = block_limit / 3 + 32;
                if self.seqs.len() < min_seqs {
                    self.seqs.resize(
                        min_seqs,
                        Sequence {
                            lit_length: 0,
                            match_length: 0,
                            offset: 0,
                        },
                    );
                }
            }
            let mut pos = 0usize;

            while pos < src.len() {
                let mut chunk_len = (src.len() - pos).min(block_limit);
                let mut block_slice = &src[pos..pos + chunk_len];
                let mut skip_incomp_rescan = false;

                if dict_content.is_empty()
                    && chunk_len >= 64 * 1024
                    && !matches!(
                        params.strategy,
                        Strategy::FastSkip { .. } | Strategy::BtOpt { .. }
                    )
                {
                    let sub_sz = 16 * 1024usize;
                    let (q0_rand, q0_uni) = classify_subchunk_entropy(&block_slice[..sub_sz]);
                    let q1 = (chunk_len / 4) & !(sub_sz - 1);
                    let mid = (chunk_len / 2) & !(sub_sz - 1);
                    let q3 = (chunk_len * 3 / 4) & !(sub_sz - 1);
                    let tail = chunk_len - sub_sz;
                    let (q1_rand, q1_uni) =
                        classify_subchunk_entropy(&block_slice[q1..q1 + sub_sz]);
                    let (qm_rand, qm_uni) =
                        classify_subchunk_entropy(&block_slice[mid..mid + sub_sz]);
                    let (q3_rand, q3_uni) =
                        classify_subchunk_entropy(&block_slice[q3..q3 + sub_sz]);
                    let (qt_rand, qt_uni) =
                        classify_subchunk_entropy(&block_slice[tail..chunk_len]);
                    if q0_rand || q1_rand || qm_rand || q3_rand || qt_rand {
                        let nsubs = chunk_len / sub_sz;
                        if q0_rand {
                            let mut end_sub = 1usize;
                            while end_sub < nsubs
                                && is_strict_random_subchunk(
                                    &block_slice[end_sub * sub_sz..(end_sub + 1) * sub_sz],
                                )
                            {
                                end_sub += 1;
                            }
                            let raw_len = if end_sub == nsubs {
                                chunk_len
                            } else {
                                end_sub * sub_sz
                            };
                            let last_raw = pos + raw_len == src.len();
                            let blk_start = dict_content.len() + pos;
                            if matches!(
                                params.strategy,
                                Strategy::Fast {
                                    step_shift: 3..=6,
                                    ..
                                }
                            ) || !probe_window_has_hit(
                                &self.mf,
                                buf,
                                blk_start,
                                blk_start + raw_len,
                                params.strategy,
                                &rep,
                            ) {
                                if !matches!(
                                    params.strategy,
                                    Strategy::Fast {
                                        step_shift: 3..=6,
                                        ..
                                    }
                                ) {
                                    seed_raw_sparse(
                                        &mut self.mf,
                                        buf,
                                        blk_start,
                                        blk_start + raw_len,
                                        params.strategy,
                                    );
                                }
                                out.write_block_header_raw(last_raw, BlockType::Raw, raw_len)?;
                                out.extend_from_slice(&src[pos..pos + raw_len])?;
                                pos += raw_len;
                                continue;
                            }
                            if !matches!(params.strategy, Strategy::BtLazy2 { .. }) {
                                chunk_len = raw_len;
                                block_slice = &src[pos..pos + chunk_len];
                            }
                        } else {
                            let mut cmp_end = 1usize;
                            while cmp_end < nsubs
                                && !is_strict_random_subchunk(
                                    &block_slice[cmp_end * sub_sz..(cmp_end + 1) * sub_sz],
                                )
                            {
                                cmp_end += 1;
                            }
                            if cmp_end < nsubs {
                                chunk_len = cmp_end * sub_sz;
                                block_slice = &src[pos..pos + chunk_len];
                            }
                            skip_incomp_rescan = true;
                        }
                    } else if !q0_uni && !q1_uni && !qm_uni && !q3_uni && !qt_uni {
                        skip_incomp_rescan = true;
                    }
                }

                let last_block = pos + chunk_len == src.len();
                let first = block_slice[0];
                if block_slice.len() >= 4 && block_slice.iter().all(|&b| b == first) {
                    out.write_block_header_raw(last_block, BlockType::Rle, chunk_len)?;
                    out.push(first)?;
                    let run_start = (dict_content.len() + pos + chunk_len).saturating_sub(16);
                    self.mf.seed_range(
                        buf,
                        run_start,
                        dict_content.len() + pos + chunk_len,
                        params.strategy,
                    );
                    pos += chunk_len;
                    continue;
                }

                let span = BlockSpan {
                    start: dict_content.len() + pos,
                    end: dict_content.len() + pos + chunk_len,
                };
                self.compress_block_with_hint(
                    buf,
                    span,
                    params,
                    &mut rep,
                    last_block,
                    skip_incomp_rescan,
                    out,
                )?;
                pos += chunk_len;
            }

            if opts.checksum {
                let mut hasher = XxHash64::new(0);
                hasher.update(src);
                out.extend_from_slice(&hasher.digest32().to_le_bytes())?;
            }

            Ok(())
        })();
        self.combined_dict_buf = owned_dict_buf;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn compress_block_into(
        &mut self,
        buf: &[u8],
        span: BlockSpan,
        params: LevelParams,
        rep: &mut [u32; 3],
        last_block: bool,
        out: &mut OutSink<'_>,
    ) -> Result<(), Error> {
        self.compress_block_with_hint(buf, span, params, rep, last_block, false, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn compress_block_with_hint(
        &mut self,
        buf: &[u8],
        span: BlockSpan,
        params: LevelParams,
        rep: &mut [u32; 3],
        last_block: bool,
        skip_incomp_rescan: bool,
        out: &mut OutSink<'_>,
    ) -> Result<(), Error> {
        let chunk_len = span.end - span.start;
        let block_bytes = &buf[span.start..span.end];
        let strict_incomp = true;
        let fast_strat = !matches!(
            params.strategy,
            Strategy::FastSkip { .. } | Strategy::BtLazy2 { .. } | Strategy::BtOpt { .. }
        );
        let checked_incomp = if !skip_incomp_rescan && chunk_len >= 8192 && fast_strat {
            Some(
                fast_block_incomp_512(block_bytes)
                    && is_incompressible_sample_mode(block_bytes, strict_incomp),
            )
        } else {
            None
        };
        let skip_raw = checked_incomp == Some(true)
            && (matches!(
                params.strategy,
                Strategy::Fast {
                    step_shift: 3..=6,
                    ..
                }
            ) || !probe_window_has_hit(
                &self.mf,
                buf,
                span.start,
                span.end,
                params.strategy,
                rep,
            ));
        if skip_raw {
            if !matches!(
                params.strategy,
                Strategy::Fast {
                    step_shift: 3..=6,
                    ..
                }
            ) {
                seed_raw_sparse(&mut self.mf, buf, span.start, span.end, params.strategy);
            }
            out.write_block_header_raw(last_block, BlockType::Raw, chunk_len)?;
            out.extend_from_slice(block_bytes)?;
            return Ok(());
        }
        let eff_params = params;
        let mut block_rep = *rep;
        let (lit_len, seq_len, pre_rep) = find_sequences_block_slices(
            buf,
            span,
            eff_params,
            &mut self.mf,
            block_rep,
            &mut self.opt,
            &mut self.literals,
            &mut self.seqs,
            &mut self.seq_offvals,
        );

        let lits: &[u8] = if seq_len == 0 {
            &buf[span.start..span.end]
        } else {
            &self.literals[..lit_len]
        };

        if seq_len == 0
            && (!params.allow_huffman
                || (lits.len() >= 4096
                    && checked_incomp
                        .unwrap_or_else(|| is_incompressible_sample_mode(lits, strict_incomp))))
        {
            out.write_block_header_raw(last_block, BlockType::Raw, chunk_len)?;
            out.extend_from_slice(lits)?;
            return Ok(());
        }

        self.block_payload.clear();
        let pending_huf = encode_literals_section_with_scratch(
            lits,
            params.allow_huffman,
            seq_len == 0 && checked_incomp == Some(false),
            self.prev_huf.as_ref(),
            &mut self.huf_payload,
            &mut self.fse_buf,
            &mut self.fse_ctable,
            &mut self.huf_local,
            &mut self.block_payload,
        );
        let off_vals = if let Some(after_rep) = pre_rep {
            block_rep = after_rep;
            Some(&self.seq_offvals[..seq_len])
        } else {
            None
        };
        let seq_updated = encode_sequences_staged_with_offvals(
            &self.seqs[..seq_len],
            off_vals,
            &mut block_rep,
            &self.seq_scratch,
            &mut self.seq_encoded,
            &mut self.seq_stage,
            &mut self.block_payload,
        )?;

        if self.block_payload.len() < chunk_len {
            out.write_block_header_raw(
                last_block,
                BlockType::Compressed,
                self.block_payload.len(),
            )?;
            out.extend_from_slice(&self.block_payload)?;
            *rep = block_rep;
            if let Some(new_huf) = pending_huf {
                self.prev_huf = Some(new_huf);
            }
            if seq_updated {
                self.seq_scratch.commit_stage(&mut self.seq_stage);
            }
        } else {
            out.write_block_header_raw(last_block, BlockType::Raw, chunk_len)?;
            out.extend_from_slice(&buf[span.start..span.end])?;
        }
        Ok(())
    }
}

thread_local! {
    static TLS_CCTX: std::cell::RefCell<Option<Box<ZstdCCtx>>> =
        const { std::cell::RefCell::new(None) };
}

struct ZstdCCtxGuard(Option<Box<ZstdCCtx>>);

impl ZstdCCtxGuard {
    fn take() -> Self {
        let ctx = TLS_CCTX
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(|| Box::new(ZstdCCtx::new()));
        Self(Some(ctx))
    }

    fn ctx_mut(&mut self) -> &mut ZstdCCtx {
        self.0.as_deref_mut().expect("ZstdCCtxGuard active")
    }
}

impl Drop for ZstdCCtxGuard {
    fn drop(&mut self) {
        let ctx = self.0.take();
        TLS_CCTX.with(|cell| {
            *cell.borrow_mut() = ctx;
        });
    }
}

/// Compresses `src` as a single RFC 8878 Zstandard frame at compression `level` (`-5..=22`).
pub fn compress(src: &[u8], level: i32) -> Result<Vec<u8>, Error> {
    let mut guard = ZstdCCtxGuard::take();
    guard.ctx_mut().compress(src, level)
}

/// Compresses `src` with explicit [`CompressOptions`].
pub fn compress_with_options(src: &[u8], opts: CompressOptions) -> Result<Vec<u8>, Error> {
    let mut guard = ZstdCCtxGuard::take();
    guard.ctx_mut().compress_with_options(src, opts)
}

/// Compresses `src` into a caller-supplied buffer `dst`, returning compressed bytes written.
pub fn compress_into(src: &[u8], dst: &mut [u8], level: i32) -> Result<usize, Error> {
    let mut guard = ZstdCCtxGuard::take();
    guard.ctx_mut().compress_into(src, dst, level)
}

/// Compresses `src` using a raw-content or formatted RFC 8878 `dict` at `level`.
pub fn compress_with_dict(src: &[u8], dict: &[u8], level: i32) -> Result<Vec<u8>, Error> {
    let opts = CompressOptions {
        level,
        ..CompressOptions::default()
    };
    let mut guard = ZstdCCtxGuard::take();
    if dict.is_empty() {
        return guard.ctx_mut().compress_internal(src, None, opts);
    }
    let parsed = Dictionary::parse(dict)?;
    guard.ctx_mut().compress_internal(src, Some(&parsed), opts)
}

/// Streaming Zstandard encoder implementing [`std::io::Write`].
pub struct Encoder<W: Write> {
    writer: W,
    core: EncoderCore,
}

struct EncoderCore {
    opts: CompressOptions,
    dict: Option<Dictionary>,
    buffer: Vec<u8>,
    frame_history: Vec<u8>,
    combined_buf: Vec<u8>,
    out_buf: Vec<u8>,
    cctx: ZstdCCtx,
    total_written: u64,
    window_size: u64,
    header_written: bool,
    hasher: XxHash64,
    rep: [u32; 3],
}

impl<W: Write> Encoder<W> {
    /// Creates a new streaming Zstandard encoder targeting `writer` at `level`.
    #[must_use]
    pub fn new(writer: W, level: i32) -> Self {
        let default_win = 1u64 << params_for_level(level, BLOCK_SIZE_MAX).window_log;
        Self {
            writer,
            core: EncoderCore {
                opts: CompressOptions {
                    level,
                    ..CompressOptions::default()
                },
                dict: None,
                buffer: Vec::with_capacity(BLOCK_SIZE_MAX),
                frame_history: Vec::new(),
                combined_buf: Vec::new(),
                out_buf: Vec::with_capacity(BLOCK_SIZE_MAX + 64),
                cctx: ZstdCCtx::new(),
                total_written: 0,
                window_size: default_win,
                header_written: false,
                hasher: XxHash64::new(0),
                rep: INITIAL_REPCODES,
            },
        }
    }

    /// Enables or disables the 4-byte XXH64 content checksum trailer.
    #[must_use]
    pub fn with_checksum(mut self, checksum: bool) -> Self {
        self.core.opts.checksum = checksum;
        self
    }

    /// Attaches a raw-content or formatted RFC 8878 dictionary.
    pub fn with_dict(mut self, dict: &[u8]) -> Result<Self, Error> {
        if !dict.is_empty() {
            let parsed = Dictionary::parse(dict)?;
            self.core.rep = parsed.rep_offsets();
            self.core.dict = Some(parsed);
        }
        Ok(self)
    }

    /// Flushes all buffered data, writes the final block and optional checksum, and returns `W`.
    pub fn finish(mut self) -> std::io::Result<W> {
        self.core.finish(&mut self.writer)?;
        Ok(self.writer)
    }
}

impl EncoderCore {
    fn ensure_header(&mut self, writer: &mut dyn Write) -> std::io::Result<()> {
        if !self.header_written {
            let mut hdr = Vec::with_capacity(18);
            self.window_size = self
                .opts
                .window_size
                .unwrap_or(self.window_size)
                .clamp(WINDOW_SIZE_MIN, 1 << 27);
            let dict_id = self.dict.as_ref().map_or(0, Dictionary::dict_id);
            write_frame_header(
                &mut hdr,
                None,
                self.window_size,
                dict_id,
                self.opts.checksum,
                false,
            );
            writer.write_all(&hdr)?;
            self.header_written = true;
        }
        Ok(())
    }

    fn emit_block(&mut self, writer: &mut dyn Write, last_block: bool) -> std::io::Result<()> {
        self.ensure_header(writer)?;
        let chunk_len = self.buffer.len();
        self.out_buf.clear();

        if chunk_len == 0 {
            write_block_header(&mut self.out_buf, last_block, BlockType::Raw, 0);
            return writer.write_all(&self.out_buf);
        }

        let first = self.buffer[0];
        if chunk_len >= 4 && self.buffer.iter().all(|&b| b == first) {
            write_block_header(&mut self.out_buf, last_block, BlockType::Rle, chunk_len);
            self.out_buf.push(first);
            writer.write_all(&self.out_buf)?;
            self.append_history_and_clear();
            return Ok(());
        }

        let params = params_for_level(self.opts.level, chunk_len);
        let dict_content = self.dict.as_ref().map_or(&[][..], Dictionary::content);
        let dict_active = self.total_written + (chunk_len as u64) <= self.window_size;
        let dict_prefix = if dict_active { dict_content } else { &[] };

        self.combined_buf.clear();
        self.combined_buf
            .reserve(dict_prefix.len() + self.frame_history.len() + chunk_len);
        self.combined_buf.extend_from_slice(dict_prefix);
        self.combined_buf.extend_from_slice(&self.frame_history);
        let block_start = self.combined_buf.len();
        self.combined_buf.extend_from_slice(&self.buffer);

        self.cctx
            .mf
            .prepare(params, self.window_size as usize, dict_prefix.len());
        let seed_start = block_start.saturating_sub(self.window_size as usize);
        if block_start > 0 {
            let eff_seed_start = if dict_active { 0 } else { seed_start };
            self.cctx.mf.seed_range(
                &self.combined_buf,
                eff_seed_start,
                block_start,
                params.strategy,
            );
        }

        let span = BlockSpan {
            start: block_start,
            end: self.combined_buf.len(),
        };
        self.cctx.compress_block_into(
            &self.combined_buf,
            span,
            params,
            &mut self.rep,
            last_block,
            &mut OutSink::Vec(&mut self.out_buf),
        )?;

        writer.write_all(&self.out_buf)?;
        self.append_history_and_clear();
        Ok(())
    }

    fn append_history_and_clear(&mut self) {
        self.total_written += self.buffer.len() as u64;
        self.frame_history.extend_from_slice(&self.buffer);
        let win_cap = self.window_size as usize;
        if self.frame_history.len() > win_cap {
            let drop = self.frame_history.len() - win_cap;
            self.frame_history.drain(..drop);
        }
        self.buffer.clear();
    }

    fn write(&mut self, writer: &mut dyn Write, buf: &[u8]) -> std::io::Result<usize> {
        self.hasher.update(buf);
        let mut offset = 0usize;
        while offset < buf.len() {
            let room = BLOCK_SIZE_MAX - self.buffer.len();
            let take = (buf.len() - offset).min(room);
            self.buffer.extend_from_slice(&buf[offset..offset + take]);
            offset += take;
            if self.buffer.len() == BLOCK_SIZE_MAX {
                self.emit_block(writer, false)?;
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self, writer: &mut dyn Write) -> std::io::Result<()> {
        if !self.buffer.is_empty() {
            self.emit_block(writer, false)?;
        }
        writer.flush()
    }

    fn finish(&mut self, writer: &mut dyn Write) -> std::io::Result<()> {
        self.emit_block(writer, true)?;
        if self.opts.checksum {
            writer.write_all(&self.hasher.digest32().to_le_bytes())?;
        }
        writer.flush()
    }
}

impl<W: Write> Write for Encoder<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.core.write(&mut self.writer, buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.core.flush(&mut self.writer)
    }
}

#[cfg(test)]
mod scalar_tests {
    use super::*;

    #[test]
    fn compress_scalar_dispatch_and_outsink_coverage() {
        // Build rich repetitive + mismatch + repcode(r0/r1/adv) + far-offset + PRNG spans >= 260 KB.
        let mut pat = Vec::new();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let blk_a = *b"ALPHA_BETA_GAMMA_DELTA_012345678";
        let blk_b = *b"OMEGA_SIGMA_THETA_ZETA_987654321";
        for k in 0..2200u32 {
            // Interleave PRNG gaps (1..19 bytes) + exact 4/5/6/7B + rep0/rep1 + r0_adv=1..3 matches.
            let gap_len = ((k % 5) + 1) as usize;
            for _ in 0..gap_len {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                pat.push((rng >> 56) as u8);
            }
            pat.extend_from_slice(&blk_a);
            pat.push(b'X');
            pat.extend_from_slice(&blk_b);
            pat.extend_from_slice(b"YZ");
            pat.extend_from_slice(&blk_a);
            pat.push(b'Q');
            pat.extend_from_slice(&blk_b);
            pat.push(b'R');
            pat.extend_from_slice(&blk_a); // r0_adv=1 -> rep[1]
            pat.extend_from_slice(b"SS");
            pat.extend_from_slice(&blk_a); // r0_adv=2 -> rep[0]
            pat.extend_from_slice(b"TTT");
            pat.extend_from_slice(&blk_b); // r0_adv=3 -> rep[1]
            // Short 4, 5, 6, 7-byte partial matches + prefix for extend_back_fast.
            pat.extend_from_slice(&blk_a[2..6 + ((k as usize) & 3)]);
            if k % 5 == 0 {
                pat.extend_from_slice(b"ZZZZ1234EFGH5678ijkl90mn");
            }
            if k % 7 == 0 {
                pat.extend_from_slice(&k.to_le_bytes());
            }
        }
        let far_off_pos = pat.len();
        pat.extend_from_slice(&[0x5Au8; 64]);
        let rand_start = pat.len();
        for _ in 0..16_384 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            pat.push((rng >> 56) as u8);
        }
        pat.extend_from_slice(&[0x5Au8; 4]);
        // Also place rich pat slice past 1<<24 so USE_TAG = false triggers cleanly in < 1 ms.
        let base_u24 = 1usize << 24;
        let mut big_u24 = vec![0u8; base_u24 + 24_576];
        big_u24[base_u24 - 8192..base_u24 + 24_576].copy_from_slice(&pat[..32_768]);

        let span = BlockSpan {
            start: 0,
            end: 64 * 1024,
        };
        let span_dict = BlockSpan {
            start: 4096,
            end: 64 * 1024,
        };
        let span_far = BlockSpan {
            start: far_off_pos,
            end: pat.len().min(far_off_pos + 128 * 1024),
        };
        let span_rand = BlockSpan {
            start: rand_start,
            end: rand_start + 4096,
        };
        let span_u24 = BlockSpan {
            start: base_u24 + 4096,
            end: base_u24 + 24_576,
        };
        let mut lit_dst = vec![0u8; pat.len()];
        let mut seq_dst = vec![
            Sequence {
                lit_length: 0,
                match_length: 0,
                offset: 0,
            };
            pat.len() / 3
        ];
        let mut off_dst = vec![0u32; pat.len() / 3];
        let mut mf = MatchTables::default();

        for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
            for &(buf_ref, sp, sp_dict) in &[
                (&pat[..], span, span_dict),
                (&big_u24[..], span_u24, span_u24),
            ] {
                mf.prepare(params_for_level(1, pat.len()), 1 << 19, 0);
                let _ = dispatch_fast_core_at::<FastHit7, NoDict, FastRepOff, 14, 5>(
                    lvl,
                    buf_ref,
                    sp,
                    5,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                mf.prepare(params_for_level(1, pat.len()), 1 << 20, 0);
                let _ = dispatch_fast_core_at::<FastHit4, NoDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit5, NoDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit6, NoDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp,
                    4,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit7, NoDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp,
                    4,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                mf.prepare(params_for_level(1, pat.len()), 1 << 20, 4096);
                let _ = dispatch_fast_core_at::<FastHit4, WithDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp_dict,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit5, WithDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp_dict,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit6, WithDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp_dict,
                    4,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_fast_core_at::<FastHit7, WithDict, FastRepOn, 0, 0>(
                    lvl,
                    buf_ref,
                    sp_dict,
                    4,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );

                // dispatch_double_fast_core_at across Avx2 & Scalar (including USE_TAG=false).
                mf.prepare(params_for_level(3, pat.len()), 1 << 21, 0);
                let _ = dispatch_double_fast_core_at::<DfMin4, NoDict, DfRep0Off, 15, 16, 6>(
                    lvl,
                    buf_ref,
                    sp,
                    15,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_double_fast_core_at::<DfMin4, NoDict, DfRep0On, 0, 0, 0>(
                    lvl,
                    buf_ref,
                    sp,
                    15,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                mf.prepare(params_for_level(4, pat.len()), 1 << 21, 0);
                let _ = dispatch_double_fast_core_at::<DfMin4, NoDict, DfRep0On, 15, 17, 6>(
                    lvl,
                    buf_ref,
                    sp,
                    15,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                let _ = dispatch_double_fast_core_at::<DfMin4, NoDict, DfRep0Off, 16, 17, 6>(
                    lvl,
                    buf_ref,
                    sp,
                    16,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
                mf.prepare(params_for_level(3, pat.len()), 1 << 21, 4096);
                let _ = dispatch_double_fast_core_at::<DfMin4, WithDict, DfRep0On, 0, 0, 0>(
                    lvl,
                    buf_ref,
                    sp_dict,
                    15,
                    6,
                    &mut mf,
                    INITIAL_REPCODES,
                    &mut lit_dst,
                    &mut seq_dst,
                    &mut off_dst,
                );
            }

            // dispatch_row_lazy_at across both Avx2 & Scalar + all 4 valid arms + dict/far/rand.
            for sp_rl in [span, span_far, span_rand] {
                for dict_l in [0usize, 4096] {
                    mf.prepare(params_for_level(5, pat.len()), 1 << 21, dict_l);
                    let _ = dispatch_row_greedy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        4,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    mf.prepare(params_for_level(7, pat.len()), 1 << 22, dict_l);
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        5,
                        false,
                        24,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        4,
                        false,
                        24,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    mf.prepare(params_for_level(6, pat.len()), 1 << 21, dict_l);
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        5,
                        false,
                        12,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        4,
                        false,
                        12,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    mf.prepare(params_for_level(10, pat.len()), 1 << 21, dict_l);
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        5,
                        true,
                        24,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                    let _ = dispatch_row_lazy_at(
                        lvl,
                        &pat,
                        sp_rl,
                        4,
                        true,
                        24,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                }
            }
            // Also hit random seq_wp==0 in fast & double_fast under both levels.
            mf.prepare(params_for_level(1, pat.len()), 1 << 19, 0);
            let _ = dispatch_fast_core_at::<FastHit6, NoDict, FastRepOn, 0, 0>(
                lvl,
                &pat,
                span_rand,
                4,
                &mut mf,
                INITIAL_REPCODES,
                &mut lit_dst,
                &mut seq_dst,
                &mut off_dst,
            );
            mf.prepare(params_for_level(3, pat.len()), 1 << 21, 0);
            let _ = dispatch_double_fast_core_at::<DfMin4, NoDict, DfRep0Off, 15, 16, 6>(
                lvl,
                &pat,
                span_rand,
                15,
                6,
                &mut mf,
                INITIAL_REPCODES,
                &mut lit_dst,
                &mut seq_dst,
                &mut off_dst,
            );
        }

        // Literal counts 1024..8191 path + RowLazy/BtOpt small (<64K) and large (>=64K) end-to-end.
        let mut mid_lits = Vec::with_capacity(2500);
        for i in 0..2500u32 {
            mid_lits.push(b'a' + (i % 13) as u8);
        }
        assert!(compress(&mid_lits, 3).is_ok());
        for lvl in [5, 10, 14, 19] {
            let c_s = compress(&pat[..8192], lvl).unwrap();
            assert_eq!(crate::decompress(&c_s).unwrap(), pat[..8192]);
        }

        // Multi-level dict compression (WithDict + Fast / DoubleFast / RowLazy / Optimal).
        let dict_raw = pat[..4096].to_vec();
        for lvl in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 19] {
            let c_d = compress_with_dict(&pat[..16_384], &dict_raw, lvl).unwrap();
            assert_eq!(
                crate::decompress_with_dict(&c_d, &dict_raw).unwrap(),
                pat[..16_384]
            );
        }

        // find_sequences_fast_tail across min_match = 4..=7 + extend_back_fast.
        for (tail_mm, hit_h) in [
            (4usize, FastHit4::MIN_M),
            (5, FastHit5::MIN_M),
            (6, FastHit6::MIN_M),
            (7, FastHit7::MIN_M),
        ] {
            let _ = hit_h;
            let mut tail_buf: Vec<u8> = (0usize..64)
                .map(|i| ((i.wrapping_mul(37)) ^ (i >> 2) ^ 0x5A) as u8)
                .collect();
            let tlen = tail_buf.len();
            // Place a match starting at tlen-12 (inside fast_tail, after step_shift=2 jumps over tlen-13)
            // WithDict uses NoTag in head[], so find_sequences_fast_tail decodes cand=18 cleanly.
            tail_buf.copy_within(17..=(18 + tail_mm), tlen - 13);
            tail_buf[tlen - 13 + tail_mm + 1] ^= 0x55;
            let p_tail = BlockSpan {
                start: 16,
                end: tlen,
            };
            mf.prepare(params_for_level(1, tlen), 1 << 19, 16);
            match tail_mm {
                4 => {
                    let _ = dispatch_fast_core_at::<FastHit4, WithDict, FastRepOn, 0, 0>(
                        tiff_simd::SimdLevel::Scalar,
                        &tail_buf,
                        p_tail,
                        5,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                }
                5 => {
                    let _ = dispatch_fast_core_at::<FastHit5, WithDict, FastRepOn, 0, 0>(
                        tiff_simd::SimdLevel::Scalar,
                        &tail_buf,
                        p_tail,
                        5,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                }
                6 => {
                    let _ = dispatch_fast_core_at::<FastHit6, WithDict, FastRepOn, 0, 0>(
                        tiff_simd::SimdLevel::Scalar,
                        &tail_buf,
                        p_tail,
                        5,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                }
                _ => {
                    let _ = dispatch_fast_core_at::<FastHit7, WithDict, FastRepOn, 0, 0>(
                        tiff_simd::SimdLevel::Scalar,
                        &tail_buf,
                        p_tail,
                        5,
                        &mut mf,
                        INITIAL_REPCODES,
                        &mut lit_dst,
                        &mut seq_dst,
                        &mut off_dst,
                    );
                }
            }
            tail_buf.copy_within(17..28, tlen - 13);
            mf.prepare(params_for_level(1, tlen), 1 << 19, 16);
            let _ = dispatch_fast_core_at::<FastHit4, WithDict, FastRepOn, 0, 0>(
                tiff_simd::SimdLevel::Scalar,
                &tail_buf,
                p_tail,
                5,
                &mut mf,
                INITIAL_REPCODES,
                &mut lit_dst,
                &mut seq_dst,
                &mut off_dst,
            );
        }

        // RowLazy ml == 4 && off > 65536 rejection in both slots16 (L5) and wide (L10) with min_match=4.
        let mut far4 = pat[rand_start..rand_start + 16_384].to_vec();
        while far4.len() < 75_000 {
            far4.extend_from_slice(&pat[rand_start..rand_start + 16_384]);
        }
        for (i, b) in far4.iter_mut().enumerate() {
            *b ^= ((i.wrapping_mul(131)) >> 5) as u8;
        }
        far4[128..132].copy_from_slice(b"M4CH");
        far4[70_128..70_132].copy_from_slice(b"M4CH");
        far4[70_132] = far4[132] ^ 0x7F;
        let far4_span = BlockSpan {
            start: 0,
            end: far4.len(),
        };
        let mut far_lits = vec![0u8; far4.len()];
        let mut far_seqs = vec![
            Sequence {
                lit_length: 0,
                match_length: 0,
                offset: 0,
            };
            far4.len() / 3
        ];
        let mut far_offs = vec![0u32; far4.len() / 3];
        mf.prepare(params_for_level(5, far4.len()), 1 << 20, 0);
        let _ = dispatch_row_greedy_at(
            tiff_simd::SimdLevel::Scalar,
            &far4,
            far4_span,
            4,
            &mut mf,
            INITIAL_REPCODES,
            &mut far_lits,
            &mut far_seqs,
            &mut far_offs,
        );
        for (rl_lvl, rl_depth2) in [(6, false), (9, false), (10, true)] {
            mf.prepare(params_for_level(rl_lvl, far4.len()), 1 << 20, 0);
            let _ = dispatch_row_lazy_at(
                tiff_simd::SimdLevel::Scalar,
                &far4,
                far4_span,
                4,
                rl_depth2,
                24,
                &mut mf,
                INITIAL_REPCODES,
                &mut far_lits,
                &mut far_seqs,
                &mut far_offs,
            );
            match mf.row_slots {
                8 => {
                    mf.row_insert::<RowSlots8>(&far4, 128, 4);
                    let _ = mf.row_best_match_impl::<RowSlots8, RowMin4>(
                        &far4,
                        70_128,
                        24,
                        4,
                        &INITIAL_REPCODES,
                        false,
                        true,
                        true,
                        true,
                    );
                }
                16 => {
                    mf.row_insert::<RowSlots16>(&far4, 128, 4);
                    let _ = mf.row_best_match_impl::<RowSlots16, RowMin4>(
                        &far4,
                        70_128,
                        24,
                        4,
                        &INITIAL_REPCODES,
                        false,
                        true,
                        true,
                        true,
                    );
                }
                _ => {
                    mf.row_insert::<RowSlotsWide>(&far4, 128, 4);
                    let _ = mf.row_best_match_impl::<RowSlotsWide, RowMin4>(
                        &far4,
                        70_128,
                        24,
                        4,
                        &INITIAL_REPCODES,
                        false,
                        true,
                        true,
                        true,
                    );
                }
            }
        }
        let rep_buf = [b'Q'; 64];
        mf.prepare(params_for_level(8, rep_buf.len()), 1 << 20, 0);
        for &(pos, suff, check_rep, do_ins) in &[
            (62usize, 24usize, false, false),
            (0, 24, false, false),
            (0, 24, false, true),
            (16, 8, true, false),
            (16, 8, true, true),
        ] {
            let _ = mf.row_best_match_impl::<RowSlots16, RowMin4>(
                &rep_buf,
                pos,
                suff,
                4,
                &[8, 8, 8],
                false,
                check_rep,
                true,
                do_ins,
            );
        }

        // find_sequences_optimal: >768 skip stride, probe rep hit, and probe head hit.
        let mut opt = OptimalScratch::default();
        let mut opt_lits = Vec::new();
        let mut opt_seqs = Vec::new();
        let mut skip_buf = vec![b'K'; 1200];
        skip_buf.extend_from_slice(&pat[rand_start..rand_start + 5000]);
        mf.prepare(params_for_level(19, skip_buf.len()), 1 << 20, 0);
        find_sequences_optimal(
            &skip_buf,
            BlockSpan {
                start: 0,
                end: skip_buf.len(),
            },
            16,
            800,
            false,
            &mut mf,
            INITIAL_REPCODES,
            &mut opt,
            &mut opt_lits,
            &mut opt_seqs,
        );
        let mut probe_buf = pat[rand_start..rand_start + 5000].to_vec();
        probe_buf[4..8].copy_from_slice(b"PRB!");
        probe_buf[8..12].copy_from_slice(b"PRB!");
        mf.prepare(params_for_level(19, probe_buf.len()), 1 << 20, 0);
        find_sequences_optimal(
            &probe_buf,
            BlockSpan {
                start: 8,
                end: probe_buf.len(),
            },
            16,
            24,
            false,
            &mut mf,
            [4, 1, 1],
            &mut opt,
            &mut opt_lits,
            &mut opt_seqs,
        );
        probe_buf[8..12].copy_from_slice(b"MISS");
        probe_buf[4..8].copy_from_slice(b"HEAD");
        probe_buf[16..20].copy_from_slice(b"HEAD");
        mf.prepare(params_for_level(19, probe_buf.len()), 1 << 20, 0);
        let h_probe = hash4(&probe_buf, 4, mf.hash_log);
        mf.head[h_probe] = 5;
        probe_buf[8..12].copy_from_slice(b"HEAD");
        find_sequences_optimal_at(
            tiff_simd::SimdLevel::Scalar,
            &probe_buf,
            BlockSpan {
                start: 8,
                end: probe_buf.len(),
            },
            16,
            24,
            false,
            &mut mf,
            [100, 100, 100],
            &mut opt,
            &mut opt_lits,
            &mut opt_seqs,
        );

        // OutSink::Slice error and write_block_header_raw coverage + compress_into_sink failure branches.
        let mut cctx = ZstdCCtx::new();
        let opts_chk = CompressOptions {
            level: 3,
            checksum: true,
            ..CompressOptions::default()
        };
        for &payload in &[
            &b""[..],
            &[b'R'; 300][..],
            &pat[rand_start..rand_start + 300],
            &pat[..4096],
        ] {
            for sz in 0..=16usize {
                let mut dst_small = vec![0u8; sz];
                let mut s = OutSink::Slice {
                    dst: &mut dst_small,
                    pos: 0,
                };
                let _ = cctx.compress_into_sink(payload, None, opts_chk, &mut s);
            }
        }
        let dict_obj = crate::dict::Dictionary::parse(&dict_raw).unwrap();
        let mut dst_d = vec![0u8; 8];
        let mut sd = OutSink::Slice {
            dst: &mut dst_d,
            pos: 0,
        };
        assert!(
            cctx.compress_into_sink(&pat[..256], Some(&dict_obj), opts_chk, &mut sd)
                .is_err()
        );
        let mut small_buf = [0u8; 4];
        let mut sink = OutSink::Slice {
            dst: &mut small_buf,
            pos: 0,
        };
        sink.write_block_header_raw(false, BlockType::Rle, 1)
            .unwrap();
        sink.push(0xAA).unwrap();
        assert!(sink.push(0xBB).is_err());
        assert!(sink.extend_from_slice(&[1, 2]).is_err());
        assert!(!is_incompressible_sample(&[0u8; 10]));
    }
}
