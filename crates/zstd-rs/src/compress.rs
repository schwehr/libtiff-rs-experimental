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
    RowLazy {
        row_log: u8,
        row_slots: u8,
        min_match: usize,
        depth2: bool,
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
                (
                    Strategy::Fast {
                        step_shift: if input_len > 256 * 1024 { 5 } else { 4 },
                        min_match: if input_len <= 1024 {
                            5
                        } else if input_len <= 128 * 1024 {
                            6
                        } else {
                            7
                        },
                    },
                    hlog,
                    19,
                    true,
                )
            }
            2 => (
                Strategy::Fast {
                    step_shift: 6,
                    min_match: if input_len <= 1024 {
                        4
                    } else if input_len <= 256 * 1024 {
                        5
                    } else {
                        6
                    },
                },
                15,
                20,
                true,
            ),
            3 => (
                Strategy::DoubleFast {
                    short_log: 15,
                    step_shift: 6,
                    min_match: if input_len <= 1024 { 4 } else { 5 },
                },
                16,
                21,
                true,
            ),
            4 => (
                Strategy::DoubleFast {
                    short_log: 16,
                    step_shift: 6,
                    min_match: if input_len <= 1024 { 4 } else { 5 },
                },
                17,
                21,
                true,
            ),
            5..=6 => (
                Strategy::RowLazy {
                    row_log: 14,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: false,
                    sufficient_len: 12,
                },
                14,
                21,
                true,
            ),
            7..=9 => (
                Strategy::RowLazy {
                    row_log: 14,
                    row_slots: 16,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: false,
                    sufficient_len: 28,
                },
                14,
                22,
                true,
            ),
            10..=12 => (
                Strategy::RowLazy {
                    row_log: 14,
                    row_slots: 32,
                    min_match: if input_len < 65536 { 4 } else { 5 },
                    depth2: true,
                    sufficient_len: 32,
                },
                14,
                23,
                true,
            ),
            13..=15 => (
                Strategy::BtOpt {
                    max_depth: 20 + (level as usize - 13) * 6,
                    sufficient_len: 64,
                    two_pass: false,
                },
                17,
                24,
                true,
            ),
            _ => (
                Strategy::BtOpt {
                    max_depth: if level >= 20 { 44 } else { 19 },
                    sufficient_len: 128,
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

#[inline(always)]
fn read_le32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn read_le64(buf: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap())
}

#[inline]
fn hash4_raw(buf: &[u8], pos: usize) -> u32 {
    read_le32(buf, pos).wrapping_mul(0x9E37_79B1)
}

#[inline]
fn hash4(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    (hash4_raw(buf, pos) >> (32 - u32::from(hash_log))) as usize
}

#[inline]
fn hash3(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    let shift = 32 - u32::from(hash_log);
    let v = u32::from(buf[pos]) | (u32::from(buf[pos + 1]) << 8) | (u32::from(buf[pos + 2]) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> shift) as usize
}

#[inline]
fn hash_for_row(buf: &[u8], pos: usize, min_match: usize) -> u64 {
    if min_match >= 5 && pos + 8 <= buf.len() {
        (read_le64(buf, pos) << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629)
    } else {
        u64::from(hash4_raw(buf, pos)) << 32
    }
}

#[inline]
fn hash4_val(v: u32, hash_log: u8) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - u32::from(hash_log))) as usize
}

#[inline]
fn hash5_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 24).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[inline]
fn hash6_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 16).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[inline]
fn hash7_val(v: u64, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    ((v << 8).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[inline]
fn hash_n_val(min_match: usize, v: u64, hash_log: u8) -> usize {
    match min_match {
        4 => hash4_val(v as u32, hash_log),
        5 => hash5_val(v, hash_log),
        6 => hash6_val(v, hash_log),
        _ => hash7_val(v, hash_log),
    }
}

#[inline]
fn hash8(buf: &[u8], pos: usize, hash_log: u8) -> usize {
    let shift = 64 - u32::from(hash_log);
    (read_le64(buf, pos).wrapping_mul(0xCF1B_BCDC_BB7A_5629) >> shift) as usize
}

#[cold]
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
        1
    } else {
        (32 - off32.leading_zeros()) as i32
    };
    (len as i32) * 4 - off_bits
}

#[derive(Debug, Clone, Copy)]
struct BlockSpan {
    start: usize,
    end: usize,
}

#[derive(Default)]
struct MatchTables {
    head: Vec<u32>,
    head8: Vec<u32>,
    head3: Vec<u32>,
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
                let slen = 1usize << short_log;
                let llen = 1usize << params.hash_log;
                self.head.clear();
                self.head.resize(slen, 0);
                self.head8.clear();
                self.head8.resize(llen, 0);
            }
            Strategy::RowLazy {
                row_log, row_slots, ..
            } => {
                self.row_log = row_log;
                self.row_slots = usize::from(row_slots);
                let num_rows = 1usize << row_log;
                self.row_tags.clear();
                self.row_tags.resize(num_rows * self.row_slots, 0);
                self.row_vals.clear();
                self.row_vals.resize(num_rows * self.row_slots, 0);
                self.row_heads.clear();
                self.row_heads.resize(num_rows, 0);
            }
            Strategy::BtOpt { max_depth, .. } => {
                let hlen = 1usize << params.hash_log;
                self.head.clear();
                self.head.resize(hlen, 0);
                self.head3.clear();
                self.head3.resize(1 << 15, 0);
                let bt_max_bits = if max_depth >= 14 { 22 } else { 20 };
                let bt_cap = window_size.min(1 << bt_max_bits).next_power_of_two().max(1024);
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
    fn row_insert(&mut self, buf: &[u8], pos: usize, min_match: usize) {
        if pos + 4 <= buf.len() {
            let h = hash_for_row(buf, pos, min_match);
            let row_idx = (h >> (64 - u32::from(self.row_log))) as usize;
            let tag = ((h >> (56 - u32::from(self.row_log))) & 0xFF) as u8;
            let mask = (self.row_slots - 1) as u8;
            let slot = usize::from(self.row_heads[row_idx].wrapping_sub(1) & mask);
            self.row_heads[row_idx] = slot as u8;
            let base = row_idx * self.row_slots;
            self.row_tags[base + slot] = tag;
            self.row_vals[base + slot] = (pos + 1) as u32;
        }
    }

    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    fn row_best_match_core<const SLOTS_16: bool, const MIN5: bool>(
        &mut self,
        buf: &[u8],
        pos: usize,
        sufficient_len: usize,
        min_match: usize,
        rep: &[u32; 3],
        ll_zero: bool,
        check_rep: bool,
        do_insert: bool,
    ) -> Option<(usize, usize)> {
        let block_end = buf.len();
        if pos + min_match > block_end {
            return None;
        }
        let max_dist = self.max_dist(pos);
        if max_dist == 0 {
            if do_insert {
                self.row_insert(buf, pos, min_match);
            }
            return None;
        }

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_score = 1i32;
        let can8 = pos + 8 <= block_end;
        let cur64 = if can8 { read_le64(buf, pos) } else { 0 };
        let cur4 = if can8 { cur64 as u32 } else { read_le32(buf, pos) };

        if check_rep {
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
                        let ml = 4 + match_len_inline_after8(buf, cand + 4, pos + 4, block_end);
                        let sc = score_match(ml, off, rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                if do_insert {
                                    self.row_insert(buf, pos, min_match);
                                }
                                return Some((best_off, best_len));
                            }
                        }
                    }
                }
            }
        }

        let h = hash_for_row(buf, pos, min_match);
        let row_idx = (h >> (64 - u32::from(self.row_log))) as usize;
        let tag = ((h >> (56 - u32::from(self.row_log))) & 0xFF) as u8;
        let slots = if SLOTS_16 { 16 } else { self.row_slots };
        let base = row_idx * slots;
        let bcast = u64::from_ne_bytes([tag; 8]);
        let need8 = MIN5 && can8;
        let pos_u32 = pos as u32;
        let max_d_u32 = max_dist as u32;

        if SLOTS_16 {
            let tags_row: &[u8; 16] = (&self.row_tags[base..base + 16]).try_into().unwrap();
            let vals_row: &[u32; 16] = (&self.row_vals[base..base + 16]).try_into().unwrap();
            let t0 = u64::from_le_bytes(tags_row[0..8].try_into().unwrap());
            let t1 = u64::from_le_bytes(tags_row[8..16].try_into().unwrap());
            let z0 = t0 ^ bcast;
            let z1 = t1 ^ bcast;
            let m0 = z0.wrapping_sub(0x0101_0101_0101_0101) & !z0 & 0x8080_8080_8080_8080;
            let m1 = z1.wrapping_sub(0x0101_0101_0101_0101) & !z1 & 0x8080_8080_8080_8080;
            let lo = (((m0 >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56) as u16;
            let hi = (((m1 >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56) as u16;
            let head = usize::from(self.row_heads[row_idx]) & 15;
            let mut rot = (lo | (hi << 8)).rotate_right(head as u32);

            while rot != 0 {
                let tz = rot.trailing_zeros() as usize;
                rot &= rot - 1;
                let slot = (head + tz) & 15;
                let raw = vals_row[slot];
                if raw != 0 {
                    let cand = (raw - 1) as usize;
                    if cand < pos && pos - cand <= max_dist {
                        let off = pos - cand;
                        let ml = if need8 {
                            let diff = read_le64(buf, cand) ^ cur64;
                            if (diff & 0x00FF_FFFF_FFFF) != 0 {
                                continue;
                            }
                            if diff != 0 {
                                let hit_len = (diff.trailing_zeros() >> 3) as usize;
                                if hit_len < best_len {
                                    continue;
                                }
                                hit_len
                            } else {
                                if best_len >= 8
                                    && pos + best_len < block_end
                                    && buf[cand + best_len] != buf[pos + best_len]
                                {
                                    continue;
                                }
                                if pos + 16 <= block_end {
                                    let d2 = read_le64(buf, cand + 8) ^ read_le64(buf, pos + 8);
                                    if d2 != 0 {
                                        8 + (d2.trailing_zeros() >> 3) as usize
                                    } else {
                                        16 + match_len_inline_after8(
                                            buf,
                                            cand + 16,
                                            pos + 16,
                                            block_end,
                                        )
                                    }
                                } else {
                                    8 + match_len_inline_after8(buf, cand + 8, pos + 8, block_end)
                                }
                            }
                        } else if can8 {
                            let diff = read_le64(buf, cand) ^ cur64;
                            if (diff as u32) != 0 {
                                continue;
                            }
                            if diff != 0 {
                                let hit_len = (diff.trailing_zeros() >> 3) as usize;
                                if hit_len < best_len {
                                    continue;
                                }
                                hit_len
                            } else {
                                if best_len >= 8
                                    && pos + best_len < block_end
                                    && buf[cand + best_len] != buf[pos + best_len]
                                {
                                    continue;
                                }
                                if pos + 16 <= block_end {
                                    let d2 = read_le64(buf, cand + 8) ^ read_le64(buf, pos + 8);
                                    if d2 != 0 {
                                        8 + (d2.trailing_zeros() >> 3) as usize
                                    } else {
                                        16 + match_len_inline_after8(
                                            buf,
                                            cand + 16,
                                            pos + 16,
                                            block_end,
                                        )
                                    }
                                } else {
                                    8 + match_len_inline_after8(buf, cand + 8, pos + 8, block_end)
                                }
                            }
                        } else {
                            if read_le32(buf, cand) != cur4 {
                                continue;
                            }
                            if best_len >= 4
                                && (pos + best_len >= block_end
                                    || buf[cand + best_len] != buf[pos + best_len])
                            {
                                continue;
                            }
                            4 + match_len_inline_after8(buf, cand + 4, pos + 4, block_end)
                        };
                        if ml == 4 && off > 65536 {
                            continue;
                        }
                        let sc = score_match(ml, off, rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                break;
                            }
                        }
                    }
                }
            }
        } else {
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
                        let ml = if need8 {
                            let diff = read_le64(buf, cand) ^ cur64;
                            if (diff & 0x00FF_FFFF_FFFF) != 0 {
                                continue;
                            }
                            if diff != 0 {
                                let hit_len = (diff.trailing_zeros() >> 3) as usize;
                                if hit_len < best_len {
                                    continue;
                                }
                                hit_len
                            } else {
                                if best_len >= 8
                                    && pos + best_len < block_end
                                    && buf[cand + best_len] != buf[pos + best_len]
                                {
                                    continue;
                                }
                                8 + match_len_from(buf, cand + 8, pos + 8, block_end)
                            }
                        } else if read_le32(buf, cand) == cur4 {
                            if best_len >= 4
                                && (pos + best_len >= block_end
                                    || buf[cand + best_len] != buf[pos + best_len])
                            {
                                continue;
                            }
                            match_len4(buf, cand, pos, block_end)
                        } else {
                            continue;
                        };
                        if ml == 4 && off > 65536 {
                            continue;
                        }
                        let sc = score_match(ml, off, rep, ll_zero);
                        if sc > best_score {
                            best_score = sc;
                            best_len = ml;
                            best_off = off;
                            if best_len >= sufficient_len {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }

        if do_insert {
            let mask = (slots - 1) as u8;
            let slot_w = usize::from(self.row_heads[row_idx].wrapping_sub(1) & mask);
            self.row_heads[row_idx] = slot_w as u8;
            self.row_tags[base + slot_w] = tag;
            self.row_vals[base + slot_w] = (pos + 1) as u32;
        }

        if best_len >= 4 {
            Some((best_off, best_len))
        } else {
            None
        }
    }

    fn bt_insert_and_find(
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

        // 3-byte quick match check for short offsets <= 64K.
        let h3 = hash3(buf, pos, 15);
        let c3 = self.head3[h3];
        self.head3[h3] = (pos + 1) as u32;
        let mut best_len = 0usize;
        let mut c3_fallback: Option<(u32, u32)> = None;
        if c3 != 0 {
            let cand = (c3 - 1) as usize;
            if cand >= min_allowed
                && cand < pos
                && pos - cand <= 65536
                && buf[cand..cand + 3] == buf[pos..pos + 3]
            {
                let ml = 3 + match_len_from(buf, cand + 3, pos + 3, block_end);
                let off = (pos - cand) as u32;
                if ml == 3 {
                    best_len = 3;
                    out_matches.push((3, off));
                } else {
                    c3_fallback = Some((ml as u32, off));
                }
            }
        }

        if pos + 4 > block_end {
            return;
        }
        let h4 = hash4(buf, pos, self.hash_log);
        let mut cur = self.head[h4];
        self.head[h4] = (pos + 1) as u32;

        let mut left_slot = (pos & self.bt_mask) * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let match_cap = block_end - pos;
        let max_cmp = (buf.len() - pos).min(512);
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
            if len < max_cmp && buf[cand + len] == buf[pos + len] {
                len += 1 + match_len_from(buf, cand + len + 1, pos + len + 1, pos + max_cmp);
            }
            let emit_len = len.min(match_cap);
            if emit_len >= 4 && emit_len > best_len {
                debug_assert_eq!(
                    &buf[cand..cand + emit_len],
                    &buf[pos..pos + emit_len],
                    "bt match mismatch at pos={pos} cand={cand} len={emit_len} len_left={len_left} len_right={len_right}"
                );
                best_len = emit_len;
                out_matches.push((emit_len as u32, (pos - cand) as u32));
                if emit_len >= sufficient_len {
                    if len < max_cmp && buf[cand + len] < buf[pos + len] {
                        let c_left = self.bt[(cand & self.bt_mask) * 2];
                        self.bt[left_slot] = c_left;
                        self.bt[right_slot] = 0;
                    } else if len < max_cmp {
                        let c_right = self.bt[(cand & self.bt_mask) * 2 + 1];
                        self.bt[left_slot] = 0;
                        self.bt[right_slot] = c_right;
                    } else {
                        self.bt[left_slot] = 0;
                        self.bt[right_slot] = 0;
                    }
                    return;
                }
            }
            let cand_base = (cand & self.bt_mask) * 2;
            if len >= max_cmp {
                self.bt[left_slot] = 0;
                self.bt[right_slot] = 0;
                return;
            } else if buf[cand + len] < buf[pos + len] {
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
        if let Some((ml3, off3)) = c3_fallback
            && (ml3 as usize) > best_len
        {
            out_matches.push((ml3, off3));
        }
    }

    #[inline]
    fn bt_insert_only(&mut self, buf: &[u8], pos: usize, max_depth: usize) {
        if pos + 4 > buf.len() {
            return;
        }
        let h3 = hash3(buf, pos, 15);
        self.head3[h3] = (pos + 1) as u32;
        let min_allowed = pos - self.max_dist(pos);
        let h4 = hash4(buf, pos, self.hash_log);
        let mut cur = self.head[h4];
        self.head[h4] = (pos + 1) as u32;

        let mut left_slot = (pos & self.bt_mask) * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let max_cmp = (buf.len() - pos).min(64);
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
            if len < max_cmp && buf[cand + len] == buf[pos + len] {
                len += 1 + match_len_from(buf, cand + len + 1, pos + len + 1, pos + max_cmp);
            }
            let cand_base = (cand & self.bt_mask) * 2;
            if len >= max_cmp {
                self.bt[left_slot] = 0;
                self.bt[right_slot] = 0;
                return;
            } else if buf[cand + len] < buf[pos + len] {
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
            Strategy::RowLazy { min_match, .. } => {
                while p + 4 <= limit {
                    self.row_insert(buf, p, min_match);
                    p += 1;
                }
            }
            Strategy::BtOpt { max_depth, .. } => {
                let mut dummy = Vec::new();
                while p + 4 <= limit {
                    self.bt_insert_and_find(buf, p, limit, max_depth.min(4), 128, &mut dummy);
                    p += 1;
                }
            }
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
    }

    fn init_from_block(block: &[u8]) -> Self {
        let mut counts = [0u32; 256];
        for &b in block {
            counts[usize::from(b)] += 1;
        }
        let total_log = log2_q8(block.len().max(1) as u32);
        let mut lits = [8 * 256u32; 256];
        for (i, &c) in counts.iter().enumerate() {
            let p = total_log.saturating_sub(log2_q8(c.max(1)));
            lits[i] = p.clamp(9 * 128, 12 * 256);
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
        };
        m.build_luts();
        m
    }

    fn refine_from_seqs(&mut self, seqs: &[Sequence], literals: &[u8], initial_rep: [u32; 3]) {
        if !literals.is_empty() {
            let mut lcounts = [0u32; 256];
            for &b in literals {
                lcounts[usize::from(b)] += 1;
            }
            let total_log = log2_q8(literals.len().max(1) as u32);
            for (i, &c) in lcounts.iter().enumerate() {
                let p = total_log.saturating_sub(log2_q8(c.max(1)));
                self.lits[i] = p.clamp(256, 12 * 256);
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
            self.ll[i] = ll_tot.saturating_sub(log2_q8(c)).min(12 << 8);
        }
        for (i, &c) in of_c.iter().enumerate() {
            self.of[i] = of_tot.saturating_sub(log2_q8(c)).min(12 << 8);
        }
        for (i, &c) in ml_c.iter().enumerate() {
            self.ml[i] = ml_tot.saturating_sub(log2_q8(c)).min(12 << 8);
        }
        self.build_luts();
    }

    #[inline(always)]
    fn ll_cost(&self, ll: u32) -> u32 {
        if ll < 64 {
            return self.ll_lut[ll as usize];
        }
        let (code, _, extra_bits) = encode_ll(ll);
        self.ll[usize::from(code)] + (u32::from(extra_bits) << 8)
    }

    #[inline(always)]
    fn ml_cost(&self, ml: u32) -> u32 {
        if ml < 131 {
            return self.ml_lut[ml as usize];
        }
        let (code, _, extra_bits) = encode_ml(ml);
        self.ml[usize::from(code)] + (u32::from(extra_bits) << 8)
    }

    #[inline(always)]
    fn off_val_cost(&self, off_val: u32) -> u32 {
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

#[allow(clippy::inline_always)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_match_to_slices(
    buf: &[u8],
    anchor: usize,
    mstart: usize,
    ml: usize,
    off: usize,
    r0: &mut u32,
    r1: &mut u32,
    r2: &mut u32,
    lit_dst: &mut [u8],
    lit_wp: &mut usize,
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
    seq_wp: &mut usize,
) {
    let ll = mstart - anchor;
    if ll > 0 {
        let wp = *lit_wp;
        let end16 = buf.len().saturating_sub(16);
        let end32 = buf.len().saturating_sub(32);
        if ll <= 16 && anchor <= end16 && wp + 16 <= lit_dst.len() {
            let src16: [u8; 16] = buf[anchor..anchor + 16].try_into().unwrap();
            lit_dst[wp..wp + 16].copy_from_slice(&src16);
        } else if ll <= 32 && anchor <= end32 && wp + 32 <= lit_dst.len() {
            let src32: [u8; 32] = buf[anchor..anchor + 32].try_into().unwrap();
            lit_dst[wp..wp + 32].copy_from_slice(&src32);
        } else {
            let src = &buf[anchor..mstart];
            let dst = &mut lit_dst[wp..wp + ll];
            let mut k = 0usize;
            while k + 32 <= ll {
                let c: [u8; 32] = src[k..k + 32].try_into().unwrap();
                dst[k..k + 32].copy_from_slice(&c);
                k += 32;
            }
            if k + 16 <= ll {
                let c: [u8; 16] = src[k..k + 16].try_into().unwrap();
                dst[k..k + 16].copy_from_slice(&c);
                k += 16;
            }
            while k < ll {
                dst[k] = src[k];
                k += 1;
            }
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
            if off32 == *r0 {
                1
            } else if off32 == *r1 {
                *r1 = *r0;
                *r0 = off32;
                2
            } else if off32 == *r2 {
                *r2 = *r1;
                *r1 = *r0;
                *r0 = off32;
                3
            } else {
                *r2 = *r1;
                *r1 = *r0;
                *r0 = off32;
                off32.saturating_add(3)
            }
        } else if off32 == *r1 {
            *r1 = *r0;
            *r0 = off32;
            1
        } else if off32 == *r2 {
            *r2 = *r1;
            *r1 = *r0;
            *r0 = off32;
            2
        } else if off32 == r0.saturating_sub(1) {
            *r2 = *r1;
            *r1 = *r0;
            *r0 = off32;
            3
        } else {
            *r2 = *r1;
            *r1 = *r0;
            *r0 = off32;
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

#[inline]
fn pick_hash_log(compile_log: u8, rt_log: u8) -> u8 {
    if compile_log > 0 { compile_log } else { rt_log }
}

#[inline]
fn pick_step_shift(compile_shift: u32, rt_shift: u32) -> u32 {
    if compile_shift > 0 {
        compile_shift
    } else {
        rt_shift
    }
}

#[inline]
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

#[inline]
fn fast_search_step(step_shift: u32, dist: usize) -> usize {
    1 + (dist >> step_shift)
}

#[inline]
fn fast_do_post_match(_min_match: usize, step_shift_c: u32) -> bool {
    step_shift_c < 6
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
    r0: &mut u32,
    r1: &mut u32,
    r2: &mut u32,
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
                        r0,
                        r1,
                        r2,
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

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_fast_loop<
    const MIN_MATCH: usize,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const WIN_LOG_C: u8,
    const NO_DICT: bool,
    const USE_TAG: bool,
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
    let seq_dst = &mut seq_dst[..seq_cap];
    let off_dst = &mut off_dst[..seq_cap];
    let [mut r0, mut r1, mut r2] = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let hash_log = pick_hash_log(HASH_LOG_C, mf.hash_log);
    let step_shift = pick_step_shift(STEP_SHIFT_C, step_shift_rt);
    let dict_len = mf.dict_len;
    let win_sz = if WIN_LOG_C > 0 {
        1usize << WIN_LOG_C
    } else {
        mf.window_size
    };
    let head = &mut mf.head[..1usize << hash_log];
    let hmask = head.len() - 1;
    let mut lit_wp = 0usize;
    let mut seq_wp = 0usize;

    if block_end >= 16 {
        let limit16 = block_end - 16;
        let limit8 = block_end - 8;
        while let Some(tail) = buf.get(pos..) {
            if tail.len() < 16 {
                break;
            }
            let cur64 = u64::from_le_bytes(tail[..8].try_into().unwrap());
            let hv = hash_n_full(MIN_MATCH, cur64);
            let h = apply_hash_mask((hv >> (64 - u32::from(hash_log))) as usize, hmask, HASH_LOG_C);
            let tag = (((hv >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
            let cur = head[h];
            head[h] = if USE_TAG {
                tag | (pos as u32)
            } else {
                (pos + 1) as u32
            };

            let cand_opt = if USE_TAG {
                let x = (cur ^ tag) as usize;
                (pos.wrapping_sub(x).wrapping_sub(1) < win_sz && x < limit8).then_some(x)
            } else if cur != 0 {
                let c = (cur - 1) as usize;
                let in_w = if NO_DICT {
                    c < pos && pos - c <= win_sz
                } else {
                    c < pos && c >= calc_min_allowed(false, pos, dict_len, win_sz)
                };
                in_w.then_some(c)
            } else {
                None
            };

            if let Some(mut cand) = cand_opt {
                let cand_c = if NO_DICT { cand } else { cand.min(limit16) };
                let cand64 = u64::from_le_bytes(buf[cand_c..cand_c + 8].try_into().unwrap());
                let diff = cand64 ^ cur64;
                let hit = match MIN_MATCH {
                    4 => (diff as u32) == 0,
                    5 => (diff & 0x00FF_FFFF_FFFF) == 0,
                    6 => (diff & 0xFFFF_FFFF_FFFF) == 0,
                    _ => (diff << 8) == 0,
                };
                if hit {
                    let mut ml = if diff != 0 {
                        (diff.trailing_zeros() >> 3) as usize
                    } else if NO_DICT {
                        let cur_hi = u64::from_le_bytes(tail[8..16].try_into().unwrap());
                        let cand_hi = u64::from_le_bytes(
                            buf[cand_c + 8..cand_c + 16].try_into().unwrap(),
                        );
                        let d2 = cand_hi ^ cur_hi;
                        if d2 != 0 {
                            8 + (d2.trailing_zeros() >> 3) as usize
                        } else {
                            16 + match_len_inline_after8(buf, cand + 16, pos + 16, block_end)
                        }
                    } else {
                        8 + match_len_inline_after8(buf, cand + 8, pos + 8, block_end)
                    };
                    let mut mstart = pos;
                    if mstart > anchor && cand > 0 {
                        let min_c = if NO_DICT {
                            0
                        } else {
                            calc_min_allowed(false, mstart, dict_len, win_sz)
                        };
                        extend_back_fast(buf, anchor, min_c, &mut mstart, &mut cand, &mut ml);
                    }

                    emit_match_to_slices(
                        buf,
                        anchor,
                        mstart,
                        ml,
                        mstart - cand,
                        &mut r0,
                        &mut r1,
                        &mut r2,
                        lit_dst,
                        &mut lit_wp,
                        seq_dst,
                        off_dst,
                        &mut seq_wp,
                    );
                    pos = mstart + ml;
                    anchor = pos;
                    if fast_do_post_match(MIN_MATCH, STEP_SHIFT_C) {
                        if pos <= limit8 && mstart + 1 < pos && pos >= 2 {
                            let pt = pos - 2;
                            let hv_pt = hash_n_full(MIN_MATCH, read_le64(buf, pt));
                            let ht = apply_hash_mask(
                                (hv_pt >> (64 - u32::from(hash_log))) as usize,
                                hmask,
                                HASH_LOG_C,
                            );
                            head[ht] = if USE_TAG {
                                let tag_pt = (((hv_pt >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                                tag_pt | (pt as u32)
                            } else {
                                (pos - 1) as u32
                            };
                        }

                        let r0_adv = if MIN_MATCH >= 7 { 1 } else { 2 };
                        while pos <= limit8 {
                            let off1 = r1 as usize;
                            let max_d0 = if NO_DICT {
                                pos.min(win_sz)
                            } else {
                                pos - calc_min_allowed(false, pos, dict_len, win_sz)
                            };
                            if off1 > 0 && off1 <= 65536 && off1 <= max_d0 {
                                let cand1 = pos - off1;
                                let diff1 = read_le64(buf, cand1) ^ read_le64(buf, pos);
                                if (diff1 as u32) == 0 {
                                    let rml = if diff1 != 0 {
                                        (diff1.trailing_zeros() >> 3) as usize
                                    } else {
                                        8 + match_len_inline_after8(
                                            buf,
                                            cand1 + 8,
                                            pos + 8,
                                            block_end,
                                        )
                                    };
                                    if seq_wp < seq_dst.len() {
                                        seq_dst[seq_wp] = Sequence {
                                            lit_length: 0,
                                            match_length: rml as u32,
                                            offset: r1,
                                        };
                                        off_dst[seq_wp] = 1;
                                        seq_wp += 1;
                                    }
                                    core::mem::swap(&mut r0, &mut r1);
                                    pos += rml;
                                    anchor = pos;
                                    continue;
                                }
                            }
                            if STEP_SHIFT_C >= 5 {
                                break;
                            }
                            let off0 = r0 as usize;
                            let r0_pos = pos + r0_adv;
                            let max_d = if NO_DICT {
                                r0_pos.min(win_sz)
                            } else {
                                r0_pos - calc_min_allowed(false, r0_pos, dict_len, win_sz)
                            };
                            if off0 > 0
                                && off0 <= 65536
                                && off0 <= max_d
                                && r0_pos <= limit8
                                && read_le32(buf, r0_pos - off0) == read_le32(buf, r0_pos)
                            {
                                let rml = 4
                                    + match_len_inline_after8(
                                        buf,
                                        r0_pos - off0 + 4,
                                        r0_pos + 4,
                                        block_end,
                                    );
                                if lit_wp + r0_adv <= lit_dst.len() {
                                    if r0_adv == 1 {
                                        lit_dst[lit_wp] = buf[pos];
                                    } else {
                                        lit_dst[lit_wp..lit_wp + r0_adv]
                                            .copy_from_slice(&buf[pos..pos + r0_adv]);
                                    }
                                    lit_wp += r0_adv;
                                }
                                if seq_wp < seq_dst.len() {
                                    seq_dst[seq_wp] = Sequence {
                                        lit_length: r0_adv as u32,
                                        match_length: rml as u32,
                                        offset: r0,
                                    };
                                    off_dst[seq_wp] = 1;
                                    seq_wp += 1;
                                }
                                pos = r0_pos + rml;
                                anchor = pos;
                                continue;
                            }
                            break;
                        }
                    }
                    continue;
                }
            }

            let step = fast_search_step(step_shift, pos - anchor);
            pos += step;
        }
    }
    if pos + 8 <= block_end {
        find_sequences_fast_tail(
            buf,
            MIN_MATCH,
            hash_log,
            step_shift,
            NO_DICT,
            dict_len,
            win_sz,
            head,
            &mut pos,
            &mut anchor,
            &mut r0,
            &mut r1,
            &mut r2,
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
    (lit_wp, seq_wp, [r0, r1, r2])
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_fast_core<
    const MIN_MATCH: usize,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const WIN_LOG_C: u8,
    const NO_DICT: bool,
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
    dispatch_fast_core_at::<MIN_MATCH, HASH_LOG_C, STEP_SHIFT_C, WIN_LOG_C, NO_DICT>(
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
    const MIN_MATCH: usize,
    const HASH_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const WIN_LOG_C: u8,
    const NO_DICT: bool,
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
    if NO_DICT && span.end < (1 << 24) && hash_log <= 18 {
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
                find_sequences_fast_loop::<
                    MIN_MATCH,
                    HASH_LOG_C,
                    STEP_SHIFT_C,
                    WIN_LOG_C,
                    NO_DICT,
                    true,
                >(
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
                find_sequences_fast_loop::<
                    MIN_MATCH,
                    HASH_LOG_C,
                    STEP_SHIFT_C,
                    WIN_LOG_C,
                    NO_DICT,
                    false,
                >(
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

#[allow(clippy::too_many_arguments)]
fn find_sequences_fast(
    buf: &[u8],
    span: BlockSpan,
    step_shift: u32,
    min_match: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    match (min_match, mf.hash_log, step_shift, mf.dict_len == 0) {
        (7, 14, 6, true) => dispatch_fast_core::<7, 14, 6, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (7, 13, 5, true) if mf.window_size == (1 << 19) => dispatch_fast_core::<7, 13, 5, 19, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (7, 14, 5, true) if mf.window_size == (1 << 19) => dispatch_fast_core::<7, 14, 5, 19, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (7, 14, 5, true) => dispatch_fast_core::<7, 14, 5, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (6, 17, 4, true) => dispatch_fast_core::<6, 17, 4, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (4, _, _, true) => dispatch_fast_core::<4, 0, 0, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (5, _, _, true) => dispatch_fast_core::<5, 0, 0, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (6, _, _, true) => dispatch_fast_core::<6, 0, 0, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, true) => dispatch_fast_core::<7, 0, 0, 0, true>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (4, _, _, false) => dispatch_fast_core::<4, 0, 0, 0, false>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (5, _, _, false) => dispatch_fast_core::<5, 0, 0, 0, false>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (6, _, _, false) => dispatch_fast_core::<6, 0, 0, 0, false>(
            buf,
            span,
            step_shift,
            mf,
            initial_rep,
            lit_dst,
            seq_dst,
            off_vals_dst,
        ),
        (_, _, _, false) => dispatch_fast_core::<7, 0, 0, 0, false>(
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
    r0: &mut u32,
    r1: &mut u32,
    r2: &mut u32,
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
                    r0,
                    r1,
                    r2,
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

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_double_fast_loop<
    const MIN_MATCH: usize,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const NO_DICT: bool,
    const USE_TAG: bool,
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
    let [mut r0, mut r1, mut r2] = initial_rep;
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
        let hv_s = hash_n_full(if MIN_MATCH >= 5 { 5 } else { 4 }, cur64);
        let hv_l = cur64.wrapping_mul(0xCF1B_BCDC_BB7A_5629);
        let hs = apply_hash_mask((hv_s >> (64 - u32::from(short_log))) as usize, smask, SHORT_LOG_C);
        let hl = apply_hash_mask((hv_l >> (64 - u32::from(long_log))) as usize, lmask, LONG_LOG_C);
        let tag_s = (((hv_s >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
        let tag_l = (((hv_l >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
        let cur_s = head[hs];
        let cur_l = head8[hl];
        head[hs] = if USE_TAG { tag_s | (pos as u32) } else { (pos + 1) as u32 };
        head8[hl] = if USE_TAG { tag_l | (pos as u32) } else { (pos + 1) as u32 };

        // 1. Check long (8-byte hash) match first.
        let mut match_cand = None;
        let mut match_fwd_ml = 0usize;
        let cand_l_opt = if USE_TAG {
            let x = (cur_l ^ tag_l) as usize;
            (x < pos && pos - x <= win_sz).then_some(x)
        } else if cur_l != 0 {
            let c = (cur_l - 1) as usize;
            let ok = if NO_DICT {
                c < pos && pos - c <= win_sz
            } else {
                c < pos && c >= calc_min_allowed(false, pos, dict_len, win_sz)
            };
            ok.then_some(c)
        } else {
            None
        };
        if let Some(cand_l) = cand_l_opt {
            let cand_c = if NO_DICT { cand_l } else { cand_l.min(end16) };
            let diff = u64::from_le_bytes(buf[cand_c..cand_c + 8].try_into().unwrap()) ^ cur64;
            if (diff as u32) == 0 {
                match_fwd_ml = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else if NO_DICT {
                    let d2 = u64::from_le_bytes(buf[cand_c + 8..cand_c + 16].try_into().unwrap())
                        ^ u64::from_le_bytes(tail[8..16].try_into().unwrap());
                    if d2 != 0 {
                        8 + (d2.trailing_zeros() >> 3) as usize
                    } else {
                        16 + match_len_inline_after8(buf, cand_l + 16, pos + 16, block_end)
                    }
                } else {
                    8 + match_len_inline_after8(buf, cand_l + 8, pos + 8, block_end)
                };
                match_cand = Some((pos, cand_l));
            }
        }
        // 2. Otherwise check short hash match, with 1-step long-hash lookahead at pos + 1.
        if match_cand.is_none() {
            let cand_s_opt = if USE_TAG {
                let x = (cur_s ^ tag_s) as usize;
                (x < pos && pos - x <= win_sz).then_some(x)
            } else if cur_s != 0 {
                let c = (cur_s - 1) as usize;
                let ok = if NO_DICT {
                    c < pos && pos - c <= win_sz
                } else {
                    c < pos && c >= calc_min_allowed(false, pos, dict_len, win_sz)
                };
                ok.then_some(c)
            } else {
                None
            };
            if let Some(cand_s) = cand_s_opt {
                let cand_sc = if NO_DICT { cand_s } else { cand_s.min(end16) };
                let diff_s = u64::from_le_bytes(buf[cand_sc..cand_sc + 8].try_into().unwrap()) ^ cur64;
                let short_ok = if MIN_MATCH >= 5 {
                    (diff_s & 0x00FF_FFFF_FFFF) == 0
                } else {
                    (diff_s as u32) == 0 && (pos - cand_s <= 65536 || (diff_s & 0x00FF_FFFF_FFFF) == 0)
                };
                if short_ok {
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
                        head8[hl1] = if USE_TAG {
                            tag_l1 | ((pos + 1) as u32)
                        } else {
                            (pos + 2) as u32
                        };
                        let cand_l1_opt = if USE_TAG {
                            let x = (cur_l1 ^ tag_l1) as usize;
                            (x <= pos && (pos + 1) - x <= win_sz).then_some(x)
                        } else if cur_l1 != 0 {
                            let c = (cur_l1 - 1) as usize;
                            let ok = if NO_DICT {
                                c <= pos && (pos + 1) - c <= win_sz
                            } else {
                                c <= pos && c >= calc_min_allowed(false, pos + 1, dict_len, win_sz)
                            };
                            ok.then_some(c)
                        } else {
                            None
                        };
                        if let Some(cand_l1) = cand_l1_opt {
                            let cand_l1c = if NO_DICT { cand_l1 } else { cand_l1.min(end16) };
                            let diff1 =
                                u64::from_le_bytes(buf[cand_l1c..cand_l1c + 8].try_into().unwrap())
                                    ^ cur1_64;
                            if (diff1 as u32) == 0 {
                                match_fwd_ml = if diff1 != 0 {
                                    (diff1.trailing_zeros() >> 3) as usize
                                } else {
                                    8 + match_len_inline_after8(buf, cand_l1 + 8, pos + 9, block_end)
                                };
                                match_cand = Some((pos + 1, cand_l1));
                            }
                        }
                    }
                    if match_cand.is_none() {
                        match_fwd_ml = if diff_s != 0 {
                            (diff_s.trailing_zeros() >> 3) as usize
                        } else if NO_DICT {
                            let d2 = u64::from_le_bytes(buf[cand_sc + 8..cand_sc + 16].try_into().unwrap())
                                ^ u64::from_le_bytes(tail[8..16].try_into().unwrap());
                            if d2 != 0 {
                                8 + (d2.trailing_zeros() >> 3) as usize
                            } else {
                                16 + match_len_inline_after8(buf, cand_s + 16, pos + 16, block_end)
                            }
                        } else {
                            8 + match_len_inline_after8(buf, cand_s + 8, pos + 8, block_end)
                        };
                        match_cand = Some((pos, cand_s));
                    }
                }
            }
        }

        if let Some((mut mstart, mut cand)) = match_cand {
            let mut ml = match_fwd_ml;
            if mstart > anchor && cand > 0 {
                let min_a = if NO_DICT {
                    mstart.saturating_sub(win_sz)
                } else {
                    calc_min_allowed(false, mstart, dict_len, win_sz)
                };
                extend_back_fast(buf, anchor, min_a, &mut mstart, &mut cand, &mut ml);
            }
            emit_match_to_slices(
                buf,
                anchor,
                mstart,
                ml,
                mstart - cand,
                &mut r0,
                &mut r1,
                &mut r2,
                lit_dst,
                &mut lit_wp,
                seq_dst,
                off_dst,
                &mut seq_wp,
            );
            pos = mstart + ml;
            anchor = pos;
            if pos <= end8 && mstart + 1 < pos && pos >= 2 {
                let pt = pos - 2;
                let vb = read_le64(buf, pt);
                let hv_sb = hash_n_full(if MIN_MATCH >= 5 { 5 } else { 4 }, vb);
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
                head[hs_b] = if USE_TAG {
                    let tag_sb = (((hv_sb >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                    tag_sb | (pt as u32)
                } else {
                    (pt + 1) as u32
                };
                head8[hl_b] = if USE_TAG {
                    let tag_lb = (((hv_lb >> 14) as u32) & 0xFE00_0000) | 0x0100_0000;
                    tag_lb | (pt as u32)
                } else {
                    (pt + 1) as u32
                };
            }
            while pos <= end8 {
                let off1 = r1 as usize;
                let max_d0 = if NO_DICT {
                    pos.min(win_sz)
                } else {
                    pos - calc_min_allowed(false, pos, dict_len, win_sz)
                };
                if off1 > 0 && off1 <= 65536 && off1 <= max_d0 {
                    let cand1 = pos - off1;
                    let diff1 = read_le64(buf, cand1) ^ read_le64(buf, pos);
                    if (diff1 as u32) == 0 {
                        let rml = if diff1 != 0 {
                            (diff1.trailing_zeros() >> 3) as usize
                        } else {
                            8 + match_len_inline_after8(buf, cand1 + 8, pos + 8, block_end)
                        };
                        if seq_wp < seq_dst.len() && seq_wp < off_dst.len() {
                            seq_dst[seq_wp] = Sequence {
                                lit_length: 0,
                                match_length: rml as u32,
                                offset: r1,
                            };
                            off_dst[seq_wp] = 1;
                            seq_wp += 1;
                        }
                        core::mem::swap(&mut r0, &mut r1);
                        pos += rml;
                        anchor = pos;
                        continue;
                    }
                }
                if STEP_SHIFT_C >= 5 {
                    break;
                }
                let off0 = r0 as usize;
                let max_d = if NO_DICT {
                    (pos + 1).min(win_sz)
                } else {
                    (pos + 1) - calc_min_allowed(false, pos + 1, dict_len, win_sz)
                };
                if off0 > 0
                    && off0 <= 65536
                    && off0 <= max_d
                    && pos < end8
                    && read_le32(buf, pos + 1 - off0) == read_le32(buf, pos + 1)
                {
                    let rml = 4 + match_len_inline_after8(buf, pos + 5 - off0, pos + 5, block_end);
                    if lit_wp < lit_dst.len() {
                        lit_dst[lit_wp] = buf[anchor];
                        lit_wp += 1;
                    }
                    if seq_wp < seq_dst.len() && seq_wp < off_dst.len() {
                        seq_dst[seq_wp] = Sequence {
                            lit_length: 1,
                            match_length: rml as u32,
                            offset: r0,
                        };
                        off_dst[seq_wp] = 1;
                        seq_wp += 1;
                    }
                    pos = pos + 1 + rml;
                    anchor = pos;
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
            NO_DICT,
            dict_len,
            win_sz,
            head,
            &mut pos,
            &mut anchor,
            &mut r0,
            &mut r1,
            &mut r2,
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
    (lit_wp, seq_wp, [r0, r1, r2])
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_double_fast_core<
    const MIN_MATCH: usize,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const NO_DICT: bool,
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
    dispatch_double_fast_core_at::<MIN_MATCH, SHORT_LOG_C, LONG_LOG_C, STEP_SHIFT_C, NO_DICT>(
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
    const MIN_MATCH: usize,
    const SHORT_LOG_C: u8,
    const LONG_LOG_C: u8,
    const STEP_SHIFT_C: u32,
    const NO_DICT: bool,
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
    if NO_DICT && span.end < (1 << 24) && short_log <= 18 && long_log <= 18 {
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
            |(buf, span, short_log_rt, step_shift_rt, mf, initial_rep, lit_dst, seq_dst, off_dst)| {
                find_sequences_double_fast_loop::<
                    MIN_MATCH,
                    SHORT_LOG_C,
                    LONG_LOG_C,
                    STEP_SHIFT_C,
                    NO_DICT,
                    true,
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
            |(buf, span, short_log_rt, step_shift_rt, mf, initial_rep, lit_dst, seq_dst, off_dst)| {
                find_sequences_double_fast_loop::<
                    MIN_MATCH,
                    SHORT_LOG_C,
                    LONG_LOG_C,
                    STEP_SHIFT_C,
                    NO_DICT,
                    false,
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

#[allow(clippy::too_many_arguments)]
fn find_sequences_double_fast(
    buf: &[u8],
    span: BlockSpan,
    short_log: u8,
    step_shift: u32,
    min_match: usize,
    mf: &mut MatchTables,
    initial_rep: [u32; 3],
    lit_dst: &mut [u8],
    seq_dst: &mut [Sequence],
    off_vals_dst: &mut [u32],
) -> (usize, usize, [u32; 3]) {
    match (min_match >= 5, short_log, mf.hash_log, step_shift, mf.dict_len == 0) {
        (true, 15, 16, 5, true) => dispatch_double_fast_core::<5, 15, 16, 5, true>(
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
        (true, 15, 16, 6, true) => dispatch_double_fast_core::<5, 15, 16, 6, true>(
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
        (true, 16, 17, 6, true) => dispatch_double_fast_core::<5, 16, 17, 6, true>(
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
        (true, _, _, _, true) => dispatch_double_fast_core::<5, 0, 0, 0, true>(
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
        (false, _, _, _, true) => dispatch_double_fast_core::<4, 0, 0, 0, true>(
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
        (true, _, _, _, false) => dispatch_double_fast_core::<5, 0, 0, 0, false>(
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
        (false, _, _, _, false) => dispatch_double_fast_core::<4, 0, 0, 0, false>(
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_row_lazy_core_at<const DEPTH2: bool, const SLOTS16: bool, const MIN5: bool>(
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
    crate::dispatch_v3!(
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
        |(buf, span, min_match, sufficient_len, mf, initial_rep, lit_dst, seq_dst, off_vals_dst)| {
            find_sequences_row_lazy_core::<DEPTH2, SLOTS16, MIN5>(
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
    )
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
        (false, true, true) => dispatch_row_lazy_core_at::<false, true, true>(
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
        (false, true, false) => dispatch_row_lazy_core_at::<false, true, false>(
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
        (true, true, true) => dispatch_row_lazy_core_at::<true, true, true>(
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
        (true, true, false) => dispatch_row_lazy_core_at::<true, true, false>(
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
        (false, false, true) => dispatch_row_lazy_core_at::<false, false, true>(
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
        (false, false, false) => dispatch_row_lazy_core_at::<false, false, false>(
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
        (true, false, true) => dispatch_row_lazy_core_at::<true, false, true>(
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
        (true, false, false) => dispatch_row_lazy_core_at::<true, false, false>(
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

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn find_sequences_row_lazy_core<const DEPTH2: bool, const SLOTS16: bool, const MIN5: bool>(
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
    let buf = &buf[..span.end];
    let block_start = span.start;
    let block_end = buf.len();
    let mut rep = initial_rep;
    let mut pos = block_start;
    let mut anchor = block_start;
    let mut lit_wp = 0usize;
    let mut seq_wp = 0usize;

    while pos + min_match <= block_end {
        let ll_zero = pos == anchor;
        if let Some((mut best_off, mut best_len)) = mf.row_best_match_core::<SLOTS16, MIN5>(
            buf,
            pos,
            sufficient_len,
            min_match,
            &rep,
            ll_zero,
            true,
            true,
        ) {
            let mut cur_score = score_match(best_len, best_off, &rep, ll_zero);
            let mut checked_p1 = false;

            let p1_limit = if DEPTH2 {
                sufficient_len
            } else if best_off > 4096 && best_len < 12 {
                12
            } else {
                8
            };
            if best_len < p1_limit
                && pos + min_match < block_end
                && let Some((o1, l1)) = mf.row_best_match_core::<SLOTS16, MIN5>(
                    buf,
                    pos + 1,
                    sufficient_len,
                    min_match,
                    &rep,
                    false,
                    true,
                    true,
                )
            {
                checked_p1 = true;
                if score_match(l1, o1, &rep, false) > cur_score + 2 {
                    pos += 1;
                    best_off = o1;
                    best_len = l1;
                    cur_score = score_match(l1, o1, &rep, false);
                    checked_p1 = false;
                }
            }

            if DEPTH2 && best_len < sufficient_len {
                let p2 = pos + 1 + usize::from(checked_p1);
                if p2 + min_match <= block_end
                    && let Some((o2, l2)) = mf.row_best_match_core::<SLOTS16, MIN5>(
                        buf,
                        p2,
                        sufficient_len,
                        min_match,
                        &rep,
                        false,
                        true,
                        true,
                    )
                    && score_match(l2, o2, &rep, false) > cur_score + 2
                {
                    pos = p2;
                    best_off = o2;
                    best_len = l2;
                }
            }

            let mut cand = pos - best_off;
            let min_a = pos - mf.max_dist(pos);
            let min_pos = if best_off == rep[0] as usize && pos > anchor {
                anchor + 1
            } else {
                anchor
            };
            extend_back_fast(buf, min_pos, min_a, &mut pos, &mut cand, &mut best_len);

            let [mut r0, mut r1, mut r2] = rep;
            emit_match_to_slices(
                buf,
                anchor,
                pos,
                best_len,
                best_off,
                &mut r0,
                &mut r1,
                &mut r2,
                lit_dst,
                &mut lit_wp,
                seq_dst,
                off_vals_dst,
                &mut seq_wp,
            );
            rep = [r0, r1, r2];

            let ins_step = if (!DEPTH2 && best_len > 6) || best_len > 16 {
                2
            } else {
                1
            };
            let mut idx_i = if checked_p1 { 2 } else { 1 };
            while idx_i < best_len {
                mf.row_insert(buf, pos + idx_i, min_match);
                idx_i += ins_step;
            }
            pos += best_len;
            anchor = pos;
        } else {
            let miss_shift = if DEPTH2 { 7 } else { 5 };
            let step = 1 + ((pos - anchor) >> miss_shift);
            pos += step.min(block_end - pos);
        }
    }
    if seq_wp == 0 {
        return (block_end - block_start, 0, initial_rep);
    }
    let rem = block_end - anchor;
    if rem > 0 {
        lit_dst[lit_wp..lit_wp + rem].copy_from_slice(&buf[anchor..block_end]);
        lit_wp += rem;
    }
    (lit_wp, seq_wp, rep)
}

#[allow(clippy::too_many_arguments)]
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
            rep: initial_rep,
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
        let cur4 = if p + 4 <= block_end { read_le32(buf, p) } else { 0 };
        for &r in &rep_cands {
            let off = r as usize;
            if off > 0 && off <= max_dist {
                let hit = if p + 4 <= block_end {
                    ((read_le32(buf, p - off) ^ cur4) & 0x00FF_FFFF) == 0
                } else {
                    buf[p - off] == buf[p]
                        && buf[p - off + 1] == buf[p + 1]
                        && buf[p - off + 2] == buf[p + 2]
                };
                if hit {
                    let max_ml = 3 + match_len_from(buf, p - off + 3, p + 3, block_end);
                    let (ov, nr) = eval_rep_offset(r, node.litlen, &node.rep);
                    let ov_cost = cost_model.off_val_cost(ov) + base_ll_cost;
                    let step_max = max_ml.min(6);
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
                        for ml in [max_ml - 1, max_ml] {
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
            let ov_cost = cost_model.off_val_cost(ov) + base_ll_cost;
            let start_ml = (prev_max + 1).max(3);
            let mid_end = max_ml.min(start_ml + 3);
            for ml in start_ml..=mid_end {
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
            if max_ml > mid_end {
                for ml in [max_ml - 1, max_ml] {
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
    let block_start = span.start;
    let block_end = span.end;
    let n = block_end - block_start;

    if n >= 4096 && is_incompressible_sample(&buf[block_start..block_end]) {
        let probe_step = (n >> 11).max(16);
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

    let mut i = 0usize;
    while i < n {
        let p = block_start + i;
        mf.bt_insert_and_find(
            buf,
            p,
            block_end,
            max_depth,
            sufficient_len,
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
            && (ml as usize) >= sufficient_len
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
                if k <= 3 || k + 1 >= skip || k == next_ins {
                    mf.bt_insert_only(buf, p + k, max_depth.min(12));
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

    let mut cost_model = CostModel::init_from_block(&buf[block_start..block_end]);
    run_dp_pass(buf, span, mf, initial_rep, &cost_model, opt, literals, seqs);
    if two_pass && seqs.len() >= 1024 && seqs.len() <= 8_500 {
        cost_model.refine_from_seqs(seqs, literals, initial_rep);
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
fn is_incompressible_sample(data: &[u8]) -> bool {
    let n = data.len();
    if n < 4096 {
        return false;
    }
    let mut counts = [0u32; 256];
    let step = (n >> 10).max(1);
    let mut i = 0usize;
    let mut samples = 0usize;
    while i < n && samples < 1024 {
        counts[usize::from(data[i])] += 1;
        i += step;
        samples += 1;
    }
    let mut sum_sq = 0u64;
    for &c in &counts {
        sum_sq += u64::from(c) * u64::from(c);
    }
    sum_sq < 5600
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
    fn write_block_header_raw(&mut self, last_block: bool, btype: BlockType, size: usize) -> Result<(), Error> {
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

    if allow_huffman && literals.len() >= 48 {
        if huf_local.len() < 2056 {
            huf_local.resize(2056, 0);
        }
        let mut counts = [0u32; 256];
        if literals.len() >= 8192 {
            let mut counts1 = [0u32; 256];
            let mut counts2 = [0u32; 256];
            let mut counts3 = [0u32; 256];
            let mut counts4 = [0u32; 256];
            let mut counts5 = [0u32; 256];
            let mut counts6 = [0u32; 256];
            let mut counts7 = [0u32; 256];
            let mut chunks = literals.chunks_exact(8);
            for q in &mut chunks {
                let w0 = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
                let w1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                counts[(w0 & 0xFF) as usize] += 1;
                counts1[((w0 >> 8) & 0xFF) as usize] += 1;
                counts2[((w0 >> 16) & 0xFF) as usize] += 1;
                counts3[(w0 >> 24) as usize] += 1;
                counts4[(w1 & 0xFF) as usize] += 1;
                counts5[((w1 >> 8) & 0xFF) as usize] += 1;
                counts6[((w1 >> 16) & 0xFF) as usize] += 1;
                counts7[(w1 >> 24) as usize] += 1;
            }
            for &b in chunks.remainder() {
                counts[usize::from(b)] += 1;
            }
            for i in 0..256 {
                counts[i] += counts1[i]
                    + counts2[i]
                    + counts3[i]
                    + counts4[i]
                    + counts5[i]
                    + counts6[i]
                    + counts7[i];
            }
        } else if literals.len() >= 1024 {
            let mut counts1 = [0u32; 256];
            let mut counts2 = [0u32; 256];
            let mut counts3 = [0u32; 256];
            let mut chunks = literals.chunks_exact(4);
            for q in &mut chunks {
                let w = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
                counts[(w & 0xFF) as usize] += 1;
                counts1[((w >> 8) & 0xFF) as usize] += 1;
                counts2[((w >> 16) & 0xFF) as usize] += 1;
                counts3[(w >> 24) as usize] += 1;
            }
            for &b in chunks.remainder() {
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
            let treeless_beats_all = matches!(
                (treeless_est, stream_only_est),
                (Some(te), Some(se)) if te + stream_overhead + 3 < literals.len() && te <= se + 2
            );
            let raw_beats_new = treeless_est.is_none_or(|te| te + stream_overhead + 5 >= literals.len())
                && stream_only_est.is_none_or(|se| se + stream_overhead + 8 >= literals.len());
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
                if !choose_treeless && desc_ok && new_est.is_some_and(|ne| ne < literals.len() + 4) {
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
            if treeless_beats_all
                || treeless_est.is_some_and(|te| te + stream_overhead + 5 < literals.len())
            {
                if let Some(ph) = prev_huf {
                    huf_payload.clear();
                    let ok = if use_four {
                        ph.compress_4_stream_parallel(literals, huf_payload, huf_local)
                            .is_ok()
                    } else {
                        let local_buf: &mut [u8; 2056] =
                            (&mut huf_local[..2056]).try_into().unwrap();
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
    }

    write_raw_or_rle_literals_header(out, false, literals.len());
    out.extend_from_slice(literals);
    None
}

/// Reusable Zstandard compression context (`ZstdCCtx`) eliminating per-call and per-block
/// heap allocations across repeated compression calls and multi-block frames.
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
                let chunk_len = (src.len() - pos).min(block_limit);
                let last_block = pos + chunk_len == src.len();
                let block_slice = &src[pos..pos + chunk_len];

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
                self.compress_block_into(buf, span, params, &mut rep, last_block, out)?;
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
        let chunk_len = span.end - span.start;
        let mut block_rep = *rep;
        let (lit_len, seq_len, pre_rep) = find_sequences_block_slices(
            buf,
            span,
            params,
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
                || (lits.len() >= 4096 && is_incompressible_sample(lits)))
        {
            out.write_block_header_raw(last_block, BlockType::Raw, chunk_len)?;
            out.extend_from_slice(lits)?;
            return Ok(());
        }

        self.block_payload.clear();
        let pending_huf = encode_literals_section_with_scratch(
            lits,
            params.allow_huffman,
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
            out.write_block_header_raw(last_block, BlockType::Compressed, self.block_payload.len())?;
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
