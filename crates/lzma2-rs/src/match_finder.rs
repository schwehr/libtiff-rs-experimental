// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Hash-Chain (`HC3`, `HC4`) and Binary-Tree (`BT4`) LZMA match finders.

/// Match finder algorithm selection matching `liblzma` (`LZMA_MF_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchFinderKind {
    /// Hash Chain with 2- and 3-byte hashing (`LZMA_MF_HC3`).
    Hc3,
    /// Hash Chain with 2-, 3-, and 4-byte hashing (`LZMA_MF_HC4`).
    Hc4,
    /// Binary Tree with 2-, 3-, and 4-byte hashing (`LZMA_MF_BT4`).
    Bt4,
}

/// A candidate LZ77 match returned by [`MatchFinder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    /// Matched byte length (`2..=273`).
    pub len: u32,
    /// Zero-based backward distance (`0` = 1 byte back).
    pub dist: u32,
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut r = i as u32;
        let mut j = 0;
        while j < 8 {
            if (r & 1) != 0 {
                r = (r >> 1) ^ 0xEDB8_8320;
            } else {
                r >>= 1;
            }
            j += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
};

const HASH2_SIZE: usize = 1 << 10;
const HASH3_SIZE: usize = 1 << 16;
const HASH2_MASK: u32 = (HASH2_SIZE - 1) as u32;
const HASH3_MASK: u32 = (HASH3_SIZE - 1) as u32;
const MAX_MATCH_LEN: usize = 273;
pub(crate) const MATCH_SCRATCH_CAP: usize = 280;
pub(crate) const ZERO_MATCH: Match = Match { len: 0, dist: 0 };
const KEEP_SIZE_AFTER: usize = 8192;
const OPTS_HISTORY_MARGIN: usize = 4352;

#[inline(always)]
#[allow(clippy::inline_always)]
fn push_match(out: &mut [Match; MATCH_SCRATCH_CAP], count: &mut usize, m: Match) {
    let idx = (*count).min(MATCH_SCRATCH_CAP - 1);
    out[idx] = m;
    *count = idx + 1;
}

/// Compute length of common prefix between equal-length slices starting from `len`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn common_prefix_from(a: &[u8], b: &[u8], mut len: usize) -> usize {
    let limit = a.len().min(b.len());
    let a_lim = &a[..limit];
    let b_lim = &b[..limit];
    while len + 8 <= limit {
        let aw = <[u8; 8]>::try_from(&a_lim[len..len + 8]).expect("len + 8 <= limit");
        let bw = <[u8; 8]>::try_from(&b_lim[len..len + 8]).expect("len + 8 <= limit");
        let diff = u64::from_le_bytes(aw) ^ u64::from_le_bytes(bw);
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < limit && a_lim[len] == b_lim[len] {
        len += 1;
    }
    len
}

/// Sliding-window match finder supporting `HC3`, `HC4`, and `BT4`.
#[derive(Debug, Clone)]
pub struct MatchFinder {
    kind: MatchFinderKind,
    dict_size: usize,
    keep_before: usize,
    buf: Vec<u8>,
    buf_limit: usize,
    stream_pos: usize,
    write_pos: usize,
    pos: u32,
    cyclic_pos: usize,
    cyclic_size: usize,
    nice_len: usize,
    depth: u32,
    hash4_mask: u32,
    hash2: Vec<u32>,
    hash3: Vec<u32>,
    hash4: Vec<u32>,
    son: Vec<u32>,
}

impl MatchFinder {
    /// Allocate a new [`MatchFinder`] for the given dictionary size and search parameters.
    #[must_use]
    pub fn new(kind: MatchFinderKind, dict_size: u32, nice_len: u32, depth: u32) -> Self {
        let dict = (dict_size as usize).max(4096);
        let keep_before = dict.max(65536) + OPTS_HISTORY_MARGIN;
        let reserve = (dict / 2).clamp(65536, 4 * 1024 * 1024);
        let buf_cap = keep_before + KEEP_SIZE_AFTER + reserve;

        let cyclic_size = dict + 1;
        let nice = (nice_len as usize).clamp(
            if kind == MatchFinderKind::Hc3 { 3 } else { 4 },
            MAX_MATCH_LEN,
        );
        let effective_depth = if depth == 0 {
            16 + (nice as u32) / 2
        } else {
            depth
        };

        let hash4_len = if kind == MatchFinderKind::Hc3 {
            0
        } else {
            (dict / 2).next_power_of_two().clamp(1 << 12, 1 << 22)
        };
        let hash4_mask = if hash4_len == 0 {
            0
        } else {
            (hash4_len - 1) as u32
        };

        let son_len = match kind {
            MatchFinderKind::Hc3 | MatchFinderKind::Hc4 => cyclic_size,
            MatchFinderKind::Bt4 => cyclic_size * 2,
        };

        Self {
            kind,
            dict_size: dict,
            keep_before,
            buf: vec![0u8; buf_cap],
            buf_limit: keep_before + reserve,
            stream_pos: 0,
            write_pos: 0,
            pos: cyclic_size as u32,
            cyclic_pos: 0,
            cyclic_size,
            nice_len: nice,
            depth: effective_depth,
            hash4_mask,
            hash2: vec![0u32; HASH2_SIZE],
            hash3: vec![0u32; HASH3_SIZE],
            hash4: vec![0u32; hash4_len],
            son: vec![0u32; son_len],
        }
    }

    /// Reset all hash/tree tables and window state while retaining allocated buffers.
    pub fn reset(&mut self) {
        self.stream_pos = 0;
        self.write_pos = 0;
        self.pos = self.cyclic_size as u32;
        self.cyclic_pos = 0;
        self.hash2.fill(0);
        self.hash3.fill(0);
        self.hash4.fill(0);
        self.son.fill(0);
    }

    /// Number of lookahead bytes currently buffered at the cursor.
    #[must_use]
    #[inline]
    pub const fn available(&self) -> usize {
        self.write_pos.saturating_sub(self.stream_pos)
    }

    /// Free space remaining at the tail of the input buffer.
    #[must_use]
    #[inline]
    pub(crate) const fn free_space(&self) -> usize {
        self.buf.len().saturating_sub(self.write_pos)
    }

    /// Return the byte at signed offset `rel` relative to the current cursor (`rel < 0` is history).
    #[must_use]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn byte_at_rel(&self, rel: isize) -> u8 {
        let idx = (self.stream_pos as isize + rel) as usize;
        self.buf.get(idx).copied().unwrap_or(0)
    }

    /// Return a slice of `len` history bytes ending immediately before the current cursor.
    #[must_use]
    pub fn history_tail(&self, len: usize) -> &[u8] {
        let end = self.stream_pos.min(self.buf.len());
        let take = len.min(end);
        &self.buf[end - take..end]
    }

    #[must_use]
    pub(crate) fn history_tail_opt(&self, len: usize) -> Option<&[u8]> {
        let end = self.stream_pos.min(self.buf.len());
        (len <= end).then(|| &self.buf[end - len..end])
    }

    /// Append uncompressed bytes into the sliding window; returns how many bytes were accepted.
    pub fn feed(&mut self, data: &[u8]) -> usize {
        let free = self.buf.len() - self.write_pos;
        let take = free.min(data.len());
        if take > 0 {
            self.buf[self.write_pos..self.write_pos + take].copy_from_slice(&data[..take]);
            self.write_pos += take;
        }
        take
    }

    #[cold]
    #[inline(never)]
    fn shift_buffer(&mut self) {
        let keep_start = self.stream_pos - self.keep_before;
        let valid = self.write_pos - keep_start;
        self.buf.copy_within(keep_start..self.write_pos, 0);
        self.stream_pos -= keep_start;
        self.write_pos = valid;
    }

    #[cold]
    #[inline(never)]
    fn normalize_positions(&mut self) {
        let sub = self.pos - (self.cyclic_size as u32);
        for v in &mut self.hash2 {
            *v = v.saturating_sub(sub);
        }
        for v in &mut self.hash3 {
            *v = v.saturating_sub(sub);
        }
        for v in &mut self.hash4 {
            *v = v.saturating_sub(sub);
        }
        for v in &mut self.son {
            *v = v.saturating_sub(sub);
        }
        self.pos -= sub;
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn cyclic_index(&self, delta: u32) -> usize {
        if delta <= self.cyclic_pos as u32 {
            self.cyclic_pos - (delta as usize)
        } else {
            self.cyclic_pos + self.cyclic_size - (delta as usize)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn move_pos(&mut self) {
        self.cyclic_pos += 1;
        if self.cyclic_pos >= self.cyclic_size {
            self.cyclic_pos = 0;
        }
        self.stream_pos += 1;
        self.pos += 1;
        if self.pos >= 0x7FFF_0000 {
            self.normalize_positions();
        }
        if self.stream_pos >= self.buf_limit {
            self.shift_buffer();
        }
    }

    #[inline]
    fn hashes3(&self, cur: usize) -> (usize, usize) {
        let temp = CRC_TABLE[usize::from(self.buf[cur])] ^ u32::from(self.buf[cur + 1]);
        let h2 = (temp & HASH2_MASK) as usize;
        let h3 = ((temp ^ (u32::from(self.buf[cur + 2]) << 8)) & HASH3_MASK) as usize;
        (h2, h3)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn hashes4(&self, cur: usize) -> (usize, usize, usize) {
        let b = self
            .buf
            .get(cur..)
            .and_then(|s| s.first_chunk::<4>())
            .map_or(0, |&w| u32::from_le_bytes(w));
        let b0 = (b & 0xFF) as usize;
        let b1 = (b >> 8) & 0xFF;
        let b2 = (b >> 16) & 0xFF;
        let b3 = (b >> 24) as usize;
        let temp = CRC_TABLE[b0] ^ b1;
        let h2 = (temp & HASH2_MASK) as usize;
        let temp3 = temp ^ (b2 << 8);
        let h3 = (temp3 & HASH3_MASK) as usize;
        let h4 = ((temp3 ^ (CRC_TABLE[b3] << 5)) & self.hash4_mask) as usize;
        (h2, h3, h4)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn check_short_matches(
        &self,
        match2: u32,
        match3: u32,
        cur: usize,
        len_limit: usize,
        out: &mut [Match; MATCH_SCRATCH_CAP],
        count: &mut usize,
    ) -> usize {
        if len_limit < 3 || cur + len_limit > self.buf.len() {
            return 1;
        }
        let pos = self.pos;
        let dict_limit = pos.saturating_sub(self.dict_size as u32);
        let buf = &self.buf[..cur + len_limit];
        let cur_slice = &buf[cur..];
        let c0 = cur_slice[0];
        let c1 = cur_slice[1];
        let c2 = cur_slice[2];
        let mut max_len = 1usize;
        let mut delta2_used = u32::MAX;
        if match2 > dict_limit {
            let delta2 = pos - match2;
            if delta2 > 0
                && (delta2 as usize) <= cur
                && let Some(&[m2_0, m2_1]) = buf
                    .get(cur - (delta2 as usize)..)
                    .and_then(|s| s.first_chunk::<2>())
                && m2_0 == c0
                && m2_1 == c1
            {
                max_len = 2;
                delta2_used = delta2 - 1;
                push_match(
                    out,
                    count,
                    Match {
                        len: 2,
                        dist: delta2_used,
                    },
                );
            }
        }
        if match3 > dict_limit {
            let delta3 = pos - match3;
            if delta3 > 0 && (delta3 as usize) <= cur {
                let m3_idx = cur - (delta3 as usize);
                let m3_rem = &buf[m3_idx..];
                if let Some(&[m3_0, m3_1, m3_2]) = m3_rem.first_chunk::<3>()
                    && m3_0 == c0
                    && m3_1 == c1
                    && m3_2 == c2
                {
                    let len = common_prefix_from(&m3_rem[..len_limit], cur_slice, 3);
                    if delta3 - 1 == delta2_used
                        && let Some(prev) = out[..(*count).min(MATCH_SCRATCH_CAP)].last_mut()
                    {
                        prev.len = len as u32;
                    } else {
                        push_match(
                            out,
                            count,
                            Match {
                                len: len as u32,
                                dist: delta3 - 1,
                            },
                        );
                    }
                    max_len = len;
                }
            }
        }
        max_len
    }

    /// Compute repeat-distance match lengths at `stream_pos` for all 4 `reps`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn match_lens_rep4_at_dist(
        &self,
        reps: &[u32; 4],
        total_pos: u64,
        limit: usize,
    ) -> ([usize; 4], usize) {
        let cur = self.stream_pos;
        let max_cmp = limit.min(self.write_pos.saturating_sub(cur));
        let mut lens = [0usize; 4];
        let mut max_idx = 0usize;
        if max_cmp == 0 {
            return (lens, 0);
        }
        let Some(cur_slice) = self.buf.get(cur..cur + max_cmp) else {
            return (lens, 0);
        };
        let c0 = cur_slice[0];
        for i in 0..4 {
            let d = reps[i];
            if total_pos > u64::from(d) {
                let back = (d as usize) + 1;
                if let Some(prev_idx) = cur.checked_sub(back)
                    && let Some(prev_slice) = self.buf.get(prev_idx..prev_idx + max_cmp)
                    && prev_slice[0] == c0
                {
                    let len = if max_cmp == 1 || prev_slice[1] != cur_slice[1] {
                        1
                    } else {
                        common_prefix_from(prev_slice, cur_slice, 2)
                    };
                    lens[i] = len;
                    if len > lens[max_idx] {
                        max_idx = i;
                    }
                }
            }
        }
        (lens, max_idx)
    }

    /// Compute repeat-distance match lengths at `stream_pos + rel_cur` for all 4 `reps`.
    #[inline]
    pub(crate) fn match_lens_rep4_at_rel(
        &self,
        reps: &[u32; 4],
        rel_cur: isize,
        limit: usize,
    ) -> [usize; 4] {
        let mut lens = [0usize; 4];
        if limit == 0 {
            return lens;
        }
        let cur = (self.stream_pos as isize + rel_cur) as usize;
        let Some(buf_win) = self.buf.get(..cur + limit) else {
            return lens;
        };
        let cur_slice = &buf_win[cur..cur + limit];
        let c0 = cur_slice[0];
        for i in 0..4 {
            let back = (reps[i] as usize) + 1;
            if let Some(prev) = cur.checked_sub(back) {
                let prev_slice = &buf_win[prev..prev + limit];
                if prev_slice[0] == c0 {
                    if limit == 1 || prev_slice[1] != cur_slice[1] {
                        lens[i] = 1;
                    } else {
                        lens[i] = common_prefix_from(prev_slice, cur_slice, 2);
                    }
                }
            }
        }
        lens
    }

    /// Compute length of match between `stream_pos + offset - (dist + 1)` and `stream_pos + offset`.
    #[must_use]
    #[inline]
    pub fn match_len_at_dist(&self, dist: u32, offset: usize, limit: usize) -> usize {
        let Some(cur) = self.stream_pos.checked_add(offset) else {
            return 0;
        };
        let buf_end = self.write_pos.min(self.buf.len());
        let max_cmp = limit.min(buf_end.saturating_sub(cur));
        if max_cmp == 0 {
            return 0;
        }
        let Some(back) = (dist as usize).checked_add(1) else {
            return 0;
        };
        let Some(prev) = cur.checked_sub(back) else {
            return 0;
        };
        let Some(prev_slice) = self.buf.get(prev..prev + max_cmp) else {
            return 0;
        };
        let Some(cur_slice) = self.buf.get(cur..cur + max_cmp) else {
            return 0;
        };
        if prev_slice[0] != cur_slice[0] {
            return 0;
        }
        common_prefix_from(prev_slice, cur_slice, 1)
    }

    /// Compute length of match at `stream_pos + rel_cur` against `dist` bytes back, up to `limit`.
    #[must_use]
    #[inline]
    pub(crate) fn match_len_at_rel(&self, dist: u32, rel_cur: isize, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }
        let cur = (self.stream_pos as isize + rel_cur) as usize;
        let prev = cur - ((dist as usize) + 1);
        let Some(&pb) = self.buf.get(prev) else {
            return 0;
        };
        let Some(&cb) = self.buf.get(cur) else {
            return 0;
        };
        if pb != cb {
            return 0;
        }
        if limit == 1 {
            return 1;
        }
        let Some(prev_slice) = self.buf.get(prev..prev + limit) else {
            return 1;
        };
        let Some(cur_slice) = self.buf.get(cur..cur + limit) else {
            return 1;
        };
        if prev_slice.get(1) != cur_slice.get(1) {
            return 1;
        }
        common_prefix_from(prev_slice, cur_slice, 2)
    }

    /// Find strictly increasing-length matches at the current cursor and advance by 1 byte.
    pub fn find_matches(&mut self, out: &mut Vec<Match>) {
        out.clear();
        let mut scratch = [ZERO_MATCH; MATCH_SCRATCH_CAP];
        let n = self.find_matches_into(&mut scratch);
        out.extend_from_slice(&scratch[..n]);
    }

    #[inline]
    pub(crate) fn find_matches_into(&mut self, out: &mut [Match; MATCH_SCRATCH_CAP]) -> usize {
        if self.available() == 0 {
            return 0;
        }
        match self.kind {
            MatchFinderKind::Hc3 => self.hc3_step(Some(out)),
            MatchFinderKind::Hc4 => self.hc4_step(Some(out)),
            MatchFinderKind::Bt4 => self.bt4_find(out),
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn find_matches_bt4(&mut self, out: &mut [Match; MATCH_SCRATCH_CAP]) -> usize {
        if self.available() == 0 {
            return 0;
        }
        self.bt4_find(out)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn find_matches_non_bt4(&mut self, out: &mut [Match; MATCH_SCRATCH_CAP]) -> usize {
        self.find_matches_into(out)
    }

    /// Advance the match finder by `count` bytes, updating hash/tree structures without emitting matches.
    pub fn skip(&mut self, count: usize) {
        let count = count.min(self.available());
        if count == 0 {
            return;
        }
        match self.kind {
            MatchFinderKind::Hc3 => {
                for _ in 0..count {
                    self.hc3_step(None);
                }
            }
            MatchFinderKind::Hc4 => {
                let mut rem = count;
                while rem > 0 {
                    let avail = self.write_pos.saturating_sub(self.stream_pos);
                    if avail < 4 + rem {
                        for _ in 0..rem {
                            self.hc4_step(None);
                        }
                        break;
                    }
                    let safe_shift = self.buf_limit.saturating_sub(self.stream_pos);
                    let safe_pos = (0x7FFF_0000u32.saturating_sub(self.pos)) as usize;
                    let batch = rem.min(safe_shift).min(safe_pos);
                    if batch >= 4 && self.stream_pos + batch + 4 <= self.buf.len() {
                        let win = &self.buf[self.stream_pos..self.stream_pos + batch + 4];
                        let mut pos = self.pos;
                        let mut cyc = self.cyclic_pos;
                        let cyc_size = self.cyclic_size;
                        let h4_mask = self.hash4_mask;
                        for w in win.windows(4).take(batch) {
                            let temp = CRC_TABLE[usize::from(w[0])] ^ u32::from(w[1]);
                            let h2 = (temp & HASH2_MASK) as usize;
                            let temp3 = temp ^ (u32::from(w[2]) << 8);
                            let h3 = (temp3 & HASH3_MASK) as usize;
                            let h4 =
                                ((temp3 ^ (CRC_TABLE[usize::from(w[3])] << 5)) & h4_mask) as usize;
                            let cur_match = self.hash4[h4];
                            self.hash2[h2] = pos;
                            self.hash3[h3] = pos;
                            self.hash4[h4] = pos;
                            self.son[cyc] = cur_match;
                            pos += 1;
                            cyc += 1;
                            if cyc >= cyc_size {
                                cyc = 0;
                            }
                        }
                        self.pos = pos;
                        self.cyclic_pos = cyc;
                        self.stream_pos += batch;
                        rem -= batch;
                        if self.pos >= 0x7FFF_0000 {
                            self.normalize_positions();
                        }
                        if self.stream_pos >= self.buf_limit {
                            self.shift_buffer();
                        }
                        continue;
                    }
                    let cur = self.stream_pos;
                    let pos = self.pos;
                    let (h2, h3, h4) = self.hashes4(cur);
                    let cur_match = self.hash4[h4];
                    self.hash2[h2] = pos;
                    self.hash3[h3] = pos;
                    self.hash4[h4] = pos;
                    self.son[self.cyclic_pos] = cur_match;
                    self.move_pos();
                    rem -= 1;
                }
            }
            MatchFinderKind::Bt4 => {
                self.bt4_skip(count);
            }
        }
    }

    #[inline(never)]
    fn hc3_step(&mut self, mut out: Option<&mut [Match; MATCH_SCRATCH_CAP]>) -> usize {
        let len_limit = (self.write_pos - self.stream_pos).min(MAX_MATCH_LEN);
        if len_limit < 3 {
            self.move_pos();
            return 0;
        }
        let cur = self.stream_pos;
        let pos = self.pos;
        let (h2, h3) = self.hashes3(cur);
        let match2 = self.hash2[h2];
        let mut cur_match = self.hash3[h3];
        self.hash2[h2] = pos;
        self.hash3[h3] = pos;
        self.son[self.cyclic_pos] = cur_match;

        let mut count = 0usize;
        if let Some(ref mut matches) = out {
            let nice = self.nice_len.min(len_limit);
            let dict_limit = pos.saturating_sub(self.dict_size as u32);
            let cur_slice = &self.buf[cur..cur + len_limit];
            let mut max_len = 1usize;
            if match2 > dict_limit {
                let delta2 = pos - match2;
                let m2_idx = cur - (delta2 as usize);
                if self.buf[m2_idx] == cur_slice[0] && self.buf[m2_idx + 1] == cur_slice[1] {
                    max_len = 2;
                    push_match(
                        matches,
                        &mut count,
                        Match {
                            len: 2,
                            dist: delta2 - 1,
                        },
                    );
                }
            }
            let mut remaining = self.depth;
            while cur_match > dict_limit && remaining > 0 {
                remaining -= 1;
                let delta = pos - cur_match;
                let next_match = self.son[self.cyclic_index(delta)];
                let m_idx = cur - (delta as usize);
                let m_slice = &self.buf[m_idx..m_idx + len_limit];
                if m_slice[max_len] == cur_slice[max_len]
                    && m_slice[0] == cur_slice[0]
                    && m_slice[1] == cur_slice[1]
                    && m_slice[2] == cur_slice[2]
                {
                    let len = common_prefix_from(m_slice, cur_slice, 3);
                    if len > max_len {
                        if max_len == 2 && count > 0 && delta - 1 == matches[0].dist {
                            matches[0].len = len as u32;
                        } else {
                            push_match(
                                matches,
                                &mut count,
                                Match {
                                    len: len as u32,
                                    dist: delta - 1,
                                },
                            );
                        }
                        max_len = len;
                        if len >= nice {
                            break;
                        }
                    }
                }
                cur_match = next_match;
            }
        }
        self.move_pos();
        count
    }

    fn hc4_step(&mut self, mut out: Option<&mut [Match; MATCH_SCRATCH_CAP]>) -> usize {
        assert!(
            self.hash2.len() >= HASH2_SIZE
                && self.hash3.len() >= HASH3_SIZE
                && self.hash4.len() >= (self.hash4_mask as usize + 1)
        );
        let len_limit = (self.write_pos - self.stream_pos).min(MAX_MATCH_LEN);
        if len_limit < 4 {
            self.move_pos();
            return 0;
        }
        let cur = self.stream_pos;
        let pos = self.pos;
        let (h2, h3, h4) = self.hashes4(cur);
        let match2 = self.hash2[h2];
        let match3 = self.hash3[h3];
        let mut cur_match = self.hash4[h4];
        self.hash2[h2] = pos;
        self.hash3[h3] = pos;
        self.hash4[h4] = pos;
        self.son[self.cyclic_pos] = cur_match;

        let mut count = 0usize;
        if let Some(ref mut matches) = out {
            let nice = self.nice_len.min(len_limit);
            let dict_limit = pos.saturating_sub(self.dict_size as u32);
            let mut max_len =
                self.check_short_matches(match2, match3, cur, len_limit, matches, &mut count);
            if max_len >= nice {
                self.move_pos();
                return count;
            }
            let cur_slice = &self.buf[cur..cur + len_limit];
            let cur4 = u32::from_le_bytes([cur_slice[0], cur_slice[1], cur_slice[2], cur_slice[3]]);
            let mut remaining = self.depth;
            while cur_match > dict_limit && remaining > 0 {
                remaining -= 1;
                let delta = pos - cur_match;
                let next_match = self.son[self.cyclic_index(delta)];
                let m_idx = cur - (delta as usize);
                let m_slice = &self.buf[m_idx..m_idx + len_limit];
                if m_slice[max_len] == cur_slice[max_len]
                    && u32::from_le_bytes([m_slice[0], m_slice[1], m_slice[2], m_slice[3]]) == cur4
                {
                    let len = common_prefix_from(m_slice, cur_slice, 4);
                    if len > max_len {
                        max_len = len;
                        push_match(
                            matches,
                            &mut count,
                            Match {
                                len: len as u32,
                                dist: delta - 1,
                            },
                        );
                        if len >= nice {
                            break;
                        }
                    }
                }
                cur_match = next_match;
            }
        }
        self.move_pos();
        count
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn bt4_lookup_readonly(
        &self,
        mut cur_match: u32,
        cur: usize,
        len_limit: usize,
        mut max_len: usize,
        out: &mut [Match; MATCH_SCRATCH_CAP],
        count: &mut usize,
    ) {
        let pos = self.pos;
        let dict_limit = pos.saturating_sub(self.dict_size as u32);
        let cur_slice = &self.buf[cur..cur + len_limit];
        let mut len0 = 0usize;
        let mut len1 = 0usize;
        let mut rem = self.depth;
        while cur_match > dict_limit && rem > 0 {
            rem -= 1;
            let delta = pos - cur_match;
            let pair = self.cyclic_index(delta) * 2;
            let m_idx = cur - (delta as usize);
            let m_slice = &self.buf[m_idx..m_idx + len_limit];
            let mut len = len0.min(len1).min(len_limit);
            if len < len_limit && m_slice[len] == cur_slice[len] {
                len = common_prefix_from(m_slice, cur_slice, len + 1);
                if len > max_len {
                    max_len = len;
                    push_match(
                        out,
                        count,
                        Match {
                            len: len as u32,
                            dist: delta - 1,
                        },
                    );
                }
                if len >= len_limit {
                    break;
                }
            }
            if len < len_limit && m_slice[len] < cur_slice[len] {
                cur_match = self.son[pair + 1];
                len1 = len;
            } else {
                cur_match = self.son[pair];
                len0 = len;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bt4_step<const FIND: bool>(
        &mut self,
        mut cur_match: u32,
        cur: usize,
        len_limit: usize,
        dict_limit: u32,
        mut max_len: usize,
        mut out: Option<&mut [Match; MATCH_SCRATCH_CAP]>,
        mut count: usize,
    ) -> usize {
        let pos = self.pos;
        let nice = self.nice_len.min(len_limit);
        let cyclic_pos = self.cyclic_pos;
        let cyclic_size = self.cyclic_size;
        if cyclic_pos >= cyclic_size
            || cur + len_limit > self.buf.len()
            || self.son.len() < cyclic_size * 2
        {
            return count;
        }
        let mut ptr0 = cyclic_pos * 2 + 1;
        let mut ptr1 = cyclic_pos * 2;
        let mut len0 = 0usize;
        let mut len1 = 0usize;
        let mut rem = self.depth;
        let buf = &self.buf[..cur + len_limit];
        let cur_slice = &buf[cur..cur + len_limit];
        let son = &mut self.son[..cyclic_size * 2];

        loop {
            let delta = pos.wrapping_sub(cur_match);
            if cur_match <= dict_limit
                || rem == 0
                || delta == 0
                || (delta as usize) > cur
                || (delta as usize) >= cyclic_size
            {
                son[ptr0] = 0;
                son[ptr1] = 0;
                break;
            }
            rem -= 1;
            let cyc = if (delta as usize) <= cyclic_pos {
                cyclic_pos - (delta as usize)
            } else {
                cyclic_pos + cyclic_size - (delta as usize)
            };
            let pair = cyc * 2;
            let m_idx = cur - (delta as usize);
            let m_slice = &buf[m_idx..m_idx + len_limit];
            let mut len = len0.min(len1);
            if len >= len_limit {
                break;
            }
            let mb = m_slice[len];
            let cb = cur_slice[len];
            match mb.cmp(&cb) {
                core::cmp::Ordering::Equal => {
                    len = common_prefix_from(m_slice, cur_slice, len + 1);
                    if FIND
                        && len > max_len
                        && let Some(ref mut matches) = out
                    {
                        max_len = len;
                        push_match(
                            matches,
                            &mut count,
                            Match {
                                len: len as u32,
                                dist: delta - 1,
                            },
                        );
                    }
                    if len >= nice {
                        son[ptr1] = son[pair];
                        son[ptr0] = son[pair + 1];
                        break;
                    }
                    if m_slice[len] < cur_slice[len] {
                        son[ptr1] = cur_match;
                        ptr1 = pair + 1;
                        cur_match = son[pair + 1];
                        len1 = len;
                    } else {
                        son[ptr0] = cur_match;
                        ptr0 = pair;
                        cur_match = son[pair];
                        len0 = len;
                    }
                }
                core::cmp::Ordering::Less => {
                    son[ptr1] = cur_match;
                    ptr1 = pair + 1;
                    cur_match = son[pair + 1];
                    len1 = len;
                }
                core::cmp::Ordering::Greater => {
                    son[ptr0] = cur_match;
                    ptr0 = pair;
                    cur_match = son[pair];
                    len0 = len;
                }
            }
        }
        count
    }

    #[inline(never)]
    fn bt4_rebalance(&mut self, cur_match: u32, cur: usize, len_limit: usize, dict_limit: u32) {
        let _ = self.bt4_step::<false>(cur_match, cur, len_limit, dict_limit, 0, None, 0);
    }

    #[cold]
    #[inline(never)]
    fn bt4_find_tail(
        &mut self,
        match2: u32,
        match3: u32,
        cur_match: u32,
        cur: usize,
        len_limit: usize,
        out: &mut [Match; MATCH_SCRATCH_CAP],
    ) -> usize {
        // When fewer than `nice_len` bytes remain (SyncFlush / Finish tail), do not insert into or
        // rebalance the binary tree because incomplete prefix comparisons at `len_limit` would
        // break BST ordering once more bytes arrive after a SyncFlush.
        let mut count = 0usize;
        let max_len = self.check_short_matches(match2, match3, cur, len_limit, out, &mut count);
        if max_len < len_limit {
            self.bt4_lookup_readonly(cur_match, cur, len_limit, max_len, out, &mut count);
        }
        self.move_pos();
        count
    }

    fn bt4_skip(&mut self, count: usize) {
        for _ in 0..count {
            let len_limit = (self.write_pos - self.stream_pos).min(MAX_MATCH_LEN);
            if len_limit < self.nice_len {
                if len_limit >= 4 {
                    let cur = self.stream_pos;
                    let pos = self.pos;
                    let (h2, h3, _) = self.hashes4(cur);
                    self.hash2[h2] = pos;
                    self.hash3[h3] = pos;
                }
                self.move_pos();
                continue;
            }
            let cur = self.stream_pos;
            let pos = self.pos;
            let dict_limit = pos.saturating_sub(self.dict_size as u32);
            let (h2, h3, h4) = self.hashes4(cur);
            let cur_match = self.hash4[h4];
            self.hash2[h2] = pos;
            self.hash3[h3] = pos;
            self.hash4[h4] = pos;
            self.bt4_rebalance(cur_match, cur, len_limit, dict_limit);
            self.move_pos();
        }
    }

    #[inline(never)]
    fn bt4_find(&mut self, out: &mut [Match; MATCH_SCRATCH_CAP]) -> usize {
        let len_limit = (self.write_pos - self.stream_pos).min(MAX_MATCH_LEN);
        if len_limit < 4 {
            self.move_pos();
            return 0;
        }
        let cur = self.stream_pos;
        let pos = self.pos;
        let dict_limit = pos.saturating_sub(self.dict_size as u32);

        let (h2, h3, h4) = self.hashes4(cur);
        let match2 = self.hash2[h2];
        let match3 = self.hash3[h3];
        let cur_match = self.hash4[h4];
        self.hash2[h2] = pos;
        self.hash3[h3] = pos;

        if len_limit < self.nice_len {
            return self.bt4_find_tail(match2, match3, cur_match, cur, len_limit, out);
        }

        self.hash4[h4] = pos;
        let nice = self.nice_len;

        let mut count = 0usize;
        let max_len = self.check_short_matches(match2, match3, cur, len_limit, out, &mut count);
        if cur_match <= dict_limit {
            let p = self.cyclic_pos * 2;
            self.son[p] = 0;
            self.son[p + 1] = 0;
            self.move_pos();
            return count;
        }
        if max_len >= nice {
            self.bt4_rebalance(cur_match, cur, len_limit, dict_limit);
            self.move_pos();
            return count;
        }

        let count = self.bt4_step::<true>(
            cur_match,
            cur,
            len_limit,
            dict_limit,
            max_len,
            Some(out),
            count,
        );
        self.move_pos();
        count
    }

    /// Return `true` if the next `len` bytes look incompressible (very few local/dictionary 4-byte matches).
    pub(crate) fn looks_incompressible(&self, len: usize) -> bool {
        if self.kind != MatchFinderKind::Bt4 || len < 64 {
            return false;
        }
        let cur = self.stream_pos;
        let end = cur
            .saturating_add(len)
            .min(self.write_pos)
            .min(self.buf.len());
        if end.saturating_sub(cur) < 16 {
            return false;
        }
        let pos = self.pos;
        let dict_limit = pos.saturating_sub(self.dict_size as u32);
        let h4_mask = self.hash4_mask;
        let buf = &self.buf[..end];
        let mut hits = 0usize;
        let mut i = cur;
        while i + 4 <= end {
            let b0 = buf[i];
            let b1 = buf[i + 1];
            let b2 = buf[i + 2];
            let b3 = buf[i + 3];
            // Catch period-1 / period-2 / period-3 local repeats not yet in hash4
            if b0 == b2 || (b0 == b1 && b2 == b3) || (i > cur && b0 == buf[i - 1]) {
                hits += 1;
                if hits > 24 {
                    return false;
                }
            }
            let temp = CRC_TABLE[usize::from(b0)] ^ u32::from(b1);
            let temp3 = temp ^ (u32::from(b2) << 8);
            let h4 = ((temp3 ^ (CRC_TABLE[usize::from(b3)] << 5)) & h4_mask) as usize;
            let cur_match = self.hash4[h4];
            let cur_pos = pos + ((i - cur) as u32);
            if cur_match > dict_limit {
                let delta = cur_pos - cur_match;
                if delta > 0
                    && (delta as usize) <= i
                    && let Some(prev4) = buf.get(i - (delta as usize)..i - (delta as usize) + 4)
                    && prev4 == [b0, b1, b2, b3]
                {
                    hits += 4;
                    if hits > 24 {
                        return false;
                    }
                }
            }
            i += 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_match_finder_reset_and_position_normalization() {
        let mut mf = MatchFinder::new(MatchFinderKind::Bt4, 4096, 16, 8);
        mf.feed(b"hellohellohello");
        let mut matches = Vec::new();
        mf.find_matches(&mut matches);
        mf.pos = 0x7FFF_0000;
        mf.move_pos();
        assert!(mf.pos < 0x7FFF_0000);
        mf.reset();
        assert_eq!(mf.available(), 0);
    }

    #[test]
    fn test_match_finder_boundary_guards() {
        let mut mf = MatchFinder::new(MatchFinderKind::Bt4, 4096, 16, 8);
        mf.feed(b"AAAA");
        let buf_len = mf.buf.len();
        let mut matches = [ZERO_MATCH; MATCH_SCRATCH_CAP];
        let mut count = 0usize;
        assert_eq!(
            mf.check_short_matches(0, 0, 0, 2, &mut matches, &mut count),
            1
        );
        assert_eq!(
            mf.check_short_matches(0, 0, 0, buf_len + 1, &mut matches, &mut count),
            1
        );
        assert_eq!(mf.match_lens_rep4_at_dist(&[0; 4], 10, 0), ([0; 4], 0));
        assert_eq!(mf.match_len_at_dist(0, 0, 0), 0);
        assert_eq!(mf.match_len_at_rel(0, 0, 0), 0);
        assert_eq!(mf.match_len_at_rel(0, (buf_len + 1) as isize, 1), 0);
        assert_eq!(mf.match_len_at_rel(0, buf_len as isize, 1), 0);
        mf.move_pos();
        assert_eq!(mf.match_len_at_rel(0, 0, 1), 1);
        assert_eq!(mf.match_len_at_rel(0, 0, buf_len + 1), 1);
        mf.move_pos();
        mf.move_pos();
        assert_eq!(mf.match_len_at_rel(1, 0, buf_len - 1), 1);
        assert_eq!(mf.match_lens_rep4_at_rel(&[0; 4], 0, 0), [0; 4]);
        assert_eq!(
            mf.match_lens_rep4_at_rel(&[0; 4], buf_len as isize, 1),
            [0; 4]
        );
        mf.pos = 20;
        assert_eq!(
            mf.check_short_matches(0, 10, 2, 4, &mut matches, &mut count),
            1
        );
        mf.write_pos = buf_len + 1;
        mf.stream_pos = buf_len;
        assert_eq!(mf.match_lens_rep4_at_dist(&[0; 4], 10, 1), ([0; 4], 0));
    }

    #[test]
    fn test_safe_s1t03_r2_005_match_finder_bounds_and_empty_available() {
        for kind in [
            MatchFinderKind::Hc3,
            MatchFinderKind::Hc4,
            MatchFinderKind::Bt4,
        ] {
            let mut mf = MatchFinder::new(kind, 4096, 16, 8);
            let mut matches = vec![ZERO_MATCH];
            mf.find_matches(&mut matches);
            assert!(matches.is_empty());
            assert_eq!(mf.available(), 0);
            assert_eq!(mf.stream_pos, 0);

            let mut scratch = [ZERO_MATCH; MATCH_SCRATCH_CAP];
            assert_eq!(mf.find_matches_bt4(&mut scratch), 0);
            assert_eq!(mf.find_matches_non_bt4(&mut scratch), 0);
            assert_eq!(mf.stream_pos, 0);

            assert_eq!(mf.history_tail(100), b"");
            assert_eq!(mf.match_len_at_dist(0, usize::MAX, 16), 0);
            assert_eq!(mf.match_len_at_dist(u32::MAX, 0, 16), 0);
            assert_eq!(mf.match_len_at_dist(0, 0, 0), 0);

            let payload = b"ABCDEFGHABCDEFGHxyz";
            assert_eq!(mf.feed(payload), payload.len());
            mf.find_matches(&mut matches);
            assert_eq!(mf.history_tail(1), b"A");
            assert_eq!(mf.history_tail(100), b"A");
            mf.skip(7);
            assert_eq!(mf.history_tail(4), b"EFGH");
            assert_eq!(mf.match_len_at_dist(7, 0, 8), 8);
            assert_eq!(mf.match_len_at_dist(6, 0, 8), 0);
            assert!(!mf.looks_incompressible(32));
            mf.skip(1000);
            assert_eq!(mf.available(), 0);
            mf.find_matches(&mut matches);
            assert!(matches.is_empty());
            assert!(mf.stream_pos <= mf.write_pos);
        }

        let mut bt = MatchFinder::new(MatchFinderKind::Bt4, 4096, 16, 8);
        assert!(!bt.looks_incompressible(64));
        bt.feed(&[0x5Au8; 64]);
        assert!(!bt.looks_incompressible(64));
    }

    #[test]
    fn test_coverage_match_finder_bounds_norm_and_incompressible() {
        let mut mf = MatchFinder::new(MatchFinderKind::Bt4, 4096, 32, 8);
        mf.feed(b"ABCDABCD");
        // rel_cur with dist > cur hits None in match_lens_rep4_at_rel.
        assert_eq!(
            mf.match_lens_rep4_at_rel(&[100, 100, 100, 100], 0, 4),
            [0; 4]
        );
        // cur.checked_sub(back) == None in match_len_at_dist & cur.checked_add(offset) == None (`462`).
        assert_eq!(mf.match_len_at_dist(100, 0, 4), 0);
        mf.skip(1);
        assert_eq!(mf.match_len_at_dist(0, usize::MAX, 4), 0);
        // Trigger normalize_positions via batch skip when pos crosses 0x7FFF_0000 (Hc4 batch loop).
        let mut hc4 = MatchFinder::new(MatchFinderKind::Hc4, 4096, 32, 8);
        hc4.pos = 0x7FFE_FFF0;
        let big = vec![b'P'; 128];
        hc4.feed(&big);
        hc4.skip(64);
        assert!(hc4.pos < 0x7FFF_0000);

        // Trigger len == len_limit < nice in find_matches_bt4.
        let mut bt_eof = MatchFinder::new(MatchFinderKind::Bt4, 4096, 32, 8);
        let mut rep_pat = vec![b'R'; 40];
        rep_pat.extend_from_slice(&[b'S'; 10]);
        rep_pat.extend_from_slice(&[b'R'; 6]);
        bt_eof.feed(&rep_pat);
        let mut ms = vec![ZERO_MATCH; 32];
        while bt_eof.available() > 6 {
            bt_eof.find_matches(&mut ms);
        }
        assert_eq!(bt_eof.available(), 6);
        bt_eof.find_matches(&mut ms);

        // Invalid cyclic_pos / out-of-bounds guard in bt4_step (`845`).
        let mut bt_guard = MatchFinder::new(MatchFinderKind::Bt4, 4096, 8, 4);
        bt_guard.feed(b"ABCDXYZW01234567");
        bt_guard.cyclic_pos = bt_guard.cyclic_size;
        let mut scratch = [ZERO_MATCH; MATCH_SCRATCH_CAP];
        assert_eq!(
            bt_guard.bt4_step::<true>(bt_guard.pos, 0, 8, 0, 0, Some(&mut scratch), 0),
            0
        );

        // Trigger looks_incompressible hash4 hits > 24 without period-1/2/3 shortcut (requires Bt4).
        let mut m3 = MatchFinder::new(MatchFinderKind::Bt4, 4096, 16, 4);
        let block: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let mut total = Vec::new();
        total.extend_from_slice(&block);
        total.extend_from_slice(&block);
        m3.feed(&total);
        m3.skip(128);
        assert!(!m3.looks_incompressible(128));
    }
}
