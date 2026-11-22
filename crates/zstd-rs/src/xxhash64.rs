// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust XXH64 hash implementation used for RFC 8878 content checksums.

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

#[inline]
fn merge_round(mut acc: u64, val: u64) -> u64 {
    let val = round(0, val);
    acc ^= val;
    acc.wrapping_mul(PRIME64_1).wrapping_add(PRIME64_4)
}

#[inline]
fn read_le_u64(bytes: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    u64::from_le_bytes(arr)
}

#[inline]
fn read_le_u32(bytes: &[u8]) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(bytes);
    u32::from_le_bytes(arr)
}

#[inline]
fn avalanche(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(PRIME64_2);
    h ^= h >> 29;
    h = h.wrapping_mul(PRIME64_3);
    h ^= h >> 32;
    h
}

/// Computes the 64-bit XXH64 digest of `input` with the given `seed`.
#[must_use]
pub fn xxhash64(input: &[u8], seed: u64) -> u64 {
    let len = input.len() as u64;
    let mut h: u64;
    let tail: &[u8];

    if input.len() >= 32 {
        let mut v1 = seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2);
        let mut v2 = seed.wrapping_add(PRIME64_2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(PRIME64_1);

        let chunks = input.chunks_exact(32);
        tail = chunks.remainder();
        for chunk in chunks {
            v1 = round(v1, u64::from_le_bytes(chunk[0..8].try_into().unwrap()));
            v2 = round(v2, u64::from_le_bytes(chunk[8..16].try_into().unwrap()));
            v3 = round(v3, u64::from_le_bytes(chunk[16..24].try_into().unwrap()));
            v4 = round(v4, u64::from_le_bytes(chunk[24..32].try_into().unwrap()));
        }

        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
    } else {
        h = seed.wrapping_add(PRIME64_5);
        tail = input;
    }

    h = h.wrapping_add(len);
    finalize_tail(h, tail)
}

#[inline]
fn finalize_tail(mut h: u64, tail: &[u8]) -> u64 {
    let mut pos = 0usize;
    while pos + 8 <= tail.len() {
        let k1 = round(0, read_le_u64(&tail[pos..pos + 8]));
        h ^= k1;
        h = h
            .rotate_left(27)
            .wrapping_mul(PRIME64_1)
            .wrapping_add(PRIME64_4);
        pos += 8;
    }
    if pos + 4 <= tail.len() {
        let k1 = u64::from(read_le_u32(&tail[pos..pos + 4])).wrapping_mul(PRIME64_1);
        h ^= k1;
        h = h
            .rotate_left(23)
            .wrapping_mul(PRIME64_2)
            .wrapping_add(PRIME64_3);
        pos += 4;
    }
    while pos < tail.len() {
        h ^= u64::from(tail[pos]).wrapping_mul(PRIME64_5);
        h = h.rotate_left(11).wrapping_mul(PRIME64_1);
        pos += 1;
    }
    avalanche(h)
}

/// Streaming XXH64 hasher.
#[derive(Debug, Clone)]
pub struct XxHash64 {
    seed: u64,
    total_len: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    mem: [u8; 32],
    mem_len: usize,
}

impl XxHash64 {
    /// Creates a new streaming XXH64 hasher initialized with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            total_len: 0,
            v1: seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2),
            v2: seed.wrapping_add(PRIME64_2),
            v3: seed,
            v4: seed.wrapping_sub(PRIME64_1),
            mem: [0u8; 32],
            mem_len: 0,
        }
    }

    /// Feeds additional input bytes into the hash state.
    pub fn update(&mut self, input: &[u8]) {
        if input.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        let mut offset = 0usize;

        if self.mem_len > 0 {
            let need = 32 - self.mem_len;
            if input.len() < need {
                self.mem[self.mem_len..self.mem_len + input.len()].copy_from_slice(input);
                self.mem_len += input.len();
                return;
            }
            self.mem[self.mem_len..32].copy_from_slice(&input[..need]);
            self.v1 = round(self.v1, read_le_u64(&self.mem[0..8]));
            self.v2 = round(self.v2, read_le_u64(&self.mem[8..16]));
            self.v3 = round(self.v3, read_le_u64(&self.mem[16..24]));
            self.v4 = round(self.v4, read_le_u64(&self.mem[24..32]));
            self.mem_len = 0;
            offset = need;
        }

        let chunks = input[offset..].chunks_exact(32);
        let tail = chunks.remainder();
        let (mut v1, mut v2, mut v3, mut v4) = (self.v1, self.v2, self.v3, self.v4);
        for chunk in chunks {
            v1 = round(v1, u64::from_le_bytes(chunk[0..8].try_into().unwrap()));
            v2 = round(v2, u64::from_le_bytes(chunk[8..16].try_into().unwrap()));
            v3 = round(v3, u64::from_le_bytes(chunk[16..24].try_into().unwrap()));
            v4 = round(v4, u64::from_le_bytes(chunk[24..32].try_into().unwrap()));
        }
        self.v1 = v1;
        self.v2 = v2;
        self.v3 = v3;
        self.v4 = v4;

        if !tail.is_empty() {
            self.mem[..tail.len()].copy_from_slice(tail);
            self.mem_len = tail.len();
        }
    }

    /// Returns the finalized 64-bit hash without consuming the hasher state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = if self.total_len >= 32 {
            let mut acc = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
            acc = merge_round(acc, self.v1);
            acc = merge_round(acc, self.v2);
            acc = merge_round(acc, self.v3);
            merge_round(acc, self.v4)
        } else {
            self.seed.wrapping_add(PRIME64_5)
        };
        h = h.wrapping_add(self.total_len);
        finalize_tail(h, &self.mem[..self.mem_len])
    }

    /// Returns the low 32 bits of the XXH64 digest as used in Zstandard frame trailers.
    #[must_use]
    pub fn digest32(&self) -> u32 {
        (self.digest() & 0xFFFF_FFFF) as u32
    }
}
