// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! XZ v1.0.4 container muxer and demuxer (`\xFD7zXZ\x00`, blocks, VLIs, index, CRC32/CRC64/SHA-256).

use crate::crc64::{Crc32Hasher, Crc64Hasher, crc32_ieee};
use crate::error::{LzmaError, Result, StepResult, StreamAction, StreamStatus};
use crate::lzma::{
    DICT_SIZE_MIN, LzmaOptions, PRESET_DEFAULT, decode_dict_size_prop, encode_dict_size_prop,
};
use crate::lzma2::{
    DEFAULT_MAX_DICT_SIZE, DEFAULT_MAX_OUTPUT_SIZE, Lzma2DecodeOptions, Lzma2Decoder, Lzma2Encoder,
};

/// XZ Stream Header magic bytes (`\xFD7zXZ\x00`).
pub const HEADER_MAGIC: [u8; 6] = [0xFD, b'7', b'z', b'X', b'Z', 0x00];
/// XZ Stream Footer magic bytes (`YZ`).
pub const FOOTER_MAGIC: [u8; 2] = [b'Y', b'Z'];
/// Fixed size in bytes of both XZ Stream Header and Stream Footer.
pub const STREAM_HEADER_SIZE: usize = 12;
/// Maximum valid 63-bit Variable-Length Integer (`2^63 - 1`).
pub const VLI_MAX: u64 = u64::MAX / 2;
/// Official XZ Delta filter ID (`0x03`).
pub const FILTER_DELTA: u64 = 0x03;
/// Official XZ LZMA2 filter ID (`0x21`).
pub const FILTER_LZMA2: u64 = 0x21;

const CHECK_SIZES: [usize; 16] = [0, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64];

/// Integrity check algorithms defined by the XZ v1.0.4 specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CheckType {
    /// No integrity check (`Check ID = 0x00`, `0` bytes).
    None = 0x00,
    /// IEEE 802.3 CRC-32 (`Check ID = 0x01`, `4` bytes little-endian).
    Crc32 = 0x01,
    /// ECMA-182 CRC-64 (`Check ID = 0x04`, `8` bytes little-endian).
    Crc64 = 0x04,
    /// SHA-256 (`Check ID = 0x0A`, `32` bytes).
    Sha256 = 0x0A,
}

impl CheckType {
    /// Convert a 4-bit XZ Check ID (`0..=15`) into a supported [`CheckType`].
    pub fn from_id(id: u8) -> Result<Self> {
        match id {
            0x00 => Ok(Self::None),
            0x01 => Ok(Self::Crc32),
            0x04 => Ok(Self::Crc64),
            0x0A => Ok(Self::Sha256),
            0x02..=0x0F => Err(LzmaError::UnsupportedCheck(id)),
            _ => Err(LzmaError::InvalidStreamFlags),
        }
    }

    /// Return the byte length of this check field (`0`, `4`, `8`, or `32`).
    #[must_use]
    pub const fn size(self) -> usize {
        CHECK_SIZES[self as usize]
    }
}

/// Return the XZ spec Check field byte length for any 4-bit Check ID (`0..=15`).
#[must_use]
pub const fn check_size_for_id(id: u8) -> Option<usize> {
    if id <= 15 {
        Some(CHECK_SIZES[id as usize])
    } else {
        None
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 incremental hasher.
#[derive(Debug, Clone)]
struct Sha256Hasher {
    state: [u32; 8],
    len_bytes: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256Hasher {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    const fn new() -> Self {
        Self {
            state: Self::INIT,
            len_bytes: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut sched = [0u32; 64];
        for (idx, word) in sched[..16].iter_mut().enumerate() {
            let off = idx * 4;
            *word =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for idx in 16..64 {
            let s0 = sched[idx - 15].rotate_right(7)
                ^ sched[idx - 15].rotate_right(18)
                ^ (sched[idx - 15] >> 3);
            let s1 = sched[idx - 2].rotate_right(17)
                ^ sched[idx - 2].rotate_right(19)
                ^ (sched[idx - 2] >> 10);
            sched[idx] = sched[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(sched[idx - 7])
                .wrapping_add(s1);
        }
        let [
            mut va,
            mut vb,
            mut vc,
            mut vd,
            mut ve,
            mut vf,
            mut vg,
            mut vh,
        ] = *state;
        for (round, &k_word) in Self::K.iter().enumerate() {
            let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let ch = (ve & vf) ^ ((!ve) & vg);
            let temp1 = vh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_word)
                .wrapping_add(sched[round]);
            let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
            let temp2 = s0.wrapping_add(maj);

            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(temp1);
            vd = vc;
            vc = vb;
            vb = va;
            va = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(va);
        state[1] = state[1].wrapping_add(vb);
        state[2] = state[2].wrapping_add(vc);
        state[3] = state[3].wrapping_add(vd);
        state[4] = state[4].wrapping_add(ve);
        state[5] = state[5].wrapping_add(vf);
        state[6] = state[6].wrapping_add(vg);
        state[7] = state[7].wrapping_add(vh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len_bytes = self.len_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().expect("64 bytes");
            Self::compress_block(&mut self.state, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.len_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let rem = 64 - self.buf_len;
            self.buf[self.buf_len..].fill(0);
            let blk = self.buf;
            Self::compress_block(&mut self.state, &blk);
            self.buf_len = 0;
            let _ = rem;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        Self::compress_block(&mut self.state, &blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

#[derive(Debug, Clone)]
enum CheckHasher {
    None,
    Crc32(Crc32Hasher),
    Crc64(Crc64Hasher),
    Sha256(Sha256Hasher),
}

impl CheckHasher {
    fn for_check_id(id: u8) -> Self {
        match id {
            0x01 => Self::Crc32(Crc32Hasher::new()),
            0x04 => Self::Crc64(Crc64Hasher::new()),
            0x0A => Self::Sha256(Sha256Hasher::new()),
            _ => Self::None,
        }
    }

    #[inline]
    fn update_nonzero(&mut self, data: &[u8]) {
        match self {
            Self::None => {}
            Self::Crc32(h) => h.update(data),
            Self::Crc64(h) => h.update(data),
            Self::Sha256(h) => h.update(data),
        }
    }

    #[inline(never)]
    fn update_nonzero_slow(&mut self, data: &[u8]) {
        self.update_nonzero(data);
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        if !matches!(self, Self::None) {
            self.update_nonzero_slow(data);
        }
    }

    fn finalize_bytes(self, out: &mut Vec<u8>) {
        match self {
            Self::None => {}
            Self::Crc32(h) => out.extend_from_slice(&h.finalize().to_le_bytes()),
            Self::Crc64(h) => out.extend_from_slice(&h.finalize().to_le_bytes()),
            Self::Sha256(h) => out.extend_from_slice(&h.finalize()),
        }
    }
}

/// Return the encoded length (`1..=9` bytes) of a 63-bit XZ VLI, or `None` if `vli > VLI_MAX`.
#[must_use]
pub const fn vli_size(mut vli: u64) -> Option<usize> {
    if vli > VLI_MAX {
        return None;
    }
    let mut size = 1usize;
    while vli >= 0x80 {
        vli >>= 7;
        size += 1;
    }
    Some(size)
}

/// Encode a 63-bit XZ Variable-Length Integer into `out`.
pub fn encode_vli(mut vli: u64, out: &mut Vec<u8>) -> Result<usize> {
    if vli > VLI_MAX {
        return Err(LzmaError::CorruptData("VLI exceeds 63-bit maximum"));
    }
    let start = out.len();
    while vli >= 0x80 {
        out.push(((vli & 0x7F) as u8) | 0x80);
        vli >>= 7;
    }
    out.push((vli & 0x7F) as u8);
    Ok(out.len() - start)
}

/// Outcome of attempting to decode an XZ VLI from an input slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VliDecode {
    /// Complete VLI decoded: `(value, bytes_consumed)`.
    Value(u64, usize),
    /// Slice ended while continuation bit (`0x80`) was set.
    Incomplete,
}

/// Decode a minimal 63-bit XZ Variable-Length Integer from `input`.
pub fn decode_vli(input: &[u8]) -> Result<VliDecode> {
    if input.is_empty() {
        return Ok(VliDecode::Incomplete);
    }
    let mut val = u64::from(input[0] & 0x7F);
    let mut i = 0usize;
    while (input[i] & 0x80) != 0 {
        i += 1;
        if i >= 9 {
            return Err(LzmaError::CorruptData("XZ VLI exceeds 9 bytes"));
        }
        if i >= input.len() {
            return Ok(VliDecode::Incomplete);
        }
        let b = input[i];
        if b == 0x00 {
            return Err(LzmaError::CorruptData("non-minimal XZ VLI trailing zero"));
        }
        val |= u64::from(b & 0x7F) << (i * 7);
    }
    Ok(VliDecode::Value(val, i + 1))
}

/// Encode a 12-byte XZ Stream Header for `check`.
#[must_use]
pub fn encode_stream_header(check: CheckType) -> [u8; STREAM_HEADER_SIZE] {
    let mut hdr = [0u8; STREAM_HEADER_SIZE];
    hdr[..6].copy_from_slice(&HEADER_MAGIC);
    hdr[6] = 0x00;
    hdr[7] = check as u8;
    let crc = crc32_ieee(0, &hdr[6..8]);
    hdr[8..12].copy_from_slice(&crc.to_le_bytes());
    hdr
}

/// Encode a 12-byte XZ Stream Footer for `check` and exact `backward_size` (multiple of 4).
pub fn encode_stream_footer(
    check: CheckType,
    backward_size: u64,
) -> Result<[u8; STREAM_HEADER_SIZE]> {
    if backward_size < 4 || !backward_size.is_multiple_of(4) || backward_size > (1u64 << 34) {
        return Err(LzmaError::InvalidOptions("invalid XZ backward_size"));
    }
    let stored = ((backward_size / 4) - 1) as u32;
    let mut ftr = [0u8; STREAM_HEADER_SIZE];
    ftr[4..8].copy_from_slice(&stored.to_le_bytes());
    ftr[8] = 0x00;
    ftr[9] = check as u8;
    let crc = crc32_ieee(0, &ftr[4..10]);
    ftr[..4].copy_from_slice(&crc.to_le_bytes());
    ftr[10..12].copy_from_slice(&FOOTER_MAGIC);
    Ok(ftr)
}

/// Decode and verify a 12-byte XZ Stream Header, returning the raw 4-bit Check ID.
pub fn decode_stream_header(hdr: &[u8; STREAM_HEADER_SIZE]) -> Result<u8> {
    if hdr[..6] != HEADER_MAGIC {
        return Err(LzmaError::InvalidMagic);
    }
    let stored_crc = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if crc32_ieee(0, &hdr[6..8]) != stored_crc {
        return Err(LzmaError::ChecksumMismatch);
    }
    if hdr[6] != 0 || (hdr[7] & 0xF0) != 0 {
        return Err(LzmaError::InvalidStreamFlags);
    }
    Ok(hdr[7] & 0x0F)
}

/// Decode and verify a 12-byte XZ Stream Footer, returning `(check_id, backward_size)`.
pub fn decode_stream_footer(ftr: &[u8; STREAM_HEADER_SIZE]) -> Result<(u8, u64)> {
    if ftr[10..12] != FOOTER_MAGIC {
        return Err(LzmaError::CorruptData("invalid XZ stream footer magic"));
    }
    let stored_crc = u32::from_le_bytes([ftr[0], ftr[1], ftr[2], ftr[3]]);
    if crc32_ieee(0, &ftr[4..10]) != stored_crc {
        return Err(LzmaError::ChecksumMismatch);
    }
    if ftr[8] != 0 || (ftr[9] & 0xF0) != 0 {
        return Err(LzmaError::InvalidStreamFlags);
    }
    let stored_bw = u64::from(u32::from_le_bytes([ftr[4], ftr[5], ftr[6], ftr[7]]));
    let backward_size = (stored_bw + 1) * 4;
    Ok((ftr[9] & 0x0F, backward_size))
}

/// Parsed filter configuration inside an XZ Block Header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterConfig {
    /// Byte-wise Delta pre-filter (`distance` in `1..=256`).
    Delta {
        /// Byte distance (`1..=256`).
        distance: u16,
    },
    /// LZMA2 terminal filter with decoded dictionary size.
    Lzma2 {
        /// Dictionary size in bytes (`4096 ..= u32::MAX`).
        dict_size: u32,
    },
}

#[derive(Debug, Clone)]
struct DeltaDecoder {
    distance: u8,
    pos: u8,
    history: [u8; 256],
}

impl DeltaDecoder {
    fn new(distance: u16) -> Self {
        Self {
            distance: (distance & 0xFF) as u8,
            pos: 0,
            history: [0u8; 256],
        }
    }

    fn decode_in_place(&mut self, buf: &mut [u8]) {
        for byte in buf {
            let prev = self.history[self.distance.wrapping_add(self.pos) as usize];
            let decoded = byte.wrapping_add(prev);
            self.history[self.pos as usize] = decoded;
            *byte = decoded;
            self.pos = self.pos.wrapping_sub(1);
        }
    }
}

#[derive(Debug, Clone)]
struct DeltaEncoder {
    distance: u8,
    pos: u8,
    history: [u8; 256],
}

impl DeltaEncoder {
    fn new(distance: u16) -> Self {
        Self {
            distance: (distance & 0xFF) as u8,
            pos: 0,
            history: [0u8; 256],
        }
    }

    fn encode_slice(&mut self, input: &[u8], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(input.len());
        for &byte in input {
            let prev = self.history[self.distance.wrapping_add(self.pos) as usize];
            self.history[self.pos as usize] = byte;
            out.push(byte.wrapping_sub(prev));
            self.pos = self.pos.wrapping_sub(1);
        }
    }
}

/// Parsed XZ Block Header fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockHeader {
    /// Total Block Header byte length (`8..=1024`, multiple of 4).
    pub header_size: usize,
    /// Optional declared Compressed Data size (excluding padding and check).
    pub compressed_size: Option<u64>,
    /// Optional declared Uncompressed Data size.
    pub uncompressed_size: Option<u64>,
    /// Ordered filter chain (`1..=4` filters, terminating in [`FilterConfig::Lzma2`]).
    pub filters: Vec<FilterConfig>,
}

impl BlockHeader {
    /// Encode this Block Header with 4-byte alignment padding and trailing CRC-32.
    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        if self.filters.is_empty() || self.filters.len() > 4 {
            return Err(LzmaError::InvalidOptions(
                "XZ block header requires 1..=4 filters",
            ));
        }
        if let Some(0) = self.compressed_size {
            return Err(LzmaError::InvalidOptions(
                "XZ block header compressed_size must be non-zero",
            ));
        }
        let mut buf = Vec::with_capacity(32);
        buf.push(0); // placeholder for encoded header size
        let mut flags = ((self.filters.len() - 1) & 0x03) as u8;
        if self.compressed_size.is_some() {
            flags |= 0x40;
        }
        if self.uncompressed_size.is_some() {
            flags |= 0x80;
        }
        buf.push(flags);
        if let Some(cs) = self.compressed_size {
            encode_vli(cs, &mut buf)?;
        }
        if let Some(us) = self.uncompressed_size {
            encode_vli(us, &mut buf)?;
        }
        for (idx, filter) in self.filters.iter().enumerate() {
            let is_last = idx + 1 == self.filters.len();
            match *filter {
                FilterConfig::Delta { distance } => {
                    if is_last {
                        return Err(LzmaError::InvalidOptions(
                            "Delta filter cannot be last in XZ filter chain",
                        ));
                    }
                    if !(1..=256).contains(&distance) {
                        return Err(LzmaError::InvalidOptions(
                            "Delta filter distance must be in 1..=256",
                        ));
                    }
                    encode_vli(FILTER_DELTA, &mut buf).expect("small vli fits");
                    encode_vli(1, &mut buf).expect("small vli fits");
                    buf.push((distance - 1) as u8);
                }
                FilterConfig::Lzma2 { dict_size } => {
                    if !is_last {
                        return Err(LzmaError::InvalidOptions(
                            "LZMA2 filter must be last in XZ filter chain",
                        ));
                    }
                    if dict_size < DICT_SIZE_MIN {
                        return Err(LzmaError::InvalidOptions(
                            "LZMA2 dict_size must be at least 4096 bytes",
                        ));
                    }
                    encode_vli(FILTER_LZMA2, &mut buf).expect("small vli fits");
                    encode_vli(1, &mut buf).expect("small vli fits");
                    buf.push(encode_dict_size_prop(dict_size));
                }
            }
        }
        while !(buf.len() + 4).is_multiple_of(4) {
            buf.push(0);
        }
        let total = buf.len() + 4;
        if total > 1024 {
            return Err(LzmaError::InvalidOptions(
                "XZ block header exceeds 1024-byte maximum",
            ));
        }
        buf[0] = ((total / 4) - 1) as u8;
        let crc = crc32_ieee(0, &buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    /// Decode and verify an XZ Block Header buffer (whose length equals `(raw[0] + 1) * 4`).
    pub fn decode_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8
            || raw.len() > 1024
            || !raw.len().is_multiple_of(4)
            || raw[0] == 0
            || (usize::from(raw[0]) + 1) * 4 != raw.len()
        {
            return Err(LzmaError::CorruptData("invalid XZ block header size"));
        }
        let body_len = raw.len() - 4;
        let stored_crc = u32::from_le_bytes([
            raw[body_len],
            raw[body_len + 1],
            raw[body_len + 2],
            raw[body_len + 3],
        ]);
        if crc32_ieee(0, &raw[..body_len]) != stored_crc {
            return Err(LzmaError::ChecksumMismatch);
        }

        let flags = raw[1];
        if (flags & 0x3C) != 0 {
            return Err(LzmaError::InvalidStreamFlags);
        }
        let num_filters = usize::from(flags & 0x03) + 1;
        let has_comp = (flags & 0x40) != 0;
        let has_uncomp = (flags & 0x80) != 0;
        let mut pos = 2usize;

        let compressed_size = if has_comp {
            let VliDecode::Value(v, n) = decode_vli(&raw[pos..body_len])? else {
                return Err(LzmaError::CorruptData(
                    "truncated block compressed_size VLI",
                ));
            };
            if v == 0 {
                return Err(LzmaError::CorruptData(
                    "block header compressed_size must be non-zero",
                ));
            }
            pos += n;
            Some(v)
        } else {
            None
        };

        let uncompressed_size = if has_uncomp {
            let VliDecode::Value(v, n) = decode_vli(&raw[pos..body_len])? else {
                return Err(LzmaError::CorruptData(
                    "truncated block uncompressed_size VLI",
                ));
            };
            pos += n;
            Some(v)
        } else {
            None
        };

        let mut filters = Vec::with_capacity(num_filters);
        for idx in 0..num_filters {
            let VliDecode::Value(fid, n1) = decode_vli(&raw[pos..body_len])? else {
                return Err(LzmaError::CorruptData("truncated filter ID VLI"));
            };
            pos += n1;
            if fid >= (1u64 << 62) {
                return Err(LzmaError::CorruptData(
                    "reserved internal filter ID >= 2^62 in XZ header",
                ));
            }
            let VliDecode::Value(props_len_u64, n2) = decode_vli(&raw[pos..body_len])? else {
                return Err(LzmaError::CorruptData("truncated filter props size VLI"));
            };
            pos += n2;
            let props_len = usize::try_from(props_len_u64)
                .map_err(|_| LzmaError::CorruptData("filter properties length overflow"))?;
            if props_len > body_len - pos {
                return Err(LzmaError::CorruptData(
                    "filter properties exceed block header",
                ));
            }
            let props = &raw[pos..pos + props_len];
            pos += props_len;

            let is_last = idx + 1 == num_filters;
            match fid {
                FILTER_LZMA2 => {
                    if !is_last {
                        return Err(LzmaError::CorruptData(
                            "LZMA2 filter cannot be non-last in chain",
                        ));
                    }
                    if props.len() != 1 {
                        return Err(LzmaError::CorruptData(
                            "LZMA2 filter properties must be 1 byte",
                        ));
                    }
                    let dict_size = decode_dict_size_prop(props[0])?;
                    filters.push(FilterConfig::Lzma2 { dict_size });
                }
                FILTER_DELTA => {
                    if is_last {
                        return Err(LzmaError::CorruptData(
                            "Delta filter cannot be last in chain",
                        ));
                    }
                    if props.len() != 1 {
                        return Err(LzmaError::CorruptData(
                            "Delta filter properties must be 1 byte",
                        ));
                    }
                    filters.push(FilterConfig::Delta {
                        distance: u16::from(props[0]) + 1,
                    });
                }
                other => return Err(LzmaError::UnsupportedFilter(other)),
            }
        }

        if raw[pos..body_len].iter().any(|&b| b != 0) {
            return Err(LzmaError::CorruptData("non-zero XZ block header padding"));
        }

        Ok(Self {
            header_size: raw.len(),
            compressed_size,
            uncompressed_size,
            filters,
        })
    }
}

/// Configuration options for [`XzEncoder`] and one-shot XZ compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XzEncodeOptions {
    /// Core LZMA2 encoder parameters.
    pub lzma: LzmaOptions,
    /// Integrity check stored in the Stream Header, Block Checks, and Stream Footer.
    pub check: CheckType,
    /// Optional uncompressed byte boundary at which to split XZ Blocks.
    pub block_size: Option<u64>,
    /// Optional byte-wise Delta pre-filter distance (`1..=256`).
    pub delta_distance: Option<u16>,
}

impl Default for XzEncodeOptions {
    fn default() -> Self {
        Self {
            lzma: LzmaOptions::from_preset(PRESET_DEFAULT).expect("default preset valid"),
            check: CheckType::Crc64,
            block_size: None,
            delta_distance: None,
        }
    }
}

impl XzEncodeOptions {
    /// Build options from a preset (`0..=9` optionally OR'd with `PRESET_EXTREME`) and check type.
    pub fn from_preset(preset: u32, check: CheckType) -> Result<Self> {
        Ok(Self {
            lzma: LzmaOptions::from_preset(preset)?,
            check,
            block_size: None,
            delta_distance: None,
        })
    }

    fn validate(&self) -> Result<()> {
        self.lzma.validate()?;
        if let Some(bs) = self.block_size
            && bs == 0
        {
            return Err(LzmaError::InvalidOptions("block_size must be non-zero"));
        }
        if let Some(d) = self.delta_distance
            && !(1..=256).contains(&d)
        {
            return Err(LzmaError::InvalidOptions(
                "delta distance must be in 1..=256",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct IndexRecord {
    unpadded_size: u64,
    uncompressed_size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XzEncPhase {
    BetweenBlocks,
    BlockActive,
    Finished,
}

/// Streaming XZ v1.0.4 encoder supporting `Run`, `SyncFlush`, `FullFlush`, and `Finish`.
#[derive(Debug, Clone)]
pub struct XzEncoder {
    options: XzEncodeOptions,
    lzma2: Option<Lzma2Encoder>,
    delta: Option<DeltaEncoder>,
    delta_scratch: Vec<u8>,
    phase: XzEncPhase,
    pending_flush: Option<StreamAction>,
    block_header_size: u64,
    block_comp_bytes: u64,
    block_uncomp_bytes: u64,
    check_hasher: CheckHasher,
    records: Vec<IndexRecord>,
    out_buf: Vec<u8>,
    out_pos: usize,
}

impl XzEncoder {
    /// Construct a new streaming XZ encoder from a preset (`0..=9` + optional `PRESET_EXTREME`).
    pub fn new(preset: u32, check: CheckType) -> Result<Self> {
        Self::with_options(XzEncodeOptions::from_preset(preset, check)?)
    }

    /// Construct a new streaming XZ encoder from explicit [`XzEncodeOptions`].
    pub fn with_options(options: XzEncodeOptions) -> Result<Self> {
        options.validate()?;
        let hdr = encode_stream_header(options.check);
        let mut out_buf = Vec::with_capacity(68 * 1024);
        out_buf.extend_from_slice(&hdr);
        Ok(Self {
            options,
            lzma2: None,
            delta: options.delta_distance.map(DeltaEncoder::new),
            delta_scratch: Vec::new(),
            phase: XzEncPhase::BetweenBlocks,
            pending_flush: None,
            block_header_size: 0,
            block_comp_bytes: 0,
            block_uncomp_bytes: 0,
            check_hasher: CheckHasher::for_check_id(options.check as u8),
            records: Vec::new(),
            out_buf,
            out_pos: 0,
        })
    }

    fn drain_out(&mut self, output: &mut [u8], out_pos: &mut usize) -> bool {
        if self.out_pos < self.out_buf.len() {
            let avail_out = output.len() - *out_pos;
            let rem = self.out_buf.len() - self.out_pos;
            let take = avail_out.min(rem);
            output[*out_pos..*out_pos + take]
                .copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + take]);
            *out_pos += take;
            self.out_pos += take;
            if self.out_pos == self.out_buf.len() {
                self.out_buf.clear();
                self.out_pos = 0;
            }
        }
        self.out_pos == self.out_buf.len()
    }

    fn start_block(&mut self) {
        let mut filters = Vec::with_capacity(2);
        if let Some(d) = self.options.delta_distance {
            filters.push(FilterConfig::Delta { distance: d });
        }
        filters.push(FilterConfig::Lzma2 {
            dict_size: self.options.lzma.dict_size,
        });
        let bh = BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters,
        };
        let bh_bytes = bh.encode_bytes().expect("validated xz block header");
        self.block_header_size = bh_bytes.len() as u64;
        self.block_comp_bytes = 0;
        self.block_uncomp_bytes = 0;
        self.check_hasher = CheckHasher::for_check_id(self.options.check as u8);
        self.out_buf.extend_from_slice(&bh_bytes);
        self.lzma2 = Some(Lzma2Encoder::new(self.options.lzma).expect("validated lzma2 options"));
        self.delta = self.options.delta_distance.map(DeltaEncoder::new);
        self.delta_scratch.clear();
        self.phase = XzEncPhase::BlockActive;
    }

    fn finish_active_block(&mut self) {
        let lzma2 = self.lzma2.as_mut().expect("active block has lzma2");
        let mut tmp = [0u8; 16 * 1024];
        loop {
            let step = lzma2
                .compress(&[], &mut tmp, StreamAction::Finish)
                .expect("lzma2 finish cannot fail");
            self.out_buf.extend_from_slice(&tmp[..step.produced]);
            self.block_comp_bytes += step.produced as u64;
            if step.status == StreamStatus::StreamEnd {
                break;
            }
        }
        let unpadded =
            self.block_header_size + self.block_comp_bytes + self.options.check.size() as u64;
        while !self.block_comp_bytes.is_multiple_of(4) {
            self.out_buf.push(0);
            self.block_comp_bytes += 1;
        }
        let hasher = core::mem::replace(
            &mut self.check_hasher,
            CheckHasher::for_check_id(self.options.check as u8),
        );
        hasher.finalize_bytes(&mut self.out_buf);
        self.records.push(IndexRecord {
            unpadded_size: unpadded,
            uncompressed_size: self.block_uncomp_bytes,
        });
        self.phase = XzEncPhase::BetweenBlocks;
        self.lzma2 = None;
    }

    fn emit_index_and_footer(&mut self) {
        let mut idx = Vec::with_capacity(16 + self.records.len() * 8);
        idx.push(0x00);
        encode_vli(self.records.len() as u64, &mut idx).expect("vli fits");
        for rec in &self.records {
            encode_vli(rec.unpadded_size, &mut idx).expect("vli fits");
            encode_vli(rec.uncompressed_size, &mut idx).expect("vli fits");
        }
        while !(idx.len() + 4).is_multiple_of(4) {
            idx.push(0);
        }
        let crc = crc32_ieee(0, &idx);
        idx.extend_from_slice(&crc.to_le_bytes());
        let ftr = encode_stream_footer(self.options.check, idx.len() as u64)
            .expect("aligned xz index size fits footer");
        self.out_buf.extend_from_slice(&idx);
        self.out_buf.extend_from_slice(&ftr);
        self.phase = XzEncPhase::Finished;
    }

    fn feed_lzma2(&mut self, slice: &[u8]) -> usize {
        if let Some(ref mut delta) = self.delta {
            let take = slice.len().min(32 * 1024);
            let raw_chunk = &slice[..take];
            self.check_hasher.update(raw_chunk);
            self.block_uncomp_bytes += take as u64;
            delta.encode_slice(raw_chunk, &mut self.delta_scratch);
            let lzma2 = self.lzma2.as_mut().expect("lzma2 active");
            let mut pos = 0usize;
            let mut tmp = [0u8; 16 * 1024];
            let mut done = false;
            while !done {
                let step = lzma2
                    .compress(&self.delta_scratch[pos..], &mut tmp, StreamAction::Run)
                    .expect("lzma2 feed cannot fail");
                pos += step.consumed;
                self.out_buf.extend_from_slice(&tmp[..step.produced]);
                self.block_comp_bytes += step.produced as u64;
                done = pos == self.delta_scratch.len() && step.produced < tmp.len();
            }
            return take;
        }

        let lzma2 = self.lzma2.as_mut().expect("lzma2 active");
        let mut tmp = [0u8; 16 * 1024];
        let step = lzma2
            .compress(slice, &mut tmp, StreamAction::Run)
            .expect("lzma2 feed cannot fail");
        if step.consumed > 0 {
            self.check_hasher.update(&slice[..step.consumed]);
            self.block_uncomp_bytes += step.consumed as u64;
        }
        self.out_buf.extend_from_slice(&tmp[..step.produced]);
        self.block_comp_bytes += step.produced as u64;
        if step.produced == tmp.len() {
            loop {
                let drain = lzma2
                    .compress(&[], &mut tmp, StreamAction::Run)
                    .expect("lzma2 drain cannot fail");
                self.out_buf.extend_from_slice(&tmp[..drain.produced]);
                self.block_comp_bytes += drain.produced as u64;
                if drain.produced < tmp.len() {
                    break;
                }
            }
        }
        step.consumed
    }

    /// Incrementally compress `input` into an XZ stream in `output`.
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        if let Some(pending) = self.pending_flush {
            if !input.is_empty() {
                return Err(LzmaError::InvalidOptions(
                    "new input supplied while XZ flush is pending",
                ));
            }
            if action != pending {
                return Err(LzmaError::InvalidOptions(
                    "stream action changed while XZ flush is pending",
                ));
            }
        } else if self.phase == XzEncPhase::Finished
            && (!input.is_empty() || action != StreamAction::Finish)
        {
            return Err(LzmaError::InvalidOptions("XZ stream already finished"));
        }

        let mut in_pos = 0usize;
        let mut out_pos = 0usize;

        loop {
            if !self.drain_out(output, &mut out_pos) {
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::Continue,
                });
            }

            if self.phase == XzEncPhase::Finished {
                self.pending_flush = None;
                return Ok(StepResult {
                    consumed: in_pos,
                    produced: out_pos,
                    status: StreamStatus::StreamEnd,
                });
            }

            if in_pos < input.len() {
                if self.phase != XzEncPhase::BlockActive {
                    self.start_block();
                }
                let max_take = if let Some(limit) = self.options.block_size {
                    let rem = limit - self.block_uncomp_bytes;
                    (input.len() - in_pos).min(usize::try_from(rem).unwrap_or(usize::MAX))
                } else {
                    input.len() - in_pos
                };
                let c = self.feed_lzma2(&input[in_pos..in_pos + max_take]);
                in_pos += c;
                if let Some(limit) = self.options.block_size
                    && self.block_uncomp_bytes >= limit
                {
                    self.finish_active_block();
                }
                if in_pos == input.len() && action != StreamAction::Run {
                    self.pending_flush = Some(action);
                }
                continue;
            }

            if action != StreamAction::Run {
                self.pending_flush = Some(action);
            }

            match action {
                StreamAction::Run => {
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::Continue,
                    });
                }
                StreamAction::SyncFlush => {
                    if self.phase == XzEncPhase::BlockActive {
                        let lzma2 = self.lzma2.as_mut().expect("lzma2 active");
                        let mut tmp = [0u8; 16 * 1024];
                        let step = lzma2
                            .compress(&[], &mut tmp, StreamAction::SyncFlush)
                            .expect("lzma2 sync flush cannot fail");
                        self.out_buf.extend_from_slice(&tmp[..step.produced]);
                        self.block_comp_bytes += step.produced as u64;
                        if step.status == StreamStatus::Continue || !self.out_buf.is_empty() {
                            continue;
                        }
                    }
                    self.pending_flush = None;
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::StreamEnd,
                    });
                }
                StreamAction::FullFlush => {
                    if self.phase == XzEncPhase::BlockActive {
                        self.finish_active_block();
                        continue;
                    }
                    self.pending_flush = None;
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::StreamEnd,
                    });
                }
                StreamAction::Finish => {
                    if self.phase == XzEncPhase::BlockActive {
                        self.finish_active_block();
                        continue;
                    }
                    self.emit_index_and_footer();
                }
            }
        }
    }
}

/// Safety and compatibility options for [`XzDecoder`] and [`decompress_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XzDecodeOptions {
    /// Maximum LZMA2 dictionary size in bytes allowed (`default = 256 MiB`).
    pub max_dict_size: u32,
    /// Optional cap on total decompressed output bytes (`default = Some(256 MiB)`).
    pub max_output_size: Option<usize>,
    /// Whether to decode concatenated XZ streams and trailing 4-byte aligned null padding (`default = true`).
    pub concatenated: bool,
    /// Skip verification of per-block Check fields (`default = false`). Header/Index/Footer CRC32 are always checked.
    pub ignore_check: bool,
    /// Allow decoding streams whose Check ID is reserved/unknown without returning [`LzmaError::UnsupportedCheck`] (`default = true`).
    pub allow_unsupported_check: bool,
}

impl Default for XzDecodeOptions {
    fn default() -> Self {
        Self {
            max_dict_size: DEFAULT_MAX_DICT_SIZE,
            max_output_size: Some(DEFAULT_MAX_OUTPUT_SIZE),
            concatenated: true,
            ignore_check: false,
            allow_unsupported_check: true,
        }
    }
}

impl XzDecodeOptions {
    /// Construct decode options with no dictionary or output size caps.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_dict_size: u32::MAX,
            max_output_size: None,
            concatenated: true,
            ignore_check: false,
            allow_unsupported_check: true,
        }
    }
}

#[derive(Debug, Clone)]
enum XzDecState {
    StreamHeader {
        have: usize,
        buf: [u8; 12],
    },
    BlockOrIndexStart,
    BlockHeader {
        total: usize,
        have: usize,
        buf: Vec<u8>,
    },
    BlockData {
        header: BlockHeader,
        comp_bytes: u64,
        uncomp_bytes: u64,
    },
    BlockPadding {
        unpadded_size: u64,
        uncomp_bytes: u64,
        pad_rem: usize,
    },
    BlockCheck {
        unpadded_size: u64,
        uncomp_bytes: u64,
        check_len: usize,
        have: usize,
        buf: [u8; 64],
    },
    IndexNumRecords {
        buf: [u8; 9],
        have: usize,
        crc_hasher: Crc32Hasher,
        index_bytes: u64,
    },
    IndexRecord {
        remaining: u64,
        rec_idx: usize,
        reading_uncomp: bool,
        unpadded: u64,
        buf: [u8; 9],
        have: usize,
        crc_hasher: Crc32Hasher,
        index_bytes: u64,
    },
    IndexPadding {
        index_len_no_crc: u64,
        crc_hasher: Crc32Hasher,
    },
    IndexCrc {
        total_index_len: u64,
        expected_crc: u32,
        have: usize,
        buf: [u8; 4],
    },
    StreamFooter {
        expected_index_len: u64,
        have: usize,
        buf: [u8; 12],
    },
    StreamPadding {
        zero_count: usize,
    },
    Done,
    Failed,
}

/// Streaming XZ v1.0.4 decoder supporting concatenated streams and 1-byte..4K chunk boundaries.
#[derive(Debug, Clone)]
pub struct XzDecoder {
    options: XzDecodeOptions,
    state: XzDecState,
    first_stream: bool,
    stream_check_id: u8,
    lzma2: Option<Lzma2Decoder>,
    deltas: Vec<DeltaDecoder>,
    check_hasher: CheckHasher,
    records: Vec<IndexRecord>,
    total_out: usize,
}

impl Default for XzDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl XzDecoder {
    /// Construct a new streaming XZ decoder with [`XzDecodeOptions::default()`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(XzDecodeOptions::default())
    }

    /// Construct a new streaming XZ decoder enforcing `options`.
    #[must_use]
    pub fn with_options(options: XzDecodeOptions) -> Self {
        Self {
            options,
            state: XzDecState::StreamHeader {
                have: 0,
                buf: [0; 12],
            },
            first_stream: true,
            stream_check_id: 0,
            lzma2: None,
            deltas: Vec::new(),
            check_hasher: CheckHasher::None,
            records: Vec::new(),
            total_out: 0,
        }
    }

    fn verify_check(&mut self, check_len: usize, stored: &[u8]) -> Result<()> {
        if self.options.ignore_check {
            return Ok(());
        }
        let hasher = core::mem::replace(&mut self.check_hasher, CheckHasher::None);
        match self.stream_check_id {
            0x01 | 0x04 | 0x0A => {
                let mut computed = Vec::with_capacity(check_len);
                hasher.finalize_bytes(&mut computed);
                if computed.as_slice() != &stored[..check_len] {
                    return Err(LzmaError::ChecksumMismatch);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn step_vli_hash(
        buf: &mut [u8; 9],
        have: &mut usize,
        crc_hasher: &mut Crc32Hasher,
        index_bytes: &mut u64,
        input: &[u8],
        in_pos: &mut usize,
    ) -> Result<Option<u64>> {
        let start = *in_pos;
        while *in_pos < input.len() {
            let b = input[*in_pos];
            *in_pos += 1;
            buf[*have] = b;
            *have += 1;
            if *have > 1 && b == 0x00 {
                crc_hasher.update(&input[start..*in_pos]);
                *index_bytes += (*in_pos - start) as u64;
                return Err(LzmaError::CorruptData("non-minimal XZ VLI trailing zero"));
            }
            if (b & 0x80) == 0 {
                crc_hasher.update(&input[start..*in_pos]);
                *index_bytes += (*in_pos - start) as u64;
                let mut val = 0u64;
                for (i, &byte) in buf[..*have].iter().enumerate() {
                    val |= u64::from(byte & 0x7F) << (i * 7);
                }
                *have = 0;
                return Ok(Some(val));
            }
            if *have == 9 {
                crc_hasher.update(&input[start..*in_pos]);
                *index_bytes += (*in_pos - start) as u64;
                return Err(LzmaError::CorruptData("XZ VLI exceeds 9 bytes"));
            }
        }
        if *in_pos > start {
            crc_hasher.update(&input[start..*in_pos]);
            *index_bytes += (*in_pos - start) as u64;
        }
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    fn fail_err(&mut self, e: LzmaError) -> LzmaError {
        self.state = XzDecState::Failed;
        e
    }

    /// Incrementally decode XZ stream bytes from `input` into `output`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn decompress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        if matches!(self.state, XzDecState::Failed) {
            return Err(LzmaError::CorruptData("XZ decoder is in failed state"));
        }
        if !output.is_empty()
            && self.deltas.is_empty()
            && let XzDecState::BlockData {
                header,
                comp_bytes,
                uncomp_bytes,
            } = &mut self.state
            && header
                .uncompressed_size
                .is_none_or(|eu| uncomp_bytes.saturating_add(output.len() as u64) <= eu)
            && let Some(lzma2) = self.lzma2.as_mut()
            && let Some(step) = lzma2.try_drain_pending_fast(output).or_else(|| {
                if header.compressed_size.is_none() && header.uncompressed_size.is_none() {
                    lzma2.try_decompress_uncomp_fast(input, output)
                } else {
                    None
                }
            })
        {
            *comp_bytes += step.consumed as u64;
            *uncomp_bytes += step.produced as u64;
            self.total_out += step.produced;
            if !self.options.ignore_check
                && !matches!(self.check_hasher, CheckHasher::None)
                && step.produced > 0
            {
                self.check_hasher.update(&output[..step.produced]);
            }
            return Ok(step);
        }
        self.decompress_slow(input, output, action)
    }

    #[inline(never)]
    fn decompress_slow(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
    ) -> Result<StepResult> {
        if !output.is_empty()
            && self.deltas.is_empty()
            && let XzDecState::BlockData {
                header,
                comp_bytes,
                uncomp_bytes,
            } = &mut self.state
            && let Some(lzma2) = self.lzma2.as_mut()
        {
            let max_in = if let Some(expected_comp) = header.compressed_size {
                let rem = expected_comp.saturating_sub(*comp_bytes);
                input.len().min(usize::try_from(rem).unwrap_or(usize::MAX))
            } else {
                input.len()
            };
            let step = match lzma2.decompress(&input[..max_in], output, action) {
                Ok(step) => step,
                Err(e) => {
                    let e = self.map_block_data_err(e);
                    return Err(self.fail_err(e));
                }
            };
            *comp_bytes += step.consumed as u64;
            if step.produced > 0 {
                *uncomp_bytes += step.produced as u64;
                self.total_out += step.produced;
                if let XzDecState::BlockData {
                    header,
                    uncomp_bytes,
                    ..
                } = &self.state
                    && let Some(expected_uncomp) = header.uncompressed_size
                    && *uncomp_bytes > expected_uncomp
                {
                    return Err(self.fail_err(LzmaError::CorruptData(
                        "XZ block uncompressed_size exceeded",
                    )));
                }
                if !self.options.ignore_check && !matches!(self.check_hasher, CheckHasher::None) {
                    self.check_hasher.update(&output[..step.produced]);
                }
            }
            if step.status == StreamStatus::Continue {
                if step.produced >= output.len() {
                    return Ok(step);
                }
                if step.consumed >= input.len() {
                    let comp_exhausted = if let XzDecState::BlockData {
                        header, comp_bytes, ..
                    } = &self.state
                    {
                        header
                            .compressed_size
                            .is_some_and(|expected| *comp_bytes >= expected)
                    } else {
                        false
                    };
                    if step.consumed > 0 || step.produced > 0 || !comp_exhausted {
                        return Ok(step);
                    }
                }
            }
            return self.finish_block_data_step(input, output, action, step);
        }
        match self.decompress_inner(input, output, action, 0, 0) {
            Ok(step) => Ok(step),
            Err(e) => Err(self.fail_err(e)),
        }
    }

    #[cold]
    #[inline(never)]
    fn map_output_limit_err(
        max_output_size: Option<usize>,
        total_out: usize,
        header: &BlockHeader,
        block_uncomp_bytes: u64,
    ) -> LzmaError {
        let block_start_out =
            total_out.saturating_sub(usize::try_from(block_uncomp_bytes).unwrap_or(usize::MAX));
        let decl_tighter = header.uncompressed_size.is_some_and(|u| {
            max_output_size
                .map(|m| m.saturating_sub(block_start_out))
                .is_none_or(|rem| u < rem as u64)
        });
        if decl_tighter {
            return LzmaError::CorruptData("XZ block uncompressed_size exceeded");
        }
        LzmaError::OutputLimitExceeded {
            max: max_output_size.expect("OutputLimitExceeded implies max_output_size"),
        }
    }

    #[cold]
    #[inline(never)]
    fn map_block_data_err(&self, err: LzmaError) -> LzmaError {
        if matches!(err, LzmaError::OutputLimitExceeded { .. })
            && let XzDecState::BlockData {
                header,
                uncomp_bytes,
                ..
            } = &self.state
        {
            return Self::map_output_limit_err(
                self.options.max_output_size,
                self.total_out,
                header,
                *uncomp_bytes,
            );
        }
        err
    }

    #[cold]
    #[inline(never)]
    fn finish_block_data_step(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
        step: StepResult,
    ) -> Result<StepResult> {
        if let XzDecState::BlockData {
            header,
            comp_bytes,
            uncomp_bytes,
        } = &self.state
            && step.status == StreamStatus::StreamEnd
        {
            if let Some(expected_comp) = header.compressed_size
                && *comp_bytes != expected_comp
            {
                return Err(
                    self.fail_err(LzmaError::CorruptData("XZ block compressed_size mismatch"))
                );
            }
            if let Some(expected_uncomp) = header.uncompressed_size
                && *uncomp_bytes != expected_uncomp
            {
                return Err(self.fail_err(LzmaError::CorruptData(
                    "XZ block uncompressed_size mismatch",
                )));
            }
            let check_len = CHECK_SIZES[usize::from(self.stream_check_id)];
            let unpadded_size = (header.header_size as u64) + *comp_bytes + (check_len as u64);
            let pad_rem = ((4 - (*comp_bytes % 4)) % 4) as usize;
            let final_uncomp = *uncomp_bytes;
            self.lzma2 = None;
            self.deltas.clear();
            self.state = XzDecState::BlockPadding {
                unpadded_size,
                uncomp_bytes: final_uncomp,
                pad_rem,
            };
        }
        match self.decompress_inner(input, output, action, step.consumed, step.produced) {
            Ok(s) => Ok(s),
            Err(e) => Err(self.fail_err(e)),
        }
    }

    #[inline(never)]
    fn decompress_inner(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        action: StreamAction,
        mut in_pos: usize,
        mut out_pos: usize,
    ) -> Result<StepResult> {
        loop {
            if let XzDecState::BlockData {
                header,
                comp_bytes,
                uncomp_bytes,
            } = &mut self.state
            {
                if out_pos >= output.len() {
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::Continue,
                    });
                }
                let max_in = if let Some(expected_comp) = header.compressed_size {
                    let rem = expected_comp.saturating_sub(*comp_bytes);
                    (input.len() - in_pos).min(usize::try_from(rem).unwrap_or(usize::MAX))
                } else {
                    input.len() - in_pos
                };
                let lzma2 = self.lzma2.as_mut().expect("lzma2 initialized");
                let step = match lzma2.decompress(
                    &input[in_pos..in_pos + max_in],
                    &mut output[out_pos..],
                    action,
                ) {
                    Ok(s) => s,
                    Err(LzmaError::OutputLimitExceeded { .. }) => {
                        return Err(Self::map_output_limit_err(
                            self.options.max_output_size,
                            self.total_out,
                            header,
                            *uncomp_bytes,
                        ));
                    }
                    Err(e) => return Err(e),
                };
                in_pos += step.consumed;
                *comp_bytes += step.consumed as u64;
                if step.produced > 0 {
                    let out_slice = &mut output[out_pos..out_pos + step.produced];
                    for d in self.deltas.iter_mut().rev() {
                        d.decode_in_place(out_slice);
                    }
                    if !self.options.ignore_check {
                        self.check_hasher.update(out_slice);
                    }
                    out_pos += step.produced;
                    *uncomp_bytes += step.produced as u64;
                    self.total_out += step.produced;
                    if let Some(expected_uncomp) = header.uncompressed_size
                        && *uncomp_bytes > expected_uncomp
                    {
                        return Err(LzmaError::CorruptData(
                            "XZ block uncompressed_size exceeded",
                        ));
                    }
                }
                if step.status == StreamStatus::StreamEnd {
                    if let Some(expected_comp) = header.compressed_size
                        && *comp_bytes != expected_comp
                    {
                        return Err(LzmaError::CorruptData("XZ block compressed_size mismatch"));
                    }
                    if let Some(expected_uncomp) = header.uncompressed_size
                        && *uncomp_bytes != expected_uncomp
                    {
                        return Err(LzmaError::CorruptData(
                            "XZ block uncompressed_size mismatch",
                        ));
                    }
                    let check_len = CHECK_SIZES[usize::from(self.stream_check_id)];
                    let unpadded_size =
                        (header.header_size as u64) + *comp_bytes + (check_len as u64);
                    let pad_rem = ((4 - (*comp_bytes % 4)) % 4) as usize;
                    let final_uncomp = *uncomp_bytes;
                    self.lzma2 = None;
                    self.deltas.clear();
                    self.state = XzDecState::BlockPadding {
                        unpadded_size,
                        uncomp_bytes: final_uncomp,
                        pad_rem,
                    };
                } else {
                    if let Some(expected_comp) = header.compressed_size
                        && *comp_bytes >= expected_comp
                        && step.consumed == 0
                        && step.produced == 0
                    {
                        return Err(LzmaError::CorruptData(
                            "XZ block compressed_size exhausted before LZMA2 EOS",
                        ));
                    }
                    if out_pos >= output.len() || in_pos >= input.len() {
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                }
                continue;
            }
            let state = core::mem::replace(&mut self.state, XzDecState::Failed);
            match state {
                XzDecState::Failed | XzDecState::BlockData { .. } => {
                    unreachable!("handled above")
                }
                XzDecState::Done => {
                    self.state = XzDecState::Done;
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::StreamEnd,
                    });
                }
                XzDecState::StreamHeader { mut have, mut buf } => {
                    let take = (12 - have).min(input.len() - in_pos);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < 12 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::StreamHeader { have, buf };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    let check_id = match decode_stream_header(&buf) {
                        Ok(id) => id,
                        Err(LzmaError::InvalidMagic) if !self.first_stream => {
                            return Err(LzmaError::CorruptData(
                                "invalid magic in concatenated XZ stream",
                            ));
                        }
                        Err(e) => return Err(e),
                    };
                    if !matches!(check_id, 0x00 | 0x01 | 0x04 | 0x0A)
                        && !self.options.allow_unsupported_check
                    {
                        return Err(LzmaError::UnsupportedCheck(check_id));
                    }
                    self.stream_check_id = check_id;
                    self.records.clear();
                    self.state = XzDecState::BlockOrIndexStart;
                }
                XzDecState::BlockOrIndexStart => {
                    if in_pos >= input.len() {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::BlockOrIndexStart;
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    let first = input[in_pos];
                    in_pos += 1;
                    if first == 0x00 {
                        let mut crc_hasher = Crc32Hasher::new();
                        crc_hasher.update(&[0x00]);
                        self.state = XzDecState::IndexNumRecords {
                            buf: [0; 9],
                            have: 0,
                            crc_hasher,
                            index_bytes: 1,
                        };
                    } else {
                        let total = (usize::from(first) + 1) * 4;
                        let mut buf = Vec::with_capacity(total);
                        buf.push(first);
                        self.state = XzDecState::BlockHeader {
                            total,
                            have: 1,
                            buf,
                        };
                    }
                }
                XzDecState::BlockHeader {
                    total,
                    mut have,
                    mut buf,
                } => {
                    let take = (total - have).min(input.len() - in_pos);
                    buf.extend_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < total {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::BlockHeader { total, have, buf };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    let header = BlockHeader::decode_bytes(&buf)?;
                    let mut dict_size = 4096u32;
                    let mut deltas = Vec::new();
                    for f in &header.filters {
                        match *f {
                            FilterConfig::Delta { distance } => {
                                deltas.push(DeltaDecoder::new(distance));
                            }
                            FilterConfig::Lzma2 { dict_size: d } => dict_size = d,
                        }
                    }
                    let remaining_out = self
                        .options
                        .max_output_size
                        .map(|m| m.saturating_sub(self.total_out));
                    if let (Some(max), Some(rem), Some(decl)) = (
                        self.options.max_output_size,
                        remaining_out,
                        header.uncompressed_size,
                    ) && decl > rem as u64
                    {
                        return Err(LzmaError::OutputLimitExceeded { max });
                    }
                    let decl_cap = header
                        .uncompressed_size
                        .map(|u| usize::try_from(u).unwrap_or(usize::MAX));
                    let inner_max_out = match (remaining_out, decl_cap) {
                        (Some(r), Some(d)) => Some(r.min(d)),
                        (Some(r), None) => Some(r),
                        (None, Some(d)) => Some(d),
                        (None, None) => None,
                    };
                    let dec = Lzma2Decoder::with_options(
                        dict_size,
                        Lzma2DecodeOptions {
                            max_dict_size: self.options.max_dict_size,
                            max_output_size: inner_max_out,
                        },
                    )?;
                    self.lzma2 = Some(dec);
                    self.deltas = deltas;
                    self.check_hasher = CheckHasher::for_check_id(self.stream_check_id);
                    self.state = XzDecState::BlockData {
                        header,
                        comp_bytes: 0,
                        uncomp_bytes: 0,
                    };
                }
                XzDecState::BlockPadding {
                    unpadded_size,
                    uncomp_bytes,
                    mut pad_rem,
                } => {
                    while pad_rem > 0 && in_pos < input.len() {
                        if input[in_pos] != 0x00 {
                            return Err(LzmaError::CorruptData("non-zero XZ block padding byte"));
                        }
                        in_pos += 1;
                        pad_rem -= 1;
                    }
                    if pad_rem > 0 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::BlockPadding {
                            unpadded_size,
                            uncomp_bytes,
                            pad_rem,
                        };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    let check_len = CHECK_SIZES[usize::from(self.stream_check_id)];
                    self.state = XzDecState::BlockCheck {
                        unpadded_size,
                        uncomp_bytes,
                        check_len,
                        have: 0,
                        buf: [0; 64],
                    };
                }
                XzDecState::BlockCheck {
                    unpadded_size,
                    uncomp_bytes,
                    check_len,
                    mut have,
                    mut buf,
                } => {
                    if have < check_len {
                        let take = (check_len - have).min(input.len() - in_pos);
                        buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                        in_pos += take;
                        have += take;
                        if have < check_len {
                            if action == StreamAction::Finish {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            self.state = XzDecState::BlockCheck {
                                unpadded_size,
                                uncomp_bytes,
                                check_len,
                                have,
                                buf,
                            };
                            return Ok(StepResult {
                                consumed: in_pos,
                                produced: out_pos,
                                status: StreamStatus::Continue,
                            });
                        }
                    }
                    self.verify_check(check_len, &buf)?;
                    self.records.push(IndexRecord {
                        unpadded_size,
                        uncompressed_size: uncomp_bytes,
                    });
                    self.state = XzDecState::BlockOrIndexStart;
                }
                XzDecState::IndexNumRecords {
                    mut buf,
                    mut have,
                    mut crc_hasher,
                    mut index_bytes,
                } => {
                    if let Some(count) = Self::step_vli_hash(
                        &mut buf,
                        &mut have,
                        &mut crc_hasher,
                        &mut index_bytes,
                        input,
                        &mut in_pos,
                    )? {
                        if count != self.records.len() as u64 {
                            return Err(LzmaError::CorruptData(
                                "XZ index record count does not match decoded block count",
                            ));
                        }
                        if count == 0 {
                            self.state = XzDecState::IndexPadding {
                                index_len_no_crc: index_bytes,
                                crc_hasher,
                            };
                        } else {
                            self.state = XzDecState::IndexRecord {
                                remaining: count,
                                rec_idx: 0,
                                reading_uncomp: false,
                                unpadded: 0,
                                buf: [0; 9],
                                have: 0,
                                crc_hasher,
                                index_bytes,
                            };
                        }
                    } else {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::IndexNumRecords {
                            buf,
                            have,
                            crc_hasher,
                            index_bytes,
                        };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                }
                XzDecState::IndexRecord {
                    mut remaining,
                    mut rec_idx,
                    mut reading_uncomp,
                    mut unpadded,
                    mut buf,
                    mut have,
                    mut crc_hasher,
                    mut index_bytes,
                } => {
                    while remaining > 0 {
                        let Some(val) = Self::step_vli_hash(
                            &mut buf,
                            &mut have,
                            &mut crc_hasher,
                            &mut index_bytes,
                            input,
                            &mut in_pos,
                        )?
                        else {
                            if action == StreamAction::Finish {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            self.state = XzDecState::IndexRecord {
                                remaining,
                                rec_idx,
                                reading_uncomp,
                                unpadded,
                                buf,
                                have,
                                crc_hasher,
                                index_bytes,
                            };
                            return Ok(StepResult {
                                consumed: in_pos,
                                produced: out_pos,
                                status: StreamStatus::Continue,
                            });
                        };
                        if reading_uncomp {
                            let expected = self.records[rec_idx];
                            if unpadded != expected.unpadded_size
                                || val != expected.uncompressed_size
                            {
                                return Err(LzmaError::CorruptData(
                                    "XZ index record does not match block sizes",
                                ));
                            }
                            rec_idx += 1;
                            remaining -= 1;
                            reading_uncomp = false;
                        } else {
                            if val < 5 {
                                return Err(LzmaError::CorruptData("XZ index unpadded_size < 5"));
                            }
                            unpadded = val;
                            reading_uncomp = true;
                        }
                    }
                    self.state = XzDecState::IndexPadding {
                        index_len_no_crc: index_bytes,
                        crc_hasher,
                    };
                }
                XzDecState::IndexPadding {
                    mut index_len_no_crc,
                    mut crc_hasher,
                } => {
                    while !(index_len_no_crc + 4).is_multiple_of(4) {
                        if in_pos >= input.len() {
                            if action == StreamAction::Finish {
                                return Err(LzmaError::UnexpectedEof);
                            }
                            self.state = XzDecState::IndexPadding {
                                index_len_no_crc,
                                crc_hasher,
                            };
                            return Ok(StepResult {
                                consumed: in_pos,
                                produced: out_pos,
                                status: StreamStatus::Continue,
                            });
                        }
                        if input[in_pos] != 0x00 {
                            return Err(LzmaError::CorruptData("non-zero XZ index padding byte"));
                        }
                        in_pos += 1;
                        crc_hasher.update(&[0x00]);
                        index_len_no_crc += 1;
                    }
                    self.state = XzDecState::IndexCrc {
                        total_index_len: index_len_no_crc + 4,
                        expected_crc: crc_hasher.finalize(),
                        have: 0,
                        buf: [0; 4],
                    };
                }
                XzDecState::IndexCrc {
                    total_index_len,
                    expected_crc,
                    mut have,
                    mut buf,
                } => {
                    let take = (4 - have).min(input.len() - in_pos);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < 4 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::IndexCrc {
                            total_index_len,
                            expected_crc,
                            have,
                            buf,
                        };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    if u32::from_le_bytes(buf) != expected_crc {
                        return Err(LzmaError::ChecksumMismatch);
                    }
                    self.state = XzDecState::StreamFooter {
                        expected_index_len: total_index_len,
                        have: 0,
                        buf: [0; 12],
                    };
                }
                XzDecState::StreamFooter {
                    expected_index_len,
                    mut have,
                    mut buf,
                } => {
                    let take = (12 - have).min(input.len() - in_pos);
                    buf[have..have + take].copy_from_slice(&input[in_pos..in_pos + take]);
                    in_pos += take;
                    have += take;
                    if have < 12 {
                        if action == StreamAction::Finish {
                            return Err(LzmaError::UnexpectedEof);
                        }
                        self.state = XzDecState::StreamFooter {
                            expected_index_len,
                            have,
                            buf,
                        };
                        return Ok(StepResult {
                            consumed: in_pos,
                            produced: out_pos,
                            status: StreamStatus::Continue,
                        });
                    }
                    let (ftr_check, bw_size) = decode_stream_footer(&buf)?;
                    if ftr_check != self.stream_check_id {
                        return Err(LzmaError::CorruptData(
                            "XZ stream footer flags do not match header",
                        ));
                    }
                    if bw_size != expected_index_len {
                        return Err(LzmaError::CorruptData(
                            "XZ stream footer backward_size does not match index size",
                        ));
                    }
                    self.first_stream = false;
                    if self.options.concatenated {
                        self.state = XzDecState::StreamPadding { zero_count: 0 };
                    } else {
                        self.state = XzDecState::Done;
                    }
                }
                XzDecState::StreamPadding { mut zero_count } => {
                    while in_pos < input.len() && input[in_pos] == 0x00 {
                        zero_count += 1;
                        in_pos += 1;
                    }
                    if in_pos < input.len() {
                        if !zero_count.is_multiple_of(4) {
                            return Err(LzmaError::CorruptData(
                                "XZ stream padding is not a multiple of 4 bytes",
                            ));
                        }
                        self.state = XzDecState::StreamHeader {
                            have: 0,
                            buf: [0; 12],
                        };
                        continue;
                    }
                    if action == StreamAction::Finish {
                        if !zero_count.is_multiple_of(4) {
                            return Err(LzmaError::CorruptData(
                                "trailing XZ stream padding is not a multiple of 4 bytes",
                            ));
                        }
                        self.state = XzDecState::Done;
                        continue;
                    }
                    self.state = XzDecState::StreamPadding { zero_count };
                    return Ok(StepResult {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::Continue,
                    });
                }
            }
        }
    }
}

/// Compress `data` into an XZ v1.0.4 container with the given `options`.
pub fn compress_with_options(data: &[u8], options: &XzEncodeOptions) -> Result<Vec<u8>> {
    options.validate()?;
    let mut effective = *options;
    if !data.is_empty() && (data.len() as u64) < u64::from(effective.lzma.dict_size) {
        let clamped_prop = encode_dict_size_prop(data.len().max(4096) as u32);
        let decoded = decode_dict_size_prop(clamped_prop).expect("clamped dict prop valid");
        effective.lzma.dict_size = decoded.min(effective.lzma.dict_size);
    }
    let mut enc = XzEncoder::with_options(effective).expect("validated xz encode options");
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    let mut in_pos = 0usize;
    let mut scratch = vec![0u8; 64 * 1024];
    loop {
        let step = enc
            .compress(&data[in_pos..], &mut scratch, StreamAction::Finish)
            .expect("xz compression cannot fail after validation");
        in_pos += step.consumed;
        out.extend_from_slice(&scratch[..step.produced]);
        if step.status == StreamStatus::StreamEnd {
            return Ok(out);
        }
    }
}

fn try_decompress_single_block_direct(
    data: &[u8],
    options: &XzDecodeOptions,
) -> Result<Option<Vec<u8>>> {
    if data.len() < STREAM_HEADER_SIZE * 2 + 2 {
        return Ok(None);
    }
    let hdr_arr: &[u8; STREAM_HEADER_SIZE] = data[..STREAM_HEADER_SIZE]
        .try_into()
        .expect("len >= 26 verified");
    let check_id = decode_stream_header(hdr_arr)?;
    if !matches!(check_id, 0x00 | 0x01 | 0x04 | 0x0A) && !options.allow_unsupported_check {
        return Err(LzmaError::UnsupportedCheck(check_id));
    }
    let first = data[STREAM_HEADER_SIZE];
    if first == 0x00 {
        return Ok(None);
    }
    let hdr_size = (usize::from(first) + 1) * 4;
    let body_start = STREAM_HEADER_SIZE + hdr_size;
    if body_start > data.len() {
        return Ok(None);
    }
    let header = BlockHeader::decode_bytes(&data[STREAM_HEADER_SIZE..body_start])?;
    if header.filters.len() != 1 {
        return Ok(None);
    }
    let FilterConfig::Lzma2 { dict_size } = header.filters[0] else {
        return Ok(None);
    };
    if let (Some(max), Some(decl)) = (options.max_output_size, header.uncompressed_size)
        && decl > max as u64
    {
        return Err(LzmaError::OutputLimitExceeded { max });
    }
    let max_in = if let Some(expected_comp) = header.compressed_size {
        let cs = usize::try_from(expected_comp).unwrap_or(usize::MAX);
        (data.len() - body_start).min(cs)
    } else {
        data.len() - body_start
    };
    let cap_limit = options.max_output_size.unwrap_or(usize::MAX);
    let bounded_cap = data
        .len()
        .saturating_mul(32)
        .clamp(4096, 4 * 1024 * 1024)
        .min(cap_limit);
    let first_chunk_uncomp = data.get(body_start).copied() <= Some(0x02);
    let init_cap = if let Some(decl) = header.uncompressed_size {
        usize::try_from(decl).unwrap_or(usize::MAX).min(bounded_cap)
    } else if first_chunk_uncomp {
        max_in
            .saturating_add(4096)
            .clamp(4096, 4 * 1024 * 1024)
            .min(cap_limit)
    } else if max_in < 4096 {
        max_in.saturating_mul(16).max(4096).min(cap_limit)
    } else {
        max_in
            .saturating_mul(16)
            .saturating_add(65536)
            .min(4 * 1024 * 1024)
            .min(cap_limit)
    };
    let decl_cap = header
        .uncompressed_size
        .map(|u| usize::try_from(u).unwrap_or(usize::MAX));
    let inner_max_out = match (options.max_output_size, decl_cap) {
        (Some(r), Some(d)) => Some(r.min(d)),
        (Some(r), None) => Some(r),
        (None, Some(d)) => Some(d),
        (None, None) => None,
    };
    let (comp_used, out) = match crate::lzma2::with_cached_direct_decoder(
        dict_size,
        init_cap,
        !first_chunk_uncomp,
        Lzma2DecodeOptions {
            max_dict_size: options.max_dict_size,
            max_output_size: inner_max_out,
        },
        |dec| {
            let comp_used = dec.decode_direct_slice(&data[body_start..body_start + max_in])?;
            let out = dec.take_direct_output();
            Ok((comp_used, out))
        },
    ) {
        Ok(res) => res,
        Err(LzmaError::OutputLimitExceeded { .. }) => {
            let decl_tighter =
                decl_cap.is_some_and(|d| options.max_output_size.is_none_or(|r| d < r));
            if decl_tighter {
                return Err(LzmaError::CorruptData(
                    "XZ block uncompressed_size exceeded",
                ));
            }
            return Err(LzmaError::OutputLimitExceeded {
                max: options
                    .max_output_size
                    .expect("OutputLimitExceeded implies max_output_size"),
            });
        }
        Err(e) => return Err(e),
    };
    let comp_bytes = comp_used as u64;
    let uncomp_bytes = out.len() as u64;
    if let Some(expected_comp) = header.compressed_size
        && comp_bytes != expected_comp
    {
        return Err(LzmaError::CorruptData("XZ block compressed_size mismatch"));
    }
    if let Some(expected_uncomp) = header.uncompressed_size
        && uncomp_bytes != expected_uncomp
    {
        return Err(LzmaError::CorruptData(
            "XZ block uncompressed_size mismatch",
        ));
    }
    let mut pos = body_start + comp_used;
    let pad_rem = ((4 - (comp_bytes % 4)) % 4) as usize;
    if data.len() - pos < pad_rem {
        return Err(LzmaError::UnexpectedEof);
    }
    for &b in &data[pos..pos + pad_rem] {
        if b != 0x00 {
            return Err(LzmaError::CorruptData("non-zero XZ block padding byte"));
        }
    }
    pos += pad_rem;
    let check_len = CHECK_SIZES[usize::from(check_id)];
    if data.len() - pos < check_len {
        return Err(LzmaError::UnexpectedEof);
    }
    if !options.ignore_check && matches!(check_id, 0x01 | 0x04 | 0x0A) {
        let mut hasher = CheckHasher::for_check_id(check_id);
        hasher.update(&out);
        let mut computed = Vec::with_capacity(check_len);
        hasher.finalize_bytes(&mut computed);
        if computed.as_slice() != &data[pos..pos + check_len] {
            return Err(LzmaError::ChecksumMismatch);
        }
    }
    pos += check_len;
    if pos >= data.len() {
        return Err(LzmaError::UnexpectedEof);
    }
    if data[pos] != 0x00 {
        return Ok(None);
    }
    let idx_start = pos;
    pos += 1;
    let count = match decode_vli(&data[pos..])? {
        VliDecode::Value(v, n) => {
            pos += n;
            v
        }
        VliDecode::Incomplete => return Err(LzmaError::UnexpectedEof),
    };
    if count != 1 {
        return Err(LzmaError::CorruptData(
            "XZ index record count does not match decoded block count",
        ));
    }
    let unpadded = match decode_vli(&data[pos..])? {
        VliDecode::Value(v, n) => {
            pos += n;
            v
        }
        VliDecode::Incomplete => return Err(LzmaError::UnexpectedEof),
    };
    if unpadded < 5 {
        return Err(LzmaError::CorruptData("XZ index unpadded_size < 5"));
    }
    let rec_uncomp = match decode_vli(&data[pos..])? {
        VliDecode::Value(v, n) => {
            pos += n;
            v
        }
        VliDecode::Incomplete => return Err(LzmaError::UnexpectedEof),
    };
    let expected_unpadded = (header.header_size as u64) + comp_bytes + (check_len as u64);
    if unpadded != expected_unpadded || rec_uncomp != uncomp_bytes {
        return Err(LzmaError::CorruptData(
            "XZ index record does not match block sizes",
        ));
    }
    while !((pos - idx_start) + 4).is_multiple_of(4) {
        if pos >= data.len() {
            return Err(LzmaError::UnexpectedEof);
        }
        if data[pos] != 0x00 {
            return Err(LzmaError::CorruptData("non-zero XZ index padding byte"));
        }
        pos += 1;
    }
    if data.len() - pos < 4 {
        return Err(LzmaError::UnexpectedEof);
    }
    let expected_crc = crc32_ieee(0, &data[idx_start..pos]);
    let stored_crc = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    if stored_crc != expected_crc {
        return Err(LzmaError::ChecksumMismatch);
    }
    pos += 4;
    let total_index_len = (pos - idx_start) as u64;
    if data.len() - pos < STREAM_HEADER_SIZE {
        return Err(LzmaError::UnexpectedEof);
    }
    let ftr: &[u8; STREAM_HEADER_SIZE] = data[pos..pos + STREAM_HEADER_SIZE]
        .try_into()
        .expect("STREAM_HEADER_SIZE bytes verified above");
    let (ftr_check, bw_size) = decode_stream_footer(ftr)?;
    if ftr_check != check_id {
        return Err(LzmaError::CorruptData(
            "XZ stream footer flags do not match header",
        ));
    }
    if bw_size != total_index_len {
        return Err(LzmaError::CorruptData(
            "XZ stream footer backward_size does not match index size",
        ));
    }
    pos += STREAM_HEADER_SIZE;
    if pos == data.len() || !options.concatenated {
        return Ok(Some(out));
    }
    let rem = &data[pos..];
    if rem.iter().all(|&b| b == 0x00) && rem.len().is_multiple_of(4) {
        return Ok(Some(out));
    }
    Ok(None)
}

/// Decompress XZ container bytes `data` into a `Vec<u8>` obeying safety limits in `options`.
pub fn decompress_with_options(data: &[u8], options: &XzDecodeOptions) -> Result<Vec<u8>> {
    if let Some(out) = try_decompress_single_block_direct(data, options)? {
        return Ok(out);
    }
    let mut dec = XzDecoder::with_options(*options);
    let cap_limit = options.max_output_size.unwrap_or(usize::MAX);
    let init_cap = if data.len() < 4096 {
        data.len().saturating_mul(4).max(4096)
    } else {
        data.len().saturating_mul(3).saturating_add(65536)
    }
    .min(8 * 1024 * 1024)
    .min(cap_limit);
    let mut chunks: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut cur = vec![0u8; init_cap];
    let mut cur_len = 0usize;
    let mut total_len = 0usize;
    let mut in_pos = 0usize;
    loop {
        if cur_len == cur.len() {
            if total_len >= cap_limit {
                let mut probe = [0u8; 64];
                let step = dec.decompress(&data[in_pos..], &mut probe, StreamAction::Finish)?;
                in_pos += step.consumed;
                if step.produced > 0 {
                    return Err(LzmaError::OutputLimitExceeded { max: cap_limit });
                }
                if step.status == StreamStatus::StreamEnd {
                    break;
                }
                continue;
            }
            let next_cap = cur
                .len()
                .saturating_mul(4)
                .clamp(64 * 1024, 4 * 1024 * 1024)
                .min(cap_limit - total_len);
            let old = core::mem::replace(&mut cur, vec![0u8; next_cap]);
            if cur_len > 0 {
                chunks.push((old, cur_len));
            }
            cur_len = 0;
        }
        let step = dec.decompress(&data[in_pos..], &mut cur[cur_len..], StreamAction::Finish)?;
        in_pos += step.consumed;
        cur_len += step.produced;
        total_len += step.produced;
        if step.status == StreamStatus::StreamEnd {
            break;
        }
    }
    if chunks.is_empty() {
        cur.truncate(cur_len);
        Ok(cur)
    } else {
        let mut out = Vec::with_capacity(total_len);
        for (c, len) in chunks {
            out.extend_from_slice(&c[..len]);
        }
        out.extend_from_slice(&cur[..cur_len]);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_hasher_none_nonzero() {
        CheckHasher::for_check_id(0).update_nonzero(&[]);
    }

    #[test]
    fn test_coverage_xz_header_and_error_edges() {
        // 1. Hand-crafted single-block header with Delta-only filter + CRC32.
        let hdr = encode_stream_header(CheckType::None);
        let mut bh_raw = [0u8; 12];
        bh_raw[0] = 0x02; // 12-byte block header
        bh_raw[1] = 0x00; // flags: 1 filter, no sizes
        bh_raw[2] = 0x03; // Delta filter ID
        bh_raw[3] = 0x01; // props size 1
        bh_raw[4] = 0x00; // delta dist 1
        let bh_crc = crc32_ieee(0, &bh_raw[..8]).to_le_bytes();
        bh_raw[8..12].copy_from_slice(&bh_crc);
        let mut xz_delta_only = hdr.to_vec();
        xz_delta_only.extend_from_slice(&bh_raw);
        xz_delta_only.extend_from_slice(&[0x00; 16]);
        assert!(decompress_with_options(&xz_delta_only, &XzDecodeOptions::default()).is_err());

        // 2. Streaming XzDecoder uncompressed_size exceeded in decompress_slow AND decompress_inner,
        // plus BlockData transition out to BlockPadding inside decompress_slow.
        let payload = vec![b'X'; 64];
        let lzma2_payload =
            crate::lzma2::encode_to_vec(&payload, crate::LzmaOptions::from_preset(0).unwrap())
                .unwrap();
        let bh_small = BlockHeader {
            header_size: 12,
            compressed_size: Some(lzma2_payload.len() as u64),
            uncompressed_size: Some(8),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        let mut xz_small = hdr.to_vec();
        xz_small.extend_from_slice(&bh_small);
        xz_small.extend_from_slice(&lzma2_payload);

        // One-shot into small-header streaming decoder hits decompress_inner uncompressed_size exceeded.
        let mut xd_inner = XzDecoder::new();
        let mut out_big = [0u8; 128];
        assert_eq!(
            xd_inner.decompress(&xz_small, &mut out_big, StreamAction::Finish),
            Err(LzmaError::CorruptData(
                "XZ block uncompressed_size exceeded"
            ))
        );

        // Two-step streaming decoder hits BlockData -> decompress_slow uncompressed_size exceeded & !comp_exhausted.
        let mut xd_slow = XzDecoder::new();
        let split = hdr.len() + bh_small.len() + 1;
        let s1 = xd_slow
            .decompress(&xz_small[..split], &mut out_big, StreamAction::Run)
            .unwrap();
        assert_eq!(s1.status, StreamStatus::Continue);
        // Empty Run while inside BlockData with !comp_exhausted exercises decompress_slow edge.
        let s_empty = xd_slow
            .decompress(&[], &mut out_big, StreamAction::Run)
            .unwrap();
        assert_eq!(s_empty.status, StreamStatus::Continue);
        assert_eq!(
            xd_slow.decompress(&xz_small[split..], &mut out_big, StreamAction::Finish),
            Err(LzmaError::CorruptData(
                "XZ block uncompressed_size exceeded"
            ))
        );

        // Two-step valid streaming XZ where second Finish completes block inside decompress_slow -> BlockPadding.
        let valid_xz = compress_with_options(
            &payload,
            &XzEncodeOptions::from_preset(0, CheckType::None).unwrap(),
        )
        .unwrap();
        let mut xd_ok = XzDecoder::new();
        let mut out_ok = vec![0u8; 128];
        let st1 = xd_ok
            .decompress(&valid_xz[..28], &mut out_ok, StreamAction::Run)
            .unwrap();
        let mut total = st1.produced;
        let st2 = xd_ok
            .decompress(
                &valid_xz[st1.consumed..],
                &mut out_ok[total..],
                StreamAction::Finish,
            )
            .unwrap();
        total += st2.produced;
        assert_eq!(st2.status, StreamStatus::StreamEnd);
        assert_eq!(&out_ok[..total], &payload[..]);
    }
}
