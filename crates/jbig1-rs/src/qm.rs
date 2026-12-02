// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.82 Table 24 & Annex D QM-coder adaptive binary arithmetic encoder/decoder.

use crate::bih::marker;
use crate::error::{JbigError, Result};

/// One entry in the ITU-T T.82 Table 24 probability estimation state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmState {
    /// Less Probable Symbol probability interval size `LSZ` (`Qe`).
    pub lsz: u16,
    /// Next state index on LPS renormalization.
    pub nlps: u8,
    /// Next state index on MPS renormalization.
    pub nmps: u8,
    /// Whether MPS/LPS symbol sense toggles on LPS transition.
    pub switch: bool,
}

const fn s(lsz: u16, nlps: u8, nmps: u8, switch: bool) -> QmState {
    QmState {
        lsz,
        nlps,
        nmps,
        switch,
    }
}

/// All 113 probability estimation states of ITU-T Recommendation T.82 Table 24.
pub static TABLE24: [QmState; 113] = [
    // Chain 0: states 0..=13 (rapid initial startup)
    s(0x5a1d, 1, 1, true),    // 0
    s(0x2586, 14, 2, false),  // 1
    s(0x1114, 16, 3, false),  // 2
    s(0x080b, 18, 4, false),  // 3
    s(0x03d8, 20, 5, false),  // 4
    s(0x01da, 23, 6, false),  // 5
    s(0x00e5, 25, 7, false),  // 6
    s(0x006f, 28, 8, false),  // 7
    s(0x0036, 30, 9, false),  // 8
    s(0x001a, 33, 10, false), // 9
    s(0x000d, 35, 11, false), // 10
    s(0x0006, 9, 12, false),  // 11
    s(0x0003, 10, 13, false), // 12
    s(0x0001, 12, 13, false), // 13
    // Chain 1: states 14..=35
    s(0x5a7f, 15, 15, true),  // 14
    s(0x3f25, 36, 16, false), // 15
    s(0x2cf2, 38, 17, false), // 16
    s(0x207c, 39, 18, false), // 17
    s(0x17b9, 40, 19, false), // 18
    s(0x1182, 42, 20, false), // 19
    s(0x0cef, 43, 21, false), // 20
    s(0x09a1, 45, 22, false), // 21
    s(0x072f, 46, 23, false), // 22
    s(0x055c, 48, 24, false), // 23
    s(0x0406, 49, 25, false), // 24
    s(0x0303, 51, 26, false), // 25
    s(0x0240, 52, 27, false), // 26
    s(0x01b1, 54, 28, false), // 27
    s(0x0144, 56, 29, false), // 28
    s(0x00f5, 57, 30, false), // 29
    s(0x00b7, 59, 31, false), // 30
    s(0x008a, 60, 32, false), // 31
    s(0x0068, 62, 33, false), // 32
    s(0x004e, 63, 34, false), // 33
    s(0x003b, 32, 35, false), // 34
    s(0x002c, 33, 9, false),  // 35
    // Chain 2: states 36..=63
    s(0x5ae1, 37, 37, true),  // 36
    s(0x484c, 64, 38, false), // 37
    s(0x3a0d, 65, 39, false), // 38
    s(0x2ef1, 67, 40, false), // 39
    s(0x261f, 68, 41, false), // 40
    s(0x1f33, 69, 42, false), // 41
    s(0x19a8, 70, 43, false), // 42
    s(0x1518, 72, 44, false), // 43
    s(0x1177, 73, 45, false), // 44
    s(0x0e74, 74, 46, false), // 45
    s(0x0bfb, 75, 47, false), // 46
    s(0x09f8, 77, 48, false), // 47
    s(0x0861, 78, 49, false), // 48
    s(0x0706, 79, 50, false), // 49
    s(0x05cd, 48, 51, false), // 50
    s(0x04de, 50, 52, false), // 51
    s(0x040f, 50, 53, false), // 52
    s(0x0363, 51, 54, false), // 53
    s(0x02d4, 52, 55, false), // 54
    s(0x025c, 53, 56, false), // 55
    s(0x01f8, 54, 57, false), // 56
    s(0x01a4, 55, 58, false), // 57
    s(0x0160, 56, 59, false), // 58
    s(0x0125, 57, 60, false), // 59
    s(0x00f6, 58, 61, false), // 60
    s(0x00cb, 59, 62, false), // 61
    s(0x00ab, 61, 63, false), // 62
    s(0x008f, 61, 32, false), // 63
    // Chain 3: states 64..=80
    s(0x5b12, 65, 65, true),  // 64
    s(0x4d04, 80, 66, false), // 65
    s(0x412c, 81, 67, false), // 66
    s(0x37d8, 82, 68, false), // 67
    s(0x2fe8, 83, 69, false), // 68
    s(0x293c, 84, 70, false), // 69
    s(0x2379, 86, 71, false), // 70
    s(0x1edf, 87, 72, false), // 71
    s(0x1aa9, 87, 73, false), // 72
    s(0x174e, 72, 74, false), // 73
    s(0x1424, 72, 75, false), // 74
    s(0x119c, 74, 76, false), // 75
    s(0x0f6b, 74, 77, false), // 76
    s(0x0d51, 75, 78, false), // 77
    s(0x0bb6, 77, 79, false), // 78
    s(0x0a40, 77, 48, false), // 79
    s(0x5832, 80, 81, true),  // 80
    // Chain 4: states 81..=87
    s(0x4d1c, 88, 82, false), // 81
    s(0x438e, 89, 83, false), // 82
    s(0x3bdd, 90, 84, false), // 83
    s(0x34ee, 91, 85, false), // 84
    s(0x2eae, 92, 86, false), // 85
    s(0x299a, 93, 87, false), // 86
    s(0x2516, 86, 71, false), // 87
    // Chain 5: states 88..=94
    s(0x5570, 88, 89, true),  // 88
    s(0x4ca9, 95, 90, false), // 89
    s(0x44d9, 96, 91, false), // 90
    s(0x3e22, 97, 92, false), // 91
    s(0x3824, 99, 93, false), // 92
    s(0x32b4, 99, 94, false), // 93
    s(0x2e17, 93, 86, false), // 94
    // Chain 6: states 95..=99
    s(0x56a8, 95, 96, true),    // 95
    s(0x4f46, 101, 97, false),  // 96
    s(0x47e5, 102, 98, false),  // 97
    s(0x41cf, 103, 99, false),  // 98
    s(0x3c3d, 104, 100, false), // 99
    // Chain 7: states 100..=104
    s(0x375e, 99, 93, false),   // 100
    s(0x5231, 105, 102, false), // 101
    s(0x4c0f, 106, 103, false), // 102
    s(0x4639, 107, 104, false), // 103
    s(0x415e, 103, 99, false),  // 104
    // Chain 8: states 105..=107
    s(0x5627, 105, 106, true),  // 105
    s(0x50e7, 108, 107, false), // 106
    s(0x4b85, 109, 103, false), // 107
    // Chain 9: states 108..=112
    s(0x5597, 110, 109, false), // 108
    s(0x504f, 111, 107, false), // 109
    s(0x5a10, 110, 111, true),  // 110
    s(0x5522, 112, 109, false), // 111
    s(0x59eb, 112, 111, true),  // 112
];

/// Adaptive context probability state (`st` in `0..=112`, `mps` in `0..=1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Context {
    /// Current state index into [`TABLE24`].
    pub st: u8,
    /// Current More Probable Symbol (`0` or `1`).
    pub mps: u8,
}

impl Context {
    /// Reset this context to the initial ITU-T T.82 state `(st=0, mps=0)`.
    #[inline]
    pub fn reset(&mut self) {
        self.st = 0;
        self.mps = 0;
    }
}

/// ITU-T T.82 Annex D QM-coder encoder with `0xFF 0x00` byte stuffing and carry propagation.
#[derive(Debug, Clone)]
pub struct QmEncoder {
    a: u32,
    c: u32,
    ct: u8,
    sc: u32,
    buffer: u8,
    has_buffer: bool,
    out: Vec<u8>,
    max_bytes: Option<usize>,
    limit_exceeded: bool,
}

impl Default for QmEncoder {
    fn default() -> Self {
        Self::new()
    }
}

const FAST_TABLE24: [QmState; 128] = {
    let mut t = [TABLE24[112]; 128];
    let mut i = 0;
    while i < 113 {
        t[i] = TABLE24[i];
        i += 1;
    }
    t
};

impl QmEncoder {
    /// Create a fresh QM-coder encoder initialized per `INITENC`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            a: 0x1_0000,
            c: 0,
            ct: 11,
            sc: 0,
            buffer: 0,
            has_buffer: false,
            out: Vec::new(),
            max_bytes: None,
            limit_exceeded: false,
        }
    }

    /// Reset internal registers (`INITENC`) while preserving any accumulated output buffer.
    pub fn clear(&mut self) {
        self.a = 0x1_0000;
        self.c = 0;
        self.ct = 11;
        self.sc = 0;
        self.buffer = 0;
        self.has_buffer = false;
    }

    /// Configure an optional byte limit on emitted output bytes.
    pub fn set_max_bytes(&mut self, limit: Option<usize>) {
        self.max_bytes = limit;
    }

    /// Return whether emitted bytes hit the configured [`Self::set_max_bytes`] cap.
    #[must_use]
    pub const fn exceeded_limit(&self) -> bool {
        self.limit_exceeded
    }

    /// Borrow the mutable underlying output vector (e.g. for pre-pending headers).
    pub fn out_mut(&mut self) -> &mut Vec<u8> {
        &mut self.out
    }

    /// Reserve exact output buffer capacity for bounded stripe encoding.
    #[inline]
    pub(crate) fn reserve_exact(&mut self, additional: usize) {
        self.out.reserve_exact(additional);
    }

    /// Reserve output buffer capacity for stripe bytes.
    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.out.reserve(additional);
    }

    /// Append a slice of raw bytes into `out` and return it cleared.
    #[inline]
    pub(crate) fn take_bytes_into(&mut self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.out);
        self.out.clear();
    }

    /// Encode a single binary symbol `bit` (`0` or `1`) under `cx`.
    ///
    /// Safely clamps out-of-range caller-constructed `Context` fields instead of panicking.
    #[inline]
    pub fn encode_bit(&mut self, cx: &mut Context, bit: u8) {
        if cx.st >= 113 {
            cx.st = 112;
        }
        cx.mps &= 1;
        self.encode_bit_fast(cx, bit & 1);
    }

    /// Fast internal encode helper assuming `cx.st < 113`, `cx.mps <= 1`, and `bit <= 1`.
    #[inline]
    pub(crate) fn encode_bit_fast(&mut self, cx: &mut Context, bit: u8) {
        let entry = FAST_TABLE24[usize::from(cx.st & 0x7F)];
        let lsz = u32::from(entry.lsz);
        self.a -= lsz;
        if bit == cx.mps {
            if self.a < 0x8000 {
                if self.a < lsz {
                    self.c += self.a;
                    self.a = lsz;
                }
                cx.st = entry.nmps;
                self.renorme();
            }
        } else {
            if self.a >= lsz {
                self.c += self.a;
                self.a = lsz;
            }
            if entry.switch {
                cx.mps ^= 1;
            }
            cx.st = entry.nlps;
            self.renorme();
        }
    }

    /// Fast batch path when 8 consecutive symbols match `cx.mps` without renormalization.
    #[inline]
    pub(crate) fn try_encode_8_mps_fast(&mut self, cx: Context) -> bool {
        let lsz = u32::from(FAST_TABLE24[usize::from(cx.st & 0x7F)].lsz);
        let dec = lsz << 3;
        if self.a >= 0x8000 + dec {
            self.a -= dec;
            true
        } else {
            false
        }
    }

    /// Flush remaining interval bits (`CLEARBITS` + `FINALWRITES`) and reset coder registers.
    pub fn flush(&mut self) {
        let temp = (self.a - 1 + self.c) & 0xFFFF_0000;
        if temp < self.c {
            self.c = temp + 0x8000;
        } else {
            self.c = temp;
        }
        self.c <<= u32::from(self.ct);
        if self.c & 0x0800_0000 != 0 {
            if self.has_buffer {
                self.emit_stuffed(self.buffer.wrapping_add(1));
            }
            while self.sc > 0 {
                self.push_byte(0x00);
                self.sc -= 1;
            }
        } else {
            if self.has_buffer {
                self.emit_stuffed(self.buffer);
            }
            while self.sc > 0 {
                self.emit_stuffed(marker::ESC);
                self.sc -= 1;
            }
        }
        let b1 = ((self.c >> 19) & 0xFF) as u8;
        let b2 = ((self.c >> 11) & 0xFF) as u8;
        if b1 != 0 || b2 != 0 {
            self.emit_stuffed(b1);
            if b2 != 0 {
                self.emit_stuffed(b2);
            }
        }
        self.clear();
    }

    /// Append a raw (unstuffed) marker segment to the encoded stream.
    pub fn push_raw_bytes(&mut self, bytes: &[u8]) {
        if self.ensure_cap_for_append(bytes.len()) {
            self.out.extend_from_slice(bytes);
        }
    }

    /// Consume the encoder and return the emitted byte stream.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.out
    }

    /// Borrow the currently emitted bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.out
    }

    #[inline]
    fn renorme(&mut self) {
        while self.a < 0x8000 {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
            }
        }
    }

    fn byte_out(&mut self) {
        let temp = self.c >> 19;
        match temp.cmp(&0xFF) {
            core::cmp::Ordering::Greater => {
                if self.has_buffer {
                    self.emit_stuffed(self.buffer.wrapping_add(1));
                }
                while self.sc > 0 {
                    self.push_byte(0x00);
                    self.sc -= 1;
                }
                self.buffer = (temp & 0xFF) as u8;
                self.has_buffer = true;
            }
            core::cmp::Ordering::Equal => {
                self.sc += 1;
            }
            core::cmp::Ordering::Less => {
                if self.has_buffer {
                    self.emit_stuffed(self.buffer);
                }
                while self.sc > 0 {
                    self.emit_stuffed(marker::ESC);
                    self.sc -= 1;
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.buffer = temp as u8;
                }
                self.has_buffer = true;
            }
        }
        self.c &= 0x0007_FFFF;
        self.ct = 8;
    }

    #[inline]
    fn ensure_cap_for_append(&mut self, add: usize) -> bool {
        if let Some(limit) = self.max_bytes {
            if add > limit || self.out.len() > limit - add {
                self.limit_exceeded = true;
                return false;
            }
            let new_len = self.out.len() + add;
            if new_len > self.out.capacity() {
                let target = self
                    .out
                    .capacity()
                    .saturating_mul(2)
                    .max(64)
                    .max(new_len)
                    .min(limit);
                self.out.reserve_exact(target - self.out.len());
            }
        }
        true
    }

    #[inline]
    fn push_byte(&mut self, byte: u8) {
        if self.ensure_cap_for_append(1) {
            self.out.push(byte);
        }
    }

    #[inline]
    fn emit_stuffed(&mut self, byte: u8) {
        self.push_byte(byte);
        if byte == marker::ESC {
            self.push_byte(marker::STUFF);
        }
    }
}

/// Byte source abstraction for [`QmDecoder`] supplying unstuffed `SCD` bytes and handling markers.
pub trait ByteSource {
    /// Return the next unstuffed `SCD` byte (`0x00` once stripe terminator was reached).
    fn next_byte(&mut self) -> Result<u8>;
}

/// Simple slice-backed [`ByteSource`] performing `0xFF 0x00` unstuffing up to end-of-slice.
pub struct SliceByteSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceByteSource<'a> {
    /// Wrap an unstuffed or stuffed `SCD` byte slice (without trailing `SDNORM`/`SDRST` markers).
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl ByteSource for SliceByteSource<'_> {
    fn next_byte(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == marker::ESC && self.pos < self.data.len() && self.data[self.pos] == marker::STUFF {
            self.pos += 1;
        }
        Ok(b)
    }
}

/// Zero-allocation slice reader unstuffing `0xFF 0x00` (`PSCD`) on the fly.
pub(crate) struct FastScdReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> FastScdReader<'a> {
    #[inline]
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    pub(crate) fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    pub(crate) fn next_byte(&mut self) -> u8 {
        if self.pos >= self.data.len() {
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == marker::ESC && self.pos < self.data.len() && self.data[self.pos] == marker::STUFF {
            self.pos += 1;
        }
        b
    }
}

/// ITU-T T.82 Annex D QM-coder decoder.
#[derive(Debug, Clone)]
pub struct QmDecoder {
    a: u32,
    c: u32,
    ct: u8,
}

impl Default for QmDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl QmDecoder {
    /// Construct an uninitialized [`QmDecoder`] (call [`Self::init`] before decoding bits).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: 0x1_0000,
            c: 0,
            ct: 0,
        }
    }

    /// Initialize decoder state (`INITDEC`) from the first two bytes of `src`.
    pub fn init<S: ByteSource>(&mut self, src: &mut S) -> Result<()> {
        self.c = 0;
        let b0 = src.next_byte()?;
        self.c |= u32::from(b0) << 8;
        self.c <<= 8;
        let b1 = src.next_byte()?;
        self.c |= u32::from(b1) << 8;
        self.c <<= 8;
        self.ct = 0;
        self.a = 0x1_0000;
        Ok(())
    }

    /// Fast infallible `INITDEC` over [`FastScdReader`].
    #[inline]
    pub(crate) fn init_fast(&mut self, src: &mut FastScdReader<'_>) {
        let b0 = u32::from(src.next_byte());
        let b1 = u32::from(src.next_byte());
        self.c = (b0 << 24) | (b1 << 16);
        self.ct = 0;
        self.a = 0x1_0000;
    }

    /// Decode one binary symbol under context `cx`.
    ///
    /// Safely clamps out-of-range caller-constructed `Context` fields instead of panicking.
    #[inline]
    pub fn decode_bit<S: ByteSource>(&mut self, src: &mut S, cx: &mut Context) -> Result<u8> {
        if cx.st >= 113 {
            cx.st = 112;
        }
        cx.mps &= 1;
        let entry = TABLE24[usize::from(cx.st.min(112))];
        let lsz = u32::from(entry.lsz);
        if self.a < 0x8000 {
            return Err(JbigError::InvalidInput(
                "QM decoder interval below threshold after prior stream error",
            ));
        }
        self.a -= lsz;
        let chigh = self.c >> 16;
        let bit = if chigh < self.a {
            if self.a >= 0x8000 {
                cx.mps
            } else if self.a < lsz {
                let d = cx.mps ^ 1;
                if entry.switch {
                    cx.mps ^= 1;
                }
                cx.st = entry.nlps;
                self.renormd(src)?;
                d
            } else {
                let d = cx.mps;
                cx.st = entry.nmps;
                self.renormd(src)?;
                d
            }
        } else {
            self.c -= self.a << 16;
            if self.a < lsz {
                self.a = lsz;
                let d = cx.mps;
                cx.st = entry.nmps;
                self.renormd(src)?;
                d
            } else {
                self.a = lsz;
                let d = cx.mps ^ 1;
                if entry.switch {
                    cx.mps ^= 1;
                }
                cx.st = entry.nlps;
                self.renormd(src)?;
                d
            }
        };
        Ok(bit)
    }

    /// Fast infallible `decode_bit` over [`FastScdReader`] without `Result` overhead.
    #[inline]
    pub(crate) fn decode_bit_fast(&mut self, src: &mut FastScdReader<'_>, cx: &mut Context) -> u8 {
        let entry = FAST_TABLE24[usize::from(cx.st & 0x7F)];
        let lsz = u32::from(entry.lsz);
        self.a -= lsz;
        let chigh = self.c >> 16;
        let bit;
        if chigh < self.a {
            if self.a >= 0x8000 {
                return cx.mps;
            } else if self.a < lsz {
                bit = cx.mps ^ 1;
                if entry.switch {
                    cx.mps ^= 1;
                }
                cx.st = entry.nlps;
            } else {
                bit = cx.mps;
                cx.st = entry.nmps;
            }
        } else {
            self.c -= self.a << 16;
            let cond = self.a < lsz;
            self.a = lsz;
            if cond {
                bit = cx.mps;
                cx.st = entry.nmps;
            } else {
                bit = cx.mps ^ 1;
                if entry.switch {
                    cx.mps ^= 1;
                }
                cx.st = entry.nlps;
            }
        }
        self.renormd_fast(src);
        bit
    }

    /// Fast batch path when 8 consecutive decoded symbols are guaranteed to be `cx.mps` (`0`).
    #[inline]
    pub(crate) fn try_decode_8_mps_zero_fast(&mut self, cx: Context) -> bool {
        if cx.mps != 0 {
            return false;
        }
        let lsz = u32::from(FAST_TABLE24[usize::from(cx.st & 0x7F)].lsz);
        let dec = lsz << 3;
        if self.a >= 0x8000 + dec && (self.c >> 16) < self.a - dec {
            self.a -= dec;
            true
        } else {
            false
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn renormd_fast(&mut self, src: &mut FastScdReader<'_>) {
        loop {
            let need = self.a.leading_zeros().saturating_sub(16);
            if need <= u32::from(self.ct) {
                self.a <<= need;
                self.c <<= need;
                self.ct -= need as u8;
                break;
            }
            let ct = u32::from(self.ct);
            self.a <<= ct;
            self.c <<= ct;
            let b = src.next_byte();
            self.c |= u32::from(b) << 8;
            self.ct = 8;
        }
    }

    #[inline]
    fn renormd<S: ByteSource>(&mut self, src: &mut S) -> Result<()> {
        while self.a < 0x8000 {
            if self.ct == 0 {
                let b = src.next_byte()?;
                self.c |= u32::from(b) << 8;
                self.ct = 8;
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qm_state_helper_runtime_cover() {
        let st = super::s(0x5a1d, 1, 1, true);
        assert_eq!(st.lsz, 0x5a1d);
    }

    #[test]
    fn qm_encoder_limit_bounds_capacity_and_flags_overflow() {
        let mut enc = QmEncoder::new();
        enc.out_mut().extend_from_slice(&[1, 2, 3]);
        enc.set_max_bytes(Some(10));
        assert!(!enc.exceeded_limit());
        enc.push_raw_bytes(&[4, 5]);
        assert!(!enc.exceeded_limit());
        assert_eq!(enc.as_bytes().len(), 5);

        // Grow within limit via push_byte and trigger exact boundary overflow.
        let mut cx = Context::default();
        for i in 0u8..80 {
            enc.encode_bit(&mut cx, (i ^ (i >> 2)) & 1);
        }
        enc.flush();
        assert!(enc.exceeded_limit());
        assert!(enc.as_bytes().len() <= 10);

        // Adding raw bytes larger than limit flags immediately without growing out.
        let mut small = QmEncoder::new();
        small.set_max_bytes(Some(2));
        small.push_raw_bytes(&[1, 2, 3]);
        assert!(small.exceeded_limit());
        assert!(small.into_bytes().is_empty());

        // Reaching exact limit then pushing more triggers self.out.len() > limit - add.
        let mut exact = QmEncoder::new();
        exact.set_max_bytes(Some(4));
        exact.push_raw_bytes(&[1, 2, 3, 4]);
        assert!(!exact.exceeded_limit());
        exact.push_raw_bytes(&[5]);
        assert!(exact.exceeded_limit());
        assert_eq!(exact.as_bytes().len(), 4);
    }
}
