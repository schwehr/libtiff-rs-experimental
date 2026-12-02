// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.4 and T.6 Modified Huffman / 2D transition tables and `const` LUT builders.

/// A single Huffman code entry `(bits_msb_first, bit_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HuffCode {
    /// Right-aligned MSB-first bit pattern.
    pub code: u16,
    /// Bit length (`1..=13`).
    pub len: u8,
}

impl HuffCode {
    const fn new(code: u16, len: u8) -> Self {
        Self { code, len }
    }
}

/// 12-bit ITU-T T.4 End-Of-Line code (`0000_0000_0001`).
pub const EOL_CODE: HuffCode = HuffCode::new(0x001, 12);

/// 2D mode symbols per ITU-T T.4 §4.2 / T.6 §2.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode2D {
    /// Pass mode (`0001`).
    Pass,
    /// Horizontal mode (`001`).
    Horizontal,
    /// Vertical `0` (`1`).
    V0,
    /// Vertical right `1` (`011`).
    Vr1,
    /// Vertical right `2` (`000011`).
    Vr2,
    /// Vertical right `3` (`0000011`).
    Vr3,
    /// Vertical left `1` (`010`).
    Vl1,
    /// Vertical left `2` (`000010`).
    Vl2,
    /// Vertical left `3` (`0000010`).
    Vl3,
    /// Uncompressed mode extension (`0000001111`).
    UncompressedExt,
    /// 7-bit extension prefix (`0000001`) followed by unknown 3-bit code.
    Extension,
    /// EOL / 8+ leading zeros prefix (`0000000...`).
    EolPrefix,
    /// Invalid bit sequence.
    Invalid,
}

/// White terminating codes (`0..=63`).
pub const WHITE_TERM: [HuffCode; 64] = [
    HuffCode::new(0b0011_0101, 8), // 0
    HuffCode::new(0b00_0111, 6),   // 1
    HuffCode::new(0b0111, 4),      // 2
    HuffCode::new(0b1000, 4),      // 3
    HuffCode::new(0b1011, 4),      // 4
    HuffCode::new(0b1100, 4),      // 5
    HuffCode::new(0b1110, 4),      // 6
    HuffCode::new(0b1111, 4),      // 7
    HuffCode::new(0b1_0011, 5),    // 8
    HuffCode::new(0b1_0100, 5),    // 9
    HuffCode::new(0b0_0111, 5),    // 10
    HuffCode::new(0b0_1000, 5),    // 11
    HuffCode::new(0b00_1000, 6),   // 12
    HuffCode::new(0b00_0011, 6),   // 13
    HuffCode::new(0b11_0100, 6),   // 14
    HuffCode::new(0b11_0101, 6),   // 15
    HuffCode::new(0b10_1010, 6),   // 16
    HuffCode::new(0b10_1011, 6),   // 17
    HuffCode::new(0b010_0111, 7),  // 18
    HuffCode::new(0b000_1100, 7),  // 19
    HuffCode::new(0b000_1000, 7),  // 20
    HuffCode::new(0b001_0111, 7),  // 21
    HuffCode::new(0b000_0011, 7),  // 22
    HuffCode::new(0b000_0100, 7),  // 23
    HuffCode::new(0b010_1000, 7),  // 24
    HuffCode::new(0b010_1011, 7),  // 25
    HuffCode::new(0b001_0011, 7),  // 26
    HuffCode::new(0b010_0100, 7),  // 27
    HuffCode::new(0b001_1000, 7),  // 28
    HuffCode::new(0b0000_0010, 8), // 29
    HuffCode::new(0b0000_0011, 8), // 30
    HuffCode::new(0b0001_1010, 8), // 31
    HuffCode::new(0b0001_1011, 8), // 32
    HuffCode::new(0b0001_0010, 8), // 33
    HuffCode::new(0b0001_0011, 8), // 34
    HuffCode::new(0b0001_0100, 8), // 35
    HuffCode::new(0b0001_0101, 8), // 36
    HuffCode::new(0b0001_0110, 8), // 37
    HuffCode::new(0b0001_0111, 8), // 38
    HuffCode::new(0b0010_1000, 8), // 39
    HuffCode::new(0b0010_1001, 8), // 40
    HuffCode::new(0b0010_1010, 8), // 41
    HuffCode::new(0b0010_1011, 8), // 42
    HuffCode::new(0b0010_1100, 8), // 43
    HuffCode::new(0b0010_1101, 8), // 44
    HuffCode::new(0b0000_0100, 8), // 45
    HuffCode::new(0b0000_0101, 8), // 46
    HuffCode::new(0b0000_1010, 8), // 47
    HuffCode::new(0b0000_1011, 8), // 48
    HuffCode::new(0b0101_0010, 8), // 49
    HuffCode::new(0b0101_0011, 8), // 50
    HuffCode::new(0b0101_0100, 8), // 51
    HuffCode::new(0b0101_0101, 8), // 52
    HuffCode::new(0b0010_0100, 8), // 53
    HuffCode::new(0b0010_0101, 8), // 54
    HuffCode::new(0b0101_1000, 8), // 55
    HuffCode::new(0b0101_1001, 8), // 56
    HuffCode::new(0b0101_1010, 8), // 57
    HuffCode::new(0b0101_1011, 8), // 58
    HuffCode::new(0b0100_1010, 8), // 59
    HuffCode::new(0b0100_1011, 8), // 60
    HuffCode::new(0b0011_0010, 8), // 61
    HuffCode::new(0b0011_0011, 8), // 62
    HuffCode::new(0b0011_0100, 8), // 63
];

/// White make-up codes for `64 * (i + 1)` (`64..=1728`, 27 entries).
pub const WHITE_MAKEUP: [HuffCode; 27] = [
    HuffCode::new(0b1_1011, 5),      // 64
    HuffCode::new(0b1_0010, 5),      // 128
    HuffCode::new(0b01_0111, 6),     // 192
    HuffCode::new(0b011_0111, 7),    // 256
    HuffCode::new(0b0011_0110, 8),   // 320
    HuffCode::new(0b0011_0111, 8),   // 384
    HuffCode::new(0b0110_0100, 8),   // 448
    HuffCode::new(0b0110_0101, 8),   // 512
    HuffCode::new(0b0110_1000, 8),   // 576
    HuffCode::new(0b0110_0111, 8),   // 640
    HuffCode::new(0b0_1100_1100, 9), // 704
    HuffCode::new(0b0_1100_1101, 9), // 768
    HuffCode::new(0b0_1101_0010, 9), // 832
    HuffCode::new(0b0_1101_0011, 9), // 896
    HuffCode::new(0b0_1101_0100, 9), // 960
    HuffCode::new(0b0_1101_0101, 9), // 1024
    HuffCode::new(0b0_1101_0110, 9), // 1088
    HuffCode::new(0b0_1101_0111, 9), // 1152
    HuffCode::new(0b0_1101_1000, 9), // 1216
    HuffCode::new(0b0_1101_1001, 9), // 1280
    HuffCode::new(0b0_1101_1010, 9), // 1344
    HuffCode::new(0b0_1101_1011, 9), // 1408
    HuffCode::new(0b0_1001_1000, 9), // 1472
    HuffCode::new(0b0_1001_1001, 9), // 1536
    HuffCode::new(0b0_1001_1010, 9), // 1600
    HuffCode::new(0b01_1000, 6),     // 1664
    HuffCode::new(0b0_1001_1011, 9), // 1728
];

/// Black terminating codes (`0..=63`).
pub const BLACK_TERM: [HuffCode; 64] = [
    HuffCode::new(0b00_0011_0111, 10),   // 0
    HuffCode::new(0b010, 3),             // 1
    HuffCode::new(0b11, 2),              // 2
    HuffCode::new(0b10, 2),              // 3
    HuffCode::new(0b011, 3),             // 4
    HuffCode::new(0b0011, 4),            // 5
    HuffCode::new(0b0010, 4),            // 6
    HuffCode::new(0b0_0011, 5),          // 7
    HuffCode::new(0b00_0101, 6),         // 8
    HuffCode::new(0b00_0100, 6),         // 9
    HuffCode::new(0b000_0100, 7),        // 10
    HuffCode::new(0b000_0101, 7),        // 11
    HuffCode::new(0b000_0111, 7),        // 12
    HuffCode::new(0b0000_0100, 8),       // 13
    HuffCode::new(0b0000_0111, 8),       // 14
    HuffCode::new(0b0_0001_1000, 9),     // 15
    HuffCode::new(0b00_0001_0111, 10),   // 16
    HuffCode::new(0b00_0001_1000, 10),   // 17
    HuffCode::new(0b00_0000_1000, 10),   // 18
    HuffCode::new(0b000_0110_0111, 11),  // 19
    HuffCode::new(0b000_0110_1000, 11),  // 20
    HuffCode::new(0b000_0110_1100, 11),  // 21
    HuffCode::new(0b000_0011_0111, 11),  // 22
    HuffCode::new(0b000_0010_1000, 11),  // 23
    HuffCode::new(0b000_0001_0111, 11),  // 24
    HuffCode::new(0b000_0001_1000, 11),  // 25
    HuffCode::new(0b0000_1100_1010, 12), // 26
    HuffCode::new(0b0000_1100_1011, 12), // 27
    HuffCode::new(0b0000_1100_1100, 12), // 28
    HuffCode::new(0b0000_1100_1101, 12), // 29
    HuffCode::new(0b0000_0110_1000, 12), // 30
    HuffCode::new(0b0000_0110_1001, 12), // 31
    HuffCode::new(0b0000_0110_1010, 12), // 32
    HuffCode::new(0b0000_0110_1011, 12), // 33
    HuffCode::new(0b0000_1101_0010, 12), // 34
    HuffCode::new(0b0000_1101_0011, 12), // 35
    HuffCode::new(0b0000_1101_0100, 12), // 36
    HuffCode::new(0b0000_1101_0101, 12), // 37
    HuffCode::new(0b0000_1101_0110, 12), // 38
    HuffCode::new(0b0000_1101_0111, 12), // 39
    HuffCode::new(0b0000_0110_1100, 12), // 40
    HuffCode::new(0b0000_0110_1101, 12), // 41
    HuffCode::new(0b0000_1101_1010, 12), // 42
    HuffCode::new(0b0000_1101_1011, 12), // 43
    HuffCode::new(0b0000_0101_0100, 12), // 44
    HuffCode::new(0b0000_0101_0101, 12), // 45
    HuffCode::new(0b0000_0101_0110, 12), // 46
    HuffCode::new(0b0000_0101_0111, 12), // 47
    HuffCode::new(0b0000_0110_0100, 12), // 48
    HuffCode::new(0b0000_0110_0101, 12), // 49
    HuffCode::new(0b0000_0101_0010, 12), // 50
    HuffCode::new(0b0000_0101_0011, 12), // 51
    HuffCode::new(0b0000_0010_0100, 12), // 52
    HuffCode::new(0b0000_0011_0111, 12), // 53
    HuffCode::new(0b0000_0011_1000, 12), // 54
    HuffCode::new(0b0000_0010_0111, 12), // 55
    HuffCode::new(0b0000_0010_1000, 12), // 56
    HuffCode::new(0b0000_0101_1000, 12), // 57
    HuffCode::new(0b0000_0101_1001, 12), // 58
    HuffCode::new(0b0000_0010_1011, 12), // 59
    HuffCode::new(0b0000_0010_1100, 12), // 60
    HuffCode::new(0b0000_0101_1010, 12), // 61
    HuffCode::new(0b0000_0110_0110, 12), // 62
    HuffCode::new(0b0000_0110_0111, 12), // 63
];

/// Black make-up codes for `64 * (i + 1)` (`64..=1728`, 27 entries).
pub const BLACK_MAKEUP: [HuffCode; 27] = [
    HuffCode::new(0b00_0000_1111, 10),     // 64
    HuffCode::new(0b0000_1100_1000, 12),   // 128
    HuffCode::new(0b0000_1100_1001, 12),   // 192
    HuffCode::new(0b0000_0101_1011, 12),   // 256
    HuffCode::new(0b0000_0011_0011, 12),   // 320
    HuffCode::new(0b0000_0011_0100, 12),   // 384
    HuffCode::new(0b0000_0011_0101, 12),   // 448
    HuffCode::new(0b0_0000_0110_1100, 13), // 512
    HuffCode::new(0b0_0000_0110_1101, 13), // 576
    HuffCode::new(0b0_0000_0100_1010, 13), // 640
    HuffCode::new(0b0_0000_0100_1011, 13), // 704
    HuffCode::new(0b0_0000_0100_1100, 13), // 768
    HuffCode::new(0b0_0000_0100_1101, 13), // 832
    HuffCode::new(0b0_0000_0111_0010, 13), // 896
    HuffCode::new(0b0_0000_0111_0011, 13), // 960
    HuffCode::new(0b0_0000_0111_0100, 13), // 1024
    HuffCode::new(0b0_0000_0111_0101, 13), // 1088
    HuffCode::new(0b0_0000_0111_0110, 13), // 1152
    HuffCode::new(0b0_0000_0111_0111, 13), // 1216
    HuffCode::new(0b0_0000_0101_0010, 13), // 1280
    HuffCode::new(0b0_0000_0101_0011, 13), // 1344
    HuffCode::new(0b0_0000_0101_0100, 13), // 1408
    HuffCode::new(0b0_0000_0101_0101, 13), // 1472
    HuffCode::new(0b0_0000_0101_1010, 13), // 1536
    HuffCode::new(0b0_0000_0101_1011, 13), // 1600
    HuffCode::new(0b0_0000_0110_0100, 13), // 1664
    HuffCode::new(0b0_0000_0110_0101, 13), // 1728
];

/// Extended make-up codes shared by white & black for `1792..=2560` (step `64`, 13 entries).
pub const EXT_MAKEUP: [HuffCode; 13] = [
    HuffCode::new(0b000_0000_1000, 11),  // 1792
    HuffCode::new(0b000_0000_1100, 11),  // 1856
    HuffCode::new(0b000_0000_1101, 11),  // 1920
    HuffCode::new(0b0000_0001_0010, 12), // 1984
    HuffCode::new(0b0000_0001_0011, 12), // 2048
    HuffCode::new(0b0000_0001_0100, 12), // 2112
    HuffCode::new(0b0000_0001_0101, 12), // 2176
    HuffCode::new(0b0000_0001_0110, 12), // 2240
    HuffCode::new(0b0000_0001_0111, 12), // 2304
    HuffCode::new(0b0000_0001_1100, 12), // 2368
    HuffCode::new(0b0000_0001_1101, 12), // 2432
    HuffCode::new(0b0000_0001_1110, 12), // 2496
    HuffCode::new(0b0000_0001_1111, 12), // 2560
];

/// Decoded action from a white or black 1D run-length prefix LUT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunKind {
    /// Terminating run length (`0..=63`).
    Terminating,
    /// Make-up run length (`64..=2560`).
    Makeup,
    /// Potential EOL / leading-zero prefix (`>= 8` zeros for white, `>= 7` zeros for black).
    EolOrPad,
    /// Invalid bit sequence.
    Invalid,
}

/// Compact packed LUT entry:
/// - bits `0..=3`: code bit length (`0` if invalid/prefix)
/// - bits `4..=5`: `RunKind` (`0 = Invalid`, `1 = Terminating`, `2 = Makeup`, `3 = EolOrPad`)
/// - bits `16..=31`: run length (`0..=2560`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LutEntry(u32);

impl LutEntry {
    const fn invalid() -> Self {
        Self(0)
    }

    const fn eol_or_pad(bits: u8) -> Self {
        Self((bits as u32) | (3 << 4))
    }

    const fn term(len: u8, run: u16) -> Self {
        Self((len as u32) | (1 << 4) | ((run as u32) << 16))
    }

    const fn makeup(len: u8, run: u16) -> Self {
        Self((len as u32) | (2 << 4) | ((run as u32) << 16))
    }

    /// Returns the decoded [`RunKind`].
    #[must_use]
    pub const fn kind(self) -> RunKind {
        match (self.0 >> 4) & 0x3 {
            1 => RunKind::Terminating,
            2 => RunKind::Makeup,
            3 => RunKind::EolOrPad,
            _ => RunKind::Invalid,
        }
    }

    /// Returns the bit length consumed (`1..=13`).
    #[must_use]
    pub const fn bit_len(self) -> u8 {
        (self.0 & 0xF) as u8
    }

    /// Returns the run length (`0..=2560`).
    #[must_use]
    pub const fn run(self) -> u32 {
        self.0 >> 16
    }
}

#[allow(clippy::cast_possible_truncation)]
const fn fill_lut<const N: usize, const MAX_BITS: u8>(
    lut: &mut [LutEntry; N],
    hc: HuffCode,
    entry: LutEntry,
) {
    let shift = MAX_BITS - hc.len;
    let base = (hc.code as usize) << shift;
    let count = 1usize << shift;
    let mut i = 0;
    while i < count {
        assert!(lut[base + i].0 == 0, "CCITT Huffman prefix collision");
        lut[base + i] = entry;
        i += 1;
    }
}

/// 12-bit lookup table (`4096` entries) for T.4 white run codes.
#[allow(clippy::cast_possible_truncation)]
pub static WHITE_LUT: [LutEntry; 4096] = {
    let mut lut = [LutEntry::invalid(); 4096];
    let mut i = 0;
    while i < 64 {
        fill_lut::<4096, 12>(
            &mut lut,
            WHITE_TERM[i],
            LutEntry::term(WHITE_TERM[i].len, i as u16),
        );
        i += 1;
    }
    let mut m = 0;
    while m < 27 {
        fill_lut::<4096, 12>(
            &mut lut,
            WHITE_MAKEUP[m],
            LutEntry::makeup(WHITE_MAKEUP[m].len, ((m + 1) * 64) as u16),
        );
        m += 1;
    }
    let mut e = 0;
    while e < 13 {
        fill_lut::<4096, 12>(
            &mut lut,
            EXT_MAKEUP[e],
            LutEntry::makeup(EXT_MAKEUP[e].len, (1792 + e * 64) as u16),
        );
        e += 1;
    }
    // 00000000_0001 (12 bits) = EOL, 00000000_0000 (12 bits) = fill zeros before EOL
    lut[0] = LutEntry::eol_or_pad(12);
    lut[1] = LutEntry::eol_or_pad(12);
    // 00000000_1xxx and 00000000_01xx and 00000000_001x are invalid (<= 10 zeros)
    lut
};

/// 13-bit lookup table (`8192` entries) for T.4 black run codes.
#[allow(clippy::cast_possible_truncation)]
pub static BLACK_LUT: [LutEntry; 8192] = {
    let mut lut = [LutEntry::invalid(); 8192];
    let mut i = 0;
    while i < 64 {
        fill_lut::<8192, 13>(
            &mut lut,
            BLACK_TERM[i],
            LutEntry::term(BLACK_TERM[i].len, i as u16),
        );
        i += 1;
    }
    let mut m = 0;
    while m < 27 {
        fill_lut::<8192, 13>(
            &mut lut,
            BLACK_MAKEUP[m],
            LutEntry::makeup(BLACK_MAKEUP[m].len, ((m + 1) * 64) as u16),
        );
        m += 1;
    }
    let mut e = 0;
    while e < 13 {
        fill_lut::<8192, 13>(
            &mut lut,
            EXT_MAKEUP[e],
            LutEntry::makeup(EXT_MAKEUP[e].len, (1792 + e * 64) as u16),
        );
        e += 1;
    }
    // 00000000_0001x (12b EOL) and 00000000_0000x (zero padding)
    lut[0] = LutEntry::eol_or_pad(12);
    lut[1] = LutEntry::eol_or_pad(12);
    lut[2] = LutEntry::eol_or_pad(12);
    lut[3] = LutEntry::eol_or_pad(12);
    lut
};

/// 10-bit lookup table (`1024` entries) for 2D MR/MMR modes (`(Mode2D, bit_len)`).
#[allow(clippy::cast_possible_truncation)]
pub static MODE_2D_LUT: [(Mode2D, u8); 1024] = {
    let mut lut = [(Mode2D::Invalid, 0u8); 1024];
    let mut idx = 0usize;
    while idx < 1024 {
        let b = idx as u16;
        lut[idx] = if (b >> 9) == 1 {
            (Mode2D::V0, 1)
        } else if (b >> 7) == 0b011 {
            (Mode2D::Vr1, 3)
        } else if (b >> 7) == 0b010 {
            (Mode2D::Vl1, 3)
        } else if (b >> 7) == 0b001 {
            (Mode2D::Horizontal, 3)
        } else if (b >> 6) == 0b0001 {
            (Mode2D::Pass, 4)
        } else if (b >> 4) == 0b00_0011 {
            (Mode2D::Vr2, 6)
        } else if (b >> 4) == 0b00_0010 {
            (Mode2D::Vl2, 6)
        } else if (b >> 3) == 0b000_0011 {
            (Mode2D::Vr3, 7)
        } else if (b >> 3) == 0b000_0010 {
            (Mode2D::Vl3, 7)
        } else if b == 0b00_0000_1111 {
            (Mode2D::UncompressedExt, 10)
        } else if (b >> 3) == 0b000_0001 {
            (Mode2D::Extension, 10)
        } else {
            // 0000_000_xxx -> EOL/EOF prefix
            (Mode2D::EolPrefix, 7)
        };
        idx += 1;
    }
    lut
};

/// Uncompressed mode decode entry per ITU-T T.4/T.6.
///
/// Per ITU-T T.4 Section 2.2.4 / T.6 Section 4.1 uncompressed mode (`0` = white, `1` = black):
/// - `1` (1 bit) -> `0` white, then `1` black (stays in uncompressed mode)
/// - `01` (2 bits) -> `1` white, then `1` black
/// - `001` (3 bits) -> `2` white, then `1` black
/// - `0001` (4 bits) -> `3` white, then `1` black
/// - `00001` (5 bits) -> `4` white, then `1` black
/// - `000001` (6 bits) -> `5` white pixels (no black pixel)
/// - `0000001T` (`8` bits) -> `0` white + exit (`T=0` => next run white, `T=1` => next run black)
/// - `00000001T` (`9` bits) -> `1` white + exit
/// - `000000001T` (`10` bits) -> `2` white + exit
/// - `0000000001T` (`11` bits) -> `3` white + exit
/// - `00000000001T` (`12` bits) -> `4` white + exit
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UncompEntry {
    /// Bits consumed (`1..=12`, or `0` if invalid).
    pub bits: u8,
    /// Number of consecutive white (`0`) pixels to emit (`0..=5`).
    pub white_pixels: u8,
    /// Whether a single black (`1`) pixel follows `white_pixels` (`true` for codes `1`, `01`, `001`, `0001`, `00001`).
    pub trailing_black: bool,
    /// Whether this code exits uncompressed mode back to 1D/2D coding.
    pub exit: bool,
    /// Color of the next pixel after exiting (`false` = white, `true` = black).
    pub exit_next_black: bool,
}

/// 12-bit escape code (`000000001111`) entering uncompressed mode from 1D T.4 coding.
pub const UNCOMP_ESCAPE_1D_12: u16 = 0b0000_0000_1111;

/// Decodes the next uncompressed-mode symbol from the top `12` bits of `peek12`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn decode_uncompressed_12(peek12: u16) -> UncompEntry {
    let leading_zeros = (peek12 & 0x0FFF).leading_zeros() - 4; // 0..=12
    match leading_zeros {
        0..=4 => UncompEntry {
            bits: (leading_zeros + 1) as u8,
            white_pixels: leading_zeros as u8,
            trailing_black: true,
            exit: false,
            exit_next_black: false,
        },
        5 => UncompEntry {
            bits: 6,
            white_pixels: 5,
            trailing_black: false,
            exit: false,
            exit_next_black: false,
        },
        6..=10 => {
            // `leading_zeros` zeros + `1` + `T` bit
            let bits = (leading_zeros + 2) as u8;
            let t_shift = 12 - bits;
            let t_bit = ((peek12 >> t_shift) & 1) != 0;
            UncompEntry {
                bits,
                white_pixels: (leading_zeros - 6) as u8,
                trailing_black: false,
                exit: true,
                exit_next_black: t_bit,
            }
        }
        _ => UncompEntry {
            bits: 0,
            white_pixels: 0,
            trailing_black: false,
            exit: false,
            exit_next_black: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_builders_runtime_smoke() {
        let mut tbl = [LutEntry::invalid(); 16];
        let c = HuffCode::new(0b10, 2);
        fill_lut::<16, 4>(&mut tbl, c, LutEntry::term(2, 5));
        assert_eq!(tbl[0b1000].kind(), RunKind::Terminating);
        assert_eq!(tbl[0b1000].run(), 5);
        let m = LutEntry::makeup(4, 128);
        assert_eq!(m.kind(), RunKind::Makeup);
        assert_eq!(m.run(), 128);
        let p = LutEntry::eol_or_pad(12);
        assert_eq!(p.kind(), RunKind::EolOrPad);
        assert_eq!(p.bit_len(), 12);
    }

    #[test]
    #[should_panic(expected = "CCITT Huffman prefix collision")]
    fn fill_lut_collision_panics() {
        let mut tbl = [LutEntry::invalid(); 16];
        fill_lut::<16, 4>(&mut tbl, HuffCode::new(0b1, 1), LutEntry::term(1, 0));
        fill_lut::<16, 4>(&mut tbl, HuffCode::new(0b10, 2), LutEntry::term(2, 1));
    }
}
