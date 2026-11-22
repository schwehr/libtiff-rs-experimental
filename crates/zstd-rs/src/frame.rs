// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Zstandard frame headers, skippable frames, block headers, and size helpers.

use crate::error::Error;

/// Standard Zstandard frame magic number (`0xFD2FB528`, little-endian).
pub const ZSTD_MAGIC: u32 = 0xFD2F_B528;

/// Formatted Zstandard dictionary magic number (`0xEC30A437`, little-endian).
pub const DICT_MAGIC: u32 = 0xEC30_A437;

/// First magic number in the skippable frame range (`0x184D2A50..=0x184D2A5F`).
pub const SKIPPABLE_MAGIC_START: u32 = 0x184D_2A50;

/// Bitmask matching all 16 skippable frame magic numbers.
pub const SKIPPABLE_MAGIC_MASK: u32 = 0xFFFF_FFF0;

/// Maximum uncompressed or compressed size of a single Zstandard block (128 KiB).
pub const BLOCK_SIZE_MAX: usize = 128 * 1024;

/// Default maximum window size allowed during decompression (128 MiB, `1 << 27`).
pub const DEFAULT_MAX_WINDOW_SIZE: u64 = 1 << 27;

/// Minimum window size allowed by RFC 8878 (`1 KiB`).
pub const WINDOW_SIZE_MIN: u64 = 1024;

/// Maximum frame header size in bytes (magic + descriptor + window + dict ID + 8-byte FCS).
pub const FRAME_HEADER_SIZE_MAX: usize = 18;

/// Default compression level matching `ZSTD_CLEVEL_DEFAULT`.
pub const DEFAULT_COMPRESSION_LEVEL: i32 = 3;

/// Minimum standard negative compression level highlighted in `TASKS.md` (`-5`).
pub const MIN_COMPRESSION_LEVEL: i32 = -5;

/// Maximum compression level (`22`).
pub const MAX_COMPRESSION_LEVEL: i32 = 22;

#[cfg(target_pointer_width = "64")]
const MAX_INPUT_SIZE: usize = 0xFF00_FF00_FF00_FF00;
#[cfg(not(target_pointer_width = "64"))]
const MAX_INPUT_SIZE: usize = 0xFF00_FF00;

/// Maximum input size supported by [`compress_bound`].
#[must_use]
pub const fn max_input_size() -> usize {
    MAX_INPUT_SIZE
}

/// Returns the worst-case compressed frame size for an input of `src_size` bytes,
/// matching `ZSTD_compressBound` / `ZSTD_COMPRESSBOUND`.
#[must_use]
pub fn compress_bound(src_size: usize) -> usize {
    if src_size >= max_input_size() {
        return 0;
    }
    let margin = if src_size < BLOCK_SIZE_MAX {
        (BLOCK_SIZE_MAX - src_size) >> 11
    } else {
        0
    };
    src_size + (src_size >> 8) + margin
}

/// Parsed Zstandard frame header fields (RFC 8878 Section 3.1.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    /// Window size required for decoding back-references.
    pub window_size: u64,
    /// Optional uncompressed content size declared in the header.
    pub frame_content_size: Option<u64>,
    /// Dictionary ID (`0` when no dictionary ID is present).
    pub dict_id: u32,
    /// Whether a 4-byte XXH64 content checksum follows the last block.
    pub has_checksum: bool,
    /// Whether the single-segment flag was set (`Window_Size == Frame_Content_Size`).
    pub single_segment: bool,
    /// Total byte length of the frame header (including the 4-byte magic number).
    pub header_len: usize,
}

impl FrameHeader {
    /// Maximum block size permitted within this frame (`min(window_size, 128 KiB)`).
    #[must_use]
    pub fn block_size_max(&self) -> usize {
        if self.window_size >= BLOCK_SIZE_MAX as u64 {
            BLOCK_SIZE_MAX
        } else {
            self.window_size as usize
        }
    }
}

/// Decoded frame kind at the start of a Zstandard stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameKind {
    /// Standard Zstandard compressed frame.
    Zstd(FrameHeader),
    /// Skippable user-defined frame (`0x184D2A50..=0x184D2A5F`).
    Skippable {
        /// Variant nibble `0..=15`.
        variant: u8,
        /// Payload length in bytes following the 8-byte skippable header.
        payload_len: u32,
        /// Total header length (`8`).
        header_len: usize,
    },
}

/// Block type encoded in the 3-byte block header (RFC 8878 Section 3.1.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockType {
    /// Uncompressed raw bytes (`Block_Type = 0`).
    Raw,
    /// Single byte repeated `Block_Size` times (`Block_Type = 1`).
    Rle,
    /// Zstandard compressed block (`Block_Type = 2`).
    Compressed,
}

/// Decoded 3-byte block header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockHeader {
    /// True if this is the final block of the frame.
    pub last_block: bool,
    /// Kind of block payload.
    pub block_type: BlockType,
    /// Payload size (or regenerated size for RLE blocks).
    pub block_size: usize,
}

/// Decodes an RFC 8878 `Window_Descriptor` byte into a window size in bytes.
#[must_use]
pub const fn decode_window_descriptor(byte: u8) -> u64 {
    let exponent = byte >> 3;
    let mantissa = (byte & 0x07) as u64;
    let window_base = 1u64 << (10 + exponent);
    let window_add = (window_base >> 3) * mantissa;
    window_base + window_add
}

/// Encodes a target window size into an RFC 8878 `Window_Descriptor` byte representing
/// at least `window_size` bytes (clamped to `[1 KiB, ~3.75 TiB]`).
#[must_use]
pub fn encode_window_descriptor(window_size: u64) -> u8 {
    let target = window_size.max(WINDOW_SIZE_MIN);
    for exp in 0u8..=31 {
        let base = 1u64 << (10 + exp);
        let step = base >> 3;
        for mant in 0u8..=7 {
            let candidate = base + step * u64::from(mant);
            if candidate >= target {
                return (exp << 3) | mant;
            }
        }
    }
    0xFF
}

/// Parses a Zstandard or skippable frame header from the start of `src`.
pub fn parse_frame_header(src: &[u8]) -> Result<FrameKind, Error> {
    if src.len() < 4 {
        return Err(Error::UnexpectedEof);
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if (magic & SKIPPABLE_MAGIC_MASK) == SKIPPABLE_MAGIC_START {
        if src.len() < 8 {
            return Err(Error::UnexpectedEof);
        }
        let payload_len = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        return Ok(FrameKind::Skippable {
            variant: (magic & 0x0F) as u8,
            payload_len,
            header_len: 8,
        });
    }
    if magic != ZSTD_MAGIC {
        if (0xFD2F_B522..=0xFD2F_B527).contains(&magic) {
            return Err(Error::UnsupportedVersion);
        }
        return Err(Error::BadMagic(magic));
    }

    parse_zstd_frame_header(src).map(FrameKind::Zstd)
}

/// Parses a standard Zstandard frame header (excluding skippable frames) from `src`.
pub fn parse_zstd_frame_header(src: &[u8]) -> Result<FrameHeader, Error> {
    if src.len() < 5 {
        return Err(Error::UnexpectedEof);
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != ZSTD_MAGIC {
        if (0xFD2F_B522..=0xFD2F_B527).contains(&magic) {
            return Err(Error::UnsupportedVersion);
        }
        return Err(Error::BadMagic(magic));
    }
    let fhd = src[4];
    // Only bit 3 (Reserved_bit) must be 0 per RFC 8878 Section 3.1.1.1.1.3; bit 4 (Unused_bit) is ignored.
    if (fhd & 0x08) != 0 {
        return Err(Error::ReservedBitSet);
    }

    let fcs_flag = fhd >> 6;
    let single_segment = ((fhd >> 5) & 1) != 0;
    let has_checksum = ((fhd >> 2) & 1) != 0;
    let dict_id_flag = fhd & 0x03;

    let dict_id_len: usize = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_len: usize = match fcs_flag {
        0 => usize::from(single_segment),
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let window_len = usize::from(!single_segment);
    let header_len = 5 + window_len + dict_id_len + fcs_len;
    if src.len() < header_len {
        return Err(Error::UnexpectedEof);
    }

    let mut pos = 5usize;
    let raw_window_size = if single_segment {
        0
    } else {
        let wd = src[pos];
        pos += 1;
        decode_window_descriptor(wd)
    };

    let dict_id = match dict_id_len {
        0 => 0,
        1 => {
            let v = u32::from(src[pos]);
            pos += 1;
            v
        }
        2 => {
            let v = u32::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
            pos += 2;
            v
        }
        _ => {
            let v = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
            pos += 4;
            v
        }
    };

    let frame_content_size = match (fcs_flag, single_segment) {
        (0, false) => None,
        (0, true) => Some(u64::from(src[pos])),
        (1, _) => Some(u64::from(u16::from_le_bytes([src[pos], src[pos + 1]])) + 256),
        (2, _) => Some(u64::from(u32::from_le_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
        ]))),
        (_, _) => Some(u64::from_le_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
            src[pos + 4],
            src[pos + 5],
            src[pos + 6],
            src[pos + 7],
        ])),
    };

    let window_size = if single_segment {
        frame_content_size.unwrap_or(0)
    } else {
        raw_window_size
    };

    Ok(FrameHeader {
        window_size,
        frame_content_size,
        dict_id,
        has_checksum,
        single_segment,
        header_len,
    })
}

/// Parses a 3-byte block header starting at `src[..3]`.
pub fn parse_block_header(src: &[u8]) -> Result<BlockHeader, Error> {
    if src.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let raw = u32::from(src[0]) | (u32::from(src[1]) << 8) | (u32::from(src[2]) << 16);
    let last_block = (raw & 1) != 0;
    let block_type = match (raw >> 1) & 0x03 {
        0 => BlockType::Raw,
        1 => BlockType::Rle,
        2 => BlockType::Compressed,
        _ => return Err(Error::Corruption("reserved block type 3")),
    };
    let block_size = (raw >> 3) as usize;
    if block_size > BLOCK_SIZE_MAX {
        return Err(Error::Corruption("block size exceeds 128 KiB limit"));
    }
    Ok(BlockHeader {
        last_block,
        block_type,
        block_size,
    })
}

/// Writes a 3-byte block header to `dst`.
pub fn write_block_header(dst: &mut Vec<u8>, last_block: bool, block_type: BlockType, size: usize) {
    let type_bits: u32 = match block_type {
        BlockType::Raw => 0,
        BlockType::Rle => 1,
        BlockType::Compressed => 2,
    };
    let header = u32::from(last_block) | (type_bits << 1) | ((size as u32) << 3);
    dst.push((header & 0xFF) as u8);
    dst.push(((header >> 8) & 0xFF) as u8);
    dst.push(((header >> 16) & 0xFF) as u8);
}

/// Appends a Zstandard frame header to `dst`.
pub fn write_frame_header(
    dst: &mut Vec<u8>,
    content_size: Option<u64>,
    window_size: u64,
    dict_id: u32,
    has_checksum: bool,
    single_segment: bool,
) {
    dst.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());

    let effective_single = single_segment && content_size.is_some();
    let (fcs_flag, fcs_len): (u8, usize) = match content_size {
        None => (0, 0),
        Some(sz) if sz < 256 && effective_single => (0, 1),
        Some(sz) if (256..=65_791).contains(&sz) => (1, 2),
        Some(sz) if u32::try_from(sz).is_ok() => (2, 4),
        Some(_) => (3, 8),
    };
    let dict_id_flag: u8 = if dict_id == 0 {
        0
    } else if dict_id <= 0xFF {
        1
    } else if dict_id <= 0xFFFF {
        2
    } else {
        3
    };

    let fhd = (fcs_flag << 6)
        | (u8::from(effective_single) << 5)
        | (u8::from(has_checksum) << 2)
        | dict_id_flag;
    dst.push(fhd);

    if !effective_single {
        dst.push(encode_window_descriptor(window_size));
    }

    match dict_id_flag {
        0 => {}
        1 => dst.push((dict_id & 0xFF) as u8),
        2 => dst.extend_from_slice(&((dict_id & 0xFFFF) as u16).to_le_bytes()),
        _ => dst.extend_from_slice(&dict_id.to_le_bytes()),
    }

    if let Some(sz) = content_size {
        match fcs_len {
            1 => dst.push((sz & 0xFF) as u8),
            2 => dst.extend_from_slice(&(((sz - 256) & 0xFFFF) as u16).to_le_bytes()),
            4 => dst.extend_from_slice(&((sz & 0xFFFF_FFFF) as u32).to_le_bytes()),
            _ => dst.extend_from_slice(&sz.to_le_bytes()),
        }
    }
}

/// Appends a skippable frame (`0x184D2A50 + variant`) containing `data`.
pub fn write_skippable_frame(dst: &mut Vec<u8>, variant: u8, data: &[u8]) -> Result<(), Error> {
    if variant > 15 {
        return Err(Error::Corruption("skippable frame variant must be <= 15"));
    }
    let len = u32::try_from(data.len()).map_err(|_| Error::InputTooLarge)?;
    let magic = SKIPPABLE_MAGIC_START + u32::from(variant);
    dst.extend_from_slice(&magic.to_le_bytes());
    dst.extend_from_slice(&len.to_le_bytes());
    dst.extend_from_slice(data);
    Ok(())
}

/// Returns the decompressed content size declared by the first frame in `src`,
/// matching `ZSTD_getFrameContentSize` (`Some(0)` for skippable frames, `None` when unknown).
pub fn frame_content_size(src: &[u8]) -> Result<Option<u64>, Error> {
    match parse_frame_header(src)? {
        FrameKind::Skippable { .. } => Ok(Some(0)),
        FrameKind::Zstd(hdr) => Ok(hdr.frame_content_size),
    }
}

/// Returns the dictionary ID declared by the frame header in `src`, or `0` if none.
pub fn dict_id_from_frame(src: &[u8]) -> Result<u32, Error> {
    match parse_frame_header(src)? {
        FrameKind::Skippable { .. } => Ok(0),
        FrameKind::Zstd(hdr) => Ok(hdr.dict_id),
    }
}

/// Computes the exact compressed byte size of the first frame starting at `src`,
/// matching `ZSTD_findFrameCompressedSize`.
pub fn find_frame_compressed_size(src: &[u8]) -> Result<usize, Error> {
    match parse_frame_header(src)? {
        FrameKind::Skippable {
            payload_len,
            header_len,
            ..
        } => {
            let total = header_len
                .checked_add(payload_len as usize)
                .ok_or(Error::InputTooLarge)?;
            if src.len() < total {
                return Err(Error::UnexpectedEof);
            }
            Ok(total)
        }
        FrameKind::Zstd(hdr) => {
            let mut pos = hdr.header_len;
            loop {
                let bh = parse_block_header(src.get(pos..).ok_or(Error::UnexpectedEof)?)?;
                pos += 3;
                let payload_size = match bh.block_type {
                    BlockType::Raw | BlockType::Compressed => bh.block_size,
                    BlockType::Rle => 1,
                };
                let next = pos.checked_add(payload_size).ok_or(Error::InputTooLarge)?;
                if src.len() < next {
                    return Err(Error::UnexpectedEof);
                }
                pos = next;
                if bh.last_block {
                    break;
                }
            }
            if hdr.has_checksum {
                let end = pos.checked_add(4).ok_or(Error::InputTooLarge)?;
                if src.len() < end {
                    return Err(Error::UnexpectedEof);
                }
                pos = end;
            }
            Ok(pos)
        }
    }
}
