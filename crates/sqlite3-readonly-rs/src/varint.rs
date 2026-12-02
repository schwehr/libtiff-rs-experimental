// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `SQLite` 64-bit big-endian Huffman-like varint decoder.

use crate::error::{Result, SqliteError};

/// Decode a 1-to-9-byte `SQLite` varint from the front of `bytes`.
///
/// Returns `(raw_u64, bytes_consumed)`. Bytes 1..=8 contribute 7 bits each with bit 7 as the
/// continuation flag; when all 8 bytes have bit 7 set, the 9th byte contributes all 8 bits.
#[inline]
pub fn decode_varint(bytes: &[u8]) -> Result<(u64, usize)> {
    if let Some(&b0) = bytes.first()
        && b0 < 0x80
    {
        return Ok((u64::from(b0), 1));
    }
    decode_varint_rest(bytes)
}

#[inline]
fn decode_varint_rest(bytes: &[u8]) -> Result<(u64, usize)> {
    if bytes.len() >= 2 && bytes[1] < 0x80 {
        let val = (u64::from(bytes[0] & 0x7F) << 7) | u64::from(bytes[1]);
        return Ok((val, 2));
    }
    let mut val: u64 = 0;
    for (idx, &byte) in bytes.iter().take(8).enumerate() {
        val = (val << 7) | u64::from(byte & 0x7F);
        if (byte & 0x80) == 0 {
            return Ok((val, idx + 1));
        }
    }
    let &ninth = bytes.get(8).ok_or(SqliteError::CorruptVarint)?;
    val = (val << 8) | u64::from(ninth);
    Ok((val, 9))
}

/// Decode a `SQLite` varint interpreted as a two's-complement 64-bit signed integer.
#[allow(clippy::cast_possible_wrap)]
pub fn decode_varint_i64(bytes: &[u8]) -> Result<(i64, usize)> {
    let (raw, len) = decode_varint(bytes)?;
    Ok((raw as i64, len))
}
