// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust PDF/PostScript stream filters (`/FlateDecode`, `/DCTDecode`, `/ASCII85Decode`,
//! `/ASCIIHexDecode`, `/RunLengthDecode`).

use std::sync::Arc;

use crate::common::{
    AllocTracker, DEFAULT_CLI_MAX_MEM_BYTES, OwnedAllocReservation, TrackedVec, map_io_err,
    reserve_tracked_bytes,
};

struct TrackedBufOut {
    buf: Vec<u8>,
    res: Option<OwnedAllocReservation>,
}

impl TrackedBufOut {
    fn with_capacity(
        tracker: Option<&Arc<AllocTracker>>,
        cap: Option<usize>,
        overflow_msg: &str,
    ) -> Result<Self, String> {
        let Some(cap) = cap else {
            return Err(overflow_msg.to_owned());
        };
        let bytes_u64 = u64::try_from(cap).unwrap_or(u64::MAX);
        let res = reserve_tracked_bytes(tracker, bytes_u64)?;
        let mut buf = Vec::new();
        if buf.try_reserve_exact(cap).is_err() {
            return Err(format!("allocation of {cap} bytes failed"));
        }
        Ok(Self { buf, res })
    }

    fn into_tracked(self) -> TrackedVec {
        TrackedVec::from_parts(self.buf, self.res.map(Arc::new))
    }
}

/// Compresses `data` into a standard RFC 1950 zlib stream (`/FlateDecode`) via
/// `libtiff-core`'s `DeflateCodec` (`LibdeflateCompressor`).
pub fn zlib_compress(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    use libtiff_core::{Codec, CodecParams, DeflateCodec, OpenOptions, compression};
    let mut codec = DeflateCodec::adobe_deflate();
    let open_options = if tracker.is_some() {
        OpenOptions::default()
    } else {
        OpenOptions {
            max_single_mem_alloc: Some(DEFAULT_CLI_MAX_MEM_BYTES),
            max_cumulated_mem_alloc: Some(DEFAULT_CLI_MAX_MEM_BYTES),
            ..OpenOptions::default()
        }
    };
    let params = CodecParams {
        compression: compression::ADOBE_DEFLATE,
        open_options,
        alloc_tracker: tracker.cloned(),
        ..CodecParams::default()
    };
    let mut out = Vec::new();
    codec
        .encode_strip_or_tile(&params, data, &mut out)
        .map_err(|e| format!("zlib compression failed: {e}"))?;
    drop(codec);
    let bytes_u64 = u64::try_from(out.len()).unwrap_or(u64::MAX);
    let res = reserve_tracked_bytes(tracker, bytes_u64)?.map(Arc::new);
    Ok(TrackedVec::from_parts(out, res))
}

const BASE85_PAIRS: [[u8; 2]; 7225] = {
    let mut t = [[0u8; 2]; 7225];
    let mut i = 0usize;
    while i < 7225 {
        #[allow(clippy::cast_possible_truncation)]
        {
            t[i] = [(i / 85) as u8 + b'!', (i % 85) as u8 + b'!'];
        }
        i += 1;
    }
    t
};

#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::inline_always)]
fn encode_ascii85_u32(val: u32) -> [u8; 5] {
    let q = val / 7225;
    let r = (val - q * 7225) as usize;
    let d0 = q / 7225;
    let m = (q - d0 * 7225) as usize;
    let p12 = BASE85_PAIRS[m];
    let p34 = BASE85_PAIRS[r];
    [d0 as u8 + b'!', p12[0], p12[1], p34[0], p34[1]]
}

/// Encodes `data` into PostScript ASCII85 (`~>` terminated, wrapped at 72 chars).
pub fn ascii85_encode(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    let n_chunks = data.len() / 4;
    let rem_len = data.len() % 4;
    let digits_est = n_chunks
        .checked_mul(5)
        .and_then(|c| c.checked_add(if rem_len > 0 { rem_len + 1 } else { 0 }))
        .and_then(|c| c.checked_add(c / 72 + 4));
    let mut out =
        TrackedBufOut::with_capacity(tracker, digits_est, "ASCII85 output size overflows usize")?;
    ascii85_write(data, &mut out.buf)?;
    Ok(out.into_tracked())
}

/// Streams PostScript ASCII85 (`~>` terminated, wrapped at 72 chars) directly to `out`.
pub fn ascii85_write(data: &[u8], out: &mut dyn std::io::Write) -> Result<(), String> {
    let mut stage = [0u8; 16_384];
    let mut sp = 0usize;
    let mut rem_col = 72usize;

    let chunks = data.chunks_exact(4);
    let rem = chunks.remainder();
    for chunk in chunks {
        if sp >= 16_360 {
            map_io_err("write error", out.write_all(&stage[..sp]))?;
            sp = 0;
        }
        let val = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if val == 0 {
            stage[sp] = b'z';
            sp += 1;
            rem_col -= 1;
            if rem_col == 0 {
                stage[sp] = b'\n';
                sp += 1;
                rem_col = 72;
            }
            continue;
        }
        let d = encode_ascii85_u32(val);
        if rem_col >= 5 {
            stage[sp..sp + 5].copy_from_slice(&d);
            sp += 5;
            rem_col -= 5;
            if rem_col == 0 {
                stage[sp] = b'\n';
                sp += 1;
                rem_col = 72;
            }
        } else {
            stage[sp..sp + rem_col].copy_from_slice(&d[..rem_col]);
            stage[sp + rem_col] = b'\n';
            let rest = 5 - rem_col;
            stage[sp + rem_col + 1..sp + 6].copy_from_slice(&d[rem_col..]);
            sp += 6;
            rem_col = 72 - rest;
        }
    }
    if !rem.is_empty() {
        let mut block = [0u8; 4];
        block[..rem.len()].copy_from_slice(rem);
        let d = encode_ascii85_u32(u32::from_be_bytes(block));
        for &ch in &d[..=rem.len()] {
            stage[sp] = ch;
            sp += 1;
            rem_col -= 1;
            if rem_col == 0 {
                stage[sp] = b'\n';
                sp += 1;
                rem_col = 72;
            }
        }
    }
    stage[sp..sp + 3].copy_from_slice(b"~>\n");
    sp += 3;
    map_io_err("write error", out.write_all(&stage[..sp]))
}

fn ascii_hex_inner(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
    eod: bool,
) -> Result<TrackedVec, String> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let extra = if eod { 2 } else { 0 };
    let cap = data
        .len()
        .checked_mul(2)
        .and_then(|n| n.checked_add(data.len().div_ceil(36)))
        .and_then(|n| n.checked_add(extra));
    let mut out =
        TrackedBufOut::with_capacity(tracker, cap, "ASCIIHex output size overflows usize")?;
    for (idx, &b) in data.iter().enumerate() {
        out.buf.push(HEX[usize::from(b >> 4)]);
        out.buf.push(HEX[usize::from(b & 0x0F)]);
        if (idx + 1).is_multiple_of(36) {
            out.buf.push(b'\n');
        }
    }
    if !data.len().is_multiple_of(36) {
        out.buf.push(b'\n');
    }
    if eod {
        out.buf.extend_from_slice(b">\n");
    }
    Ok(out.into_tracked())
}

/// Encodes `data` into lowercase ASCII hex wrapped at 72 hex digits (without `>` EOD).
pub fn ascii_hex_raw(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    ascii_hex_inner(data, tracker, false)
}

/// Encodes `data` into PostScript `ASCIIHex` (`>` terminated, wrapped at 72 hex digits).
pub fn ascii_hex_encode(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    ascii_hex_inner(data, tracker, true)
}

/// Encodes `data` using PostScript Level 2 `/RunLengthDecode` framing (`0x80` EOD).
#[allow(clippy::cast_possible_truncation)]
pub fn rle_encode_ps(
    data: &[u8],
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    let cap = data
        .len()
        .checked_add(data.len().div_ceil(128))
        .and_then(|n| n.checked_add(2));
    let mut out = TrackedBufOut::with_capacity(tracker, cap, "RLE output size overflows usize")?;
    let mut i = 0usize;
    while i < data.len() {
        let mut run = 1usize;
        while i + run < data.len() && run < 128 && data[i + run] == data[i] {
            run += 1;
        }
        if run >= 3 {
            out.buf.push((257 - run) as u8);
            out.buf.push(data[i]);
            i += run;
        } else {
            let start = i;
            let mut lit = 0usize;
            while i < data.len() && lit < 128 {
                if i + 2 < data.len() && data[i] == data[i + 1] && data[i] == data[i + 2] && lit > 0
                {
                    break;
                }
                i += 1;
                lit += 1;
            }
            out.buf.push((lit - 1) as u8);
            out.buf.extend_from_slice(&data[start..start + lit]);
        }
    }
    out.buf.push(128);
    Ok(out.into_tracked())
}

/// Encodes an 8-bit `1` (Gray), `3` (RGB -> YCbCr), or `4` (CMYK) image into baseline JPEG (`SOF0`).
pub fn jpeg_encode_baseline(
    pixels: &[u8],
    width: u32,
    height: u32,
    components: u8,
    quality: i32,
    tracker: Option<&Arc<AllocTracker>>,
) -> Result<TrackedVec, String> {
    if width == 0 || height == 0 || width > 65_535 || height > 65_535 {
        return Err(format!(
            "JPEG dimensions {width}x{height} exceed baseline SOF0 limits (1..=65535)"
        ));
    }
    let cs = match components {
        1 => jpeg_rs::ColorSpace::Grayscale,
        3 => jpeg_rs::ColorSpace::YCbCr,
        4 => jpeg_rs::ColorSpace::Cmyk,
        _ => return Err(format!("unsupported JPEG component count: {components}")),
    };
    let max_out_u64 = match tracker {
        Some(t) => t.remaining_cumulated().unwrap_or(DEFAULT_CLI_MAX_MEM_BYTES),
        None => DEFAULT_CLI_MAX_MEM_BYTES,
    };
    if max_out_u64 == 0 {
        return Err(String::from(
            "allocation limit exceeded: no memory budget remaining for JPEG output",
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let qual = quality.clamp(1, 100) as u8;
    let config = jpeg_rs::EncodeConfig::new(width, height, cs)
        .with_quality(qual)
        .with_optimize_huffman(false)
        .with_max_output_bytes(Some(usize::try_from(max_out_u64).unwrap_or(usize::MAX)));
    let encoded =
        jpeg_rs::encode_u8(pixels, &config).map_err(|e| format!("JPEG encode failed: {e}"))?;
    let bytes_u64 = u64::try_from(encoded.len()).unwrap_or(u64::MAX);
    let res = reserve_tracked_bytes(tracker, bytes_u64)?.map(Arc::new);
    Ok(TrackedVec::from_parts(encoded, res))
}
