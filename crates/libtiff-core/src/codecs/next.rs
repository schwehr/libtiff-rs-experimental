// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `NeXT` 2-bit grayscale RLE decode-only codec (`COMPRESSION_NEXT = 32766`).

use crate::common::{Result, TiffError, compression};

use crate::codecs::{Codec, CodecParams};

const LITERAL_ROW: u8 = 0x00;
const LITERAL_SPAN: u8 = 0x40;

#[inline]
fn fill_2bit_run(row: &mut [u8], start: usize, end: usize, grey: u8) {
    debug_assert!(start <= end && end <= row.len() * 4);
    if start == end {
        return;
    }
    let packed = grey * 0x55u8;
    let start_byte = start >> 2;
    let end_byte = end >> 2;
    let start_off = start & 3;
    let end_off = end & 3;

    if start_byte == end_byte {
        let top_mask = 0xFFu8 >> (start_off * 2);
        let bot_mask = 0xFFu8 << (8 - end_off * 2);
        let mask = top_mask & bot_mask;
        row[start_byte] = (row[start_byte] & !mask) | (packed & mask);
        return;
    }

    let mut cur = start_byte;
    if start_off != 0 {
        let mask = 0xFFu8 >> (start_off * 2);
        row[cur] = (row[cur] & !mask) | (packed & mask);
        cur += 1;
    }
    if cur < end_byte {
        row[cur..end_byte].fill(packed);
    }
    if end_off != 0 {
        let mask = 0xFFu8 << (8 - end_off * 2);
        row[end_byte] = (row[end_byte] & !mask) | (packed & mask);
    }
}

/// Decodes `NeXT` 2-bit RLE compressed rows from `input` into `output`.
///
/// Each row is `row_bytes` bytes wide covering `row_pixels` 2-bit gray pixels packed
/// MSB-first (`4` pixels per byte). Supports `LITERALROW` (`0x00`), `LITERALSPAN`
/// (`0x40` + `u16` offset + `u16` count), and 2-bit `(grey << 6) | count` RLE runs.
pub fn decode_next(
    input: &[u8],
    output: &mut [u8],
    row_bytes: usize,
    row_pixels: u32,
) -> Result<usize> {
    if row_bytes == 0 && !output.is_empty() {
        return Err(TiffError::InvalidDimensions(String::from(
            "NeXTDecode: row_bytes must be non-zero for non-empty output",
        )));
    }
    if output.is_empty() {
        return Ok(0);
    }
    if !output.len().is_multiple_of(row_bytes) {
        return Err(TiffError::InvalidDimensions(format!(
            "NeXTDecode: output length {} is not a multiple of row_bytes {row_bytes}",
            output.len()
        )));
    }
    #[cfg(target_pointer_width = "64")]
    let max_pixels = row_pixels as usize;
    #[cfg(not(target_pointer_width = "64"))]
    let max_pixels =
        usize::try_from(row_pixels).map_err(|_| TiffError::Overflow("NeXTDecode row_pixels"))?;
    let padded_pixels = row_bytes.saturating_mul(4);
    if max_pixels > padded_pixels {
        return Err(TiffError::InvalidDimensions(format!(
            "NeXTDecode: row_pixels {max_pixels} exceeds row_bytes {row_bytes} capacity"
        )));
    }

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;

    while out_pos < output.len() {
        if in_pos >= input.len() {
            if out_pos > 0 {
                // Match LibTIFF NeXTDecode: EOF between scanlines fills remaining rows with 0xFF.
                output[out_pos..].fill(0xff);
                return Ok(output.len());
            }
            return Err(TiffError::CodecError(String::from(
                "NeXTDecode: unexpected EOF reading row header",
            )));
        }
        let row = &mut output[out_pos..out_pos + row_bytes];
        let first = input[in_pos];
        in_pos += 1;

        match first {
            LITERAL_ROW => {
                let Some(raw) = input.get(in_pos..).and_then(|s| s.get(..row_bytes)) else {
                    return Err(TiffError::CodecError(String::from(
                        "NeXTDecode: truncated LITERALROW data",
                    )));
                };
                row.copy_from_slice(raw);
                in_pos += row_bytes;
            }
            LITERAL_SPAN => {
                let Some(hdr) = input.get(in_pos..).and_then(|s| s.get(..4)) else {
                    return Err(TiffError::CodecError(String::from(
                        "NeXTDecode: truncated LITERALSPAN header",
                    )));
                };
                in_pos += 4;
                let off = usize::from(u16::from_be_bytes([hdr[0], hdr[1]]));
                let span_len = usize::from(u16::from_be_bytes([hdr[2], hdr[3]]));
                let span_end = off + span_len;
                if span_end > row_bytes {
                    return Err(TiffError::CodecError(format!(
                        "NeXTDecode: LITERALSPAN ({off} + {span_len}) exceeds row_bytes {row_bytes}"
                    )));
                }
                let Some(span_data) = input.get(in_pos..).and_then(|s| s.get(..span_len)) else {
                    return Err(TiffError::CodecError(String::from(
                        "NeXTDecode: truncated LITERALSPAN payload",
                    )));
                };
                row.fill(0xff);
                row[off..span_end].copy_from_slice(span_data);
                in_pos += span_len;
            }
            mut code => {
                let mut npixels = 0usize;
                loop {
                    let grey = (code >> 6) & 0x03;
                    let run = usize::from(code & 0x3f);
                    let target = npixels.saturating_add(run);
                    // Match LibTIFF NeXTDecode: clamp RLE runs exceeding imagewidth rather than failing.
                    let clamped_end = target.min(max_pixels);
                    fill_2bit_run(row, npixels, clamped_end, grey);
                    npixels = clamped_end;
                    if npixels >= max_pixels {
                        if max_pixels < padded_pixels {
                            fill_2bit_run(row, max_pixels, padded_pixels, 0);
                        }
                        break;
                    }
                    let Some(&next_code) = input.get(in_pos) else {
                        return Err(TiffError::CodecError(String::from(
                            "NeXTDecode: truncated RLE scanline",
                        )));
                    };
                    in_pos += 1;
                    code = next_code;
                }
            }
        }

        out_pos += row_bytes;
    }

    Ok(out_pos)
}

/// `NeXT` 2-bit RLE decode-only TIFF codec (`COMPRESSION_NEXT = 32766`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NextCodec {
    decode_ready: bool,
    row_bytes: usize,
    row_pixels: u32,
}

impl NextCodec {
    /// Creates a new `NextCodec` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decode_ready: false,
            row_bytes: 0,
            row_pixels: 0,
        }
    }
}

impl Codec for NextCodec {
    fn name(&self) -> &'static str {
        "NeXT"
    }

    fn scheme(&self) -> u16 {
        compression::NEXT
    }

    fn is_encode_supported(&self) -> bool {
        false
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        if params.bits_per_sample != 2 {
            return Err(TiffError::CodecError(format!(
                "NeXTPreDecode: requires 2-bit data, got {}",
                params.bits_per_sample
            )));
        }
        if params.row_samples_per_pixel() != 1 {
            return Err(TiffError::CodecError(format!(
                "NeXTPreDecode: requires 1 sample per strip plane, got {}",
                params.row_samples_per_pixel()
            )));
        }
        let expected_row_bytes = params.computed_row_bytes()?;
        let row_bytes = params.effective_row_bytes()?;
        if row_bytes != expected_row_bytes {
            return Err(TiffError::InvalidDimensions(format!(
                "NeXTPreDecode: row_bytes {row_bytes} does not match expected {expected_row_bytes}"
            )));
        }
        self.row_bytes = row_bytes;
        self.row_pixels = params.effective_row_width();
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(TiffError::InvalidParameter(String::from(
                "NextCodec::setup_decode must be called before decoding",
            )));
        }
        params.check_decompression_budget(input.len(), output.len())?;
        decode_next(input, output, self.row_bytes, self.row_pixels)
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    }

    fn pre_encode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        _input: &[u8],
        _output: &mut Vec<u8>,
    ) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::NEXT))
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.row_bytes = 0;
        self.row_pixels = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_rle_run_exceeding_padded_width_clamps_like_libtiff() {
        // width = 5 pixels -> row_bytes = 2 (padded_pixels = 8), RLE run of 10 with grey=2 (0b10).
        let input = [(0b10_u8 << 6) | 0x0A_u8];
        let mut out = [0xAAu8; 2];
        let n = decode_next(&input, &mut out, 2, 5).unwrap();
        assert_eq!(n, 2);
        // Pixels 0..4 are grey=2 (10_10_10_10 = 0xAA), pixel 4 is grey=2 (10_00_00_00 = 0x80).
        assert_eq!(out, [0xAA, 0x80]);

        // Byte-aligned width = 4 (padded_pixels = 4) with run=9 clamps to 4.
        let mut out_aligned = [0u8; 1];
        let n2 = decode_next(&[(0b11_u8 << 6) | 0x09_u8], &mut out_aligned, 1, 4).unwrap();
        assert_eq!(n2, 1);
        assert_eq!(out_aligned, [0xFF]);
    }
}
