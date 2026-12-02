// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `ThunderScan` 4-bit grayscale RLE decode-only codec (`COMPRESSION_THUNDERSCAN = 32809`).

use crate::common::{Result, TiffError, compression};

use crate::codecs::{Codec, CodecParams};

const THUNDER_RUN: u8 = 0x00;
const THUNDER_2BITDELTAS: u8 = 0x40;
const THUNDER_3BITDELTAS: u8 = 0x80;

const DELTA2_SKIP: u8 = 2;
const DELTA3_SKIP: u8 = 4;

const TWO_BIT_DELTAS: [i8; 4] = [0, 1, 0, -1];
const THREE_BIT_DELTAS: [i8; 8] = [0, 1, 2, 3, 0, -3, -2, -1];

#[inline]
fn write_nibble(row: &mut [u8], npixels: &mut usize, pixel: u8) {
    let idx = *npixels;
    let nibble = pixel & 0x0f;
    if idx & 1 == 0 {
        row[idx >> 1] = nibble << 4;
    } else {
        row[idx >> 1] |= nibble;
    }
    *npixels = idx + 1;
}

/// Decodes `ThunderScan` 4-bit RLE compressed scanlines from `input` into `output`.
pub fn decode_thunderscan(
    input: &[u8],
    output: &mut [u8],
    row_bytes: usize,
    row_pixels: u32,
) -> Result<usize> {
    if row_bytes == 0 && !output.is_empty() {
        return Err(TiffError::InvalidDimensions(String::from(
            "ThunderDecode: row_bytes must be non-zero for non-empty output",
        )));
    }
    if output.is_empty() {
        return Ok(0);
    }
    if !output.len().is_multiple_of(row_bytes) {
        return Err(TiffError::InvalidDimensions(format!(
            "ThunderDecode: output length {} is not a multiple of row_bytes {row_bytes}",
            output.len()
        )));
    }
    #[cfg(target_pointer_width = "64")]
    let max_pixels = row_pixels as usize;
    #[cfg(not(target_pointer_width = "64"))]
    let max_pixels =
        usize::try_from(row_pixels).map_err(|_| TiffError::Overflow("ThunderDecode row_pixels"))?;
    if max_pixels > row_bytes.saturating_mul(2) {
        return Err(TiffError::InvalidDimensions(format!(
            "ThunderDecode: row_pixels {max_pixels} exceeds row_bytes {row_bytes} capacity"
        )));
    }

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let used_bytes = max_pixels.div_ceil(2);

    while out_pos < output.len() {
        let row = &mut output[out_pos..out_pos + row_bytes];
        if row_bytes > used_bytes {
            row[used_bytes..].fill(0);
        }
        let mut npixels = 0usize;
        let mut last_pixel: u8 = 0;

        while npixels < max_pixels {
            let Some(&n) = input.get(in_pos) else {
                return Err(TiffError::CodecError(String::from(
                    "ThunderDecode: not enough data for scanline",
                )));
            };
            in_pos += 1;

            let data = n & 0x3f;
            match n & 0xC0 {
                THUNDER_RUN => {
                    let count = usize::from(data);
                    let target = npixels + count;
                    if target > max_pixels {
                        return Err(TiffError::CodecError(format!(
                            "ThunderDecode: decoded pixels ({target}) exceed scanline width {max_pixels}"
                        )));
                    }
                    if count > 0 {
                        let nib = last_pixel & 0x0f;
                        if (npixels & 1) != 0 {
                            row[npixels >> 1] |= nib;
                            npixels += 1;
                        }
                        let rem = target - npixels;
                        let full_bytes = rem >> 1;
                        if full_bytes > 0 {
                            let packed = (nib << 4) | nib;
                            let start_b = npixels >> 1;
                            row[start_b..start_b + full_bytes].fill(packed);
                            npixels += full_bytes * 2;
                        }
                        if npixels < target {
                            row[npixels >> 1] = nib << 4;
                            npixels += 1;
                        }
                    }
                }
                THUNDER_2BITDELTAS => {
                    let d0 = (data >> 4) & 0x03;
                    if d0 != DELTA2_SKIP {
                        last_pixel = (last_pixel.cast_signed() + TWO_BIT_DELTAS[usize::from(d0)])
                            .cast_unsigned()
                            & 0x0f;
                        write_nibble(row, &mut npixels, last_pixel);
                    }
                    let d1 = (data >> 2) & 0x03;
                    if d1 != DELTA2_SKIP {
                        last_pixel = (last_pixel.cast_signed() + TWO_BIT_DELTAS[usize::from(d1)])
                            .cast_unsigned()
                            & 0x0f;
                        if npixels < max_pixels {
                            write_nibble(row, &mut npixels, last_pixel);
                        }
                    }
                    let d2 = data & 0x03;
                    if d2 != DELTA2_SKIP {
                        last_pixel = (last_pixel.cast_signed() + TWO_BIT_DELTAS[usize::from(d2)])
                            .cast_unsigned()
                            & 0x0f;
                        if npixels < max_pixels {
                            write_nibble(row, &mut npixels, last_pixel);
                        }
                    }
                }
                THUNDER_3BITDELTAS => {
                    let d0 = (data >> 3) & 0x07;
                    if d0 != DELTA3_SKIP {
                        last_pixel = (last_pixel.cast_signed() + THREE_BIT_DELTAS[usize::from(d0)])
                            .cast_unsigned()
                            & 0x0f;
                        write_nibble(row, &mut npixels, last_pixel);
                    }
                    let d1 = data & 0x07;
                    if d1 != DELTA3_SKIP {
                        last_pixel = (last_pixel.cast_signed() + THREE_BIT_DELTAS[usize::from(d1)])
                            .cast_unsigned()
                            & 0x0f;
                        if npixels < max_pixels {
                            write_nibble(row, &mut npixels, last_pixel);
                        }
                    }
                }
                _ => {
                    // THUNDER_RAW (0xC0): 4-bit literal pixel in low nibble (`npixels < max_pixels` holds).
                    last_pixel = n & 0x0f;
                    write_nibble(row, &mut npixels, last_pixel);
                }
            }
        }

        out_pos += row_bytes;
    }

    Ok(out_pos)
}

/// `ThunderScan` 4-bit RLE decode-only TIFF codec (`COMPRESSION_THUNDERSCAN = 32809`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ThunderScanCodec {
    decode_ready: bool,
    row_bytes: usize,
    row_pixels: u32,
}

impl ThunderScanCodec {
    /// Creates a new `ThunderScanCodec` instance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decode_ready: false,
            row_bytes: 0,
            row_pixels: 0,
        }
    }
}

impl Codec for ThunderScanCodec {
    fn name(&self) -> &'static str {
        "ThunderScan"
    }

    fn scheme(&self) -> u16 {
        compression::THUNDERSCAN
    }

    fn is_encode_supported(&self) -> bool {
        false
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        if params.bits_per_sample != 4 {
            return Err(TiffError::CodecError(format!(
                "ThunderSetupDecode: requires 4-bit data, got {}",
                params.bits_per_sample
            )));
        }
        if params.row_samples_per_pixel() != 1 {
            return Err(TiffError::CodecError(format!(
                "ThunderSetupDecode: requires 1 sample per strip plane, got {}",
                params.row_samples_per_pixel()
            )));
        }
        let expected_row_bytes = params.computed_row_bytes()?;
        let row_bytes = if params.row_bytes > 0 {
            params.row_bytes
        } else {
            expected_row_bytes
        };
        if row_bytes != expected_row_bytes {
            return Err(TiffError::InvalidDimensions(format!(
                "ThunderSetupDecode: row_bytes {row_bytes} does not match expected {expected_row_bytes}"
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
                "ThunderScanCodec::setup_decode must be called before decoding",
            )));
        }
        params.check_decompression_budget(input.len(), output.len())?;
        decode_thunderscan(input, output, self.row_bytes, self.row_pixels)
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    }

    fn pre_encode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        _input: &[u8],
        _output: &mut Vec<u8>,
    ) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Err(TiffError::UnsupportedCodec(compression::THUNDERSCAN))
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.row_bytes = 0;
        self.row_pixels = 0;
    }
}
