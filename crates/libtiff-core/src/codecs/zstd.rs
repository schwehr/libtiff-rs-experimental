// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Zstandard (`Compression = 50000`) codec adapter backed by `zstd-rs`.

use std::io::Read;
use std::sync::Arc;

use crate::codec_bridge::{CodecOptionValue, OutputBudgetGuard, RasterCodec};
use crate::codecs::{Codec, CodecParams};
use crate::common::{OwnedAllocReservation, Result, TiffError, compression};
use crate::tags::tag_ids;
use zstd_rs::{
    DEFAULT_MAX_WINDOW_SIZE, Decoder, MAX_COMPRESSION_LEVEL, MIN_COMPRESSION_LEVEL, compress,
    decompress_into,
};

use super::{lift_codec, req_i32};

/// Default `TIFFTAG_ZSTD_LEVEL` matching C `libtiff` `tif_zstd.c` (`9`).
pub const DEFAULT_TIFF_ZSTD_LEVEL: i32 = 9;

/// Pure-Rust `ZSTD` (`Compression = 50000`) TIFF raster codec.
#[derive(Debug, Clone)]
pub struct ZstdCodec {
    level: i32,
}

impl Default for ZstdCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdCodec {
    /// Creates a `ZSTD` codec with default level (`9`, matching C `libtiff`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level: DEFAULT_TIFF_ZSTD_LEVEL,
        }
    }

    fn validate_level(level: i32) -> Result<i32> {
        if !(MIN_COMPRESSION_LEVEL..=MAX_COMPRESSION_LEVEL).contains(&level) {
            return Err(TiffError::InvalidParameter(format!(
                "TIFFTAG_ZSTD_LEVEL {level} outside valid range {MIN_COMPRESSION_LEVEL}..={MAX_COMPRESSION_LEVEL}"
            )));
        }
        Ok(level)
    }
}

impl Codec for ZstdCodec {
    fn name(&self) -> &'static str {
        "ZSTD"
    }

    fn scheme(&self) -> u16 {
        compression::ZSTD
    }

    fn supports_predictor(&self) -> bool {
        true
    }

    fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_decode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Ok(())
    }

    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let tracker = params.resolve_with_decompression_budget(input.len(), output.len())?;
        let mem_cap = [
            params.open_options.max_single_mem_alloc,
            params.open_options.max_cumulated_mem_alloc,
            tracker.remaining_cumulated(),
        ]
        .into_iter()
        .flatten()
        .min();
        let max_window = mem_cap.map_or(DEFAULT_MAX_WINDOW_SIZE, |cap| {
            DEFAULT_MAX_WINDOW_SIZE.min(cap)
        });
        let row_bytes = params.effective_row_bytes().unwrap_or(0);
        let is_row_aligned =
            !output.is_empty() && row_bytes > 0 && output.len().is_multiple_of(row_bytes);

        // Zero-allocation fast path when window cap allows default limit and stream fits output.
        if max_window >= DEFAULT_MAX_WINDOW_SIZE
            && let Ok(n) = decompress_into(input, output)
        {
            return Ok(n);
        }

        let full_strip_len = if !params.is_tiled && is_row_aligned {
            let max_rows = if params.rows_per_strip == 0 || params.rows_per_strip == u32::MAX {
                params.image_length
            } else {
                params.rows_per_strip.min(params.image_length)
            };
            (max_rows as usize)
                .saturating_mul(row_bytes)
                .max(output.len())
        } else {
            output.len()
        };
        if !is_row_aligned {
            let mut temp_guard = OwnedAllocReservation::zero(Arc::clone(&tracker));
            if tracker.is_capped() {
                temp_guard.resize(output.len() as u64)?;
            }
            let opts = zstd_rs::DecompressOptions {
                max_window_size: max_window,
                max_output_size: Some(output.len()),
                ..zstd_rs::DecompressOptions::default()
            };
            let decoded = lift_codec(
                zstd_rs::decompress_with_options(input, opts),
                "zstd-rs decode",
            )?;
            output[..decoded.len()].copy_from_slice(&decoded);
            return Ok(decoded.len());
        }

        if full_strip_len > output.len() {
            params.check_decompression_budget(input.len(), full_strip_len)?;
        }
        let mut reader = Decoder::new(input)
            .with_max_window_size(max_window)
            .with_max_output_size(Some(full_strip_len));
        let mut total = 0usize;
        while total < output.len() {
            let n = lift_codec(reader.read(&mut output[total..]), "zstd-rs decode")?;
            if n == 0 {
                break;
            }
            total += n;
        }
        if total == output.len() {
            // Always probe 1 extra byte when `output` is full so streaming Decoder drains and
            // verifies any trailing XXH64 checksum and enforces `max_output_size`.
            let mut probe = [0u8; 1];
            let _extra_bytes = lift_codec(reader.read(&mut probe), "zstd-rs decode")?;
        }
        Ok(total)
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_encode(&mut self, _params: &CodecParams, _sample_plane: u16) -> Result<()> {
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let tracker = params.resolved_tracker()?;
        let mut out_guard =
            OutputBudgetGuard::new(Arc::clone(&tracker), params.alloc_tracker.is_some(), output)?;
        let zstd_bound = input
            .len()
            .saturating_add(input.len() >> 8)
            .saturating_add(64);
        let mut temp_guard = OwnedAllocReservation::zero(Arc::clone(&tracker));
        if tracker.is_capped() {
            temp_guard.resize(zstd_bound as u64)?;
        }
        let encoded = lift_codec(compress(input, self.level), "zstd-rs encode")?;
        if tracker.is_capped() {
            temp_guard.resize(encoded.len() as u64)?;
        }
        out_guard.reserve_exact(output, encoded.len())?;
        output.extend_from_slice(&encoded);
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {}
}

impl RasterCodec for ZstdCodec {
    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        if tag == tag_ids::ZSTD_LEVEL {
            let level = req_i32(value, "TIFFTAG_ZSTD_LEVEL")?;
            self.level = Self::validate_level(level)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        (tag == tag_ids::ZSTD_LEVEL).then_some(CodecOptionValue::I32(self.level))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_rejects_corrupt_or_truncated_xxh64_checksum() {
        let params = CodecParams::for_strip(compression::ZSTD, 16, 1, 8, 1).unwrap();
        let src: Vec<u8> = (0..16u8).collect();
        let enc = zstd_rs::compress_with_options(
            &src,
            zstd_rs::CompressOptions {
                level: 3,
                checksum: true,
                ..zstd_rs::CompressOptions::default()
            },
        )
        .unwrap();

        let mut codec = ZstdCodec::new();
        codec.setup_decode(&params).unwrap();

        let mut flipped = enc.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        let mut out = vec![0u8; src.len()];
        assert!(
            codec
                .decode_strip_or_tile(&params, &flipped, &mut out)
                .is_err()
        );

        let truncated = &enc[..enc.len() - 2];
        assert!(
            codec
                .decode_strip_or_tile(&params, truncated, &mut out)
                .is_err()
        );
    }

    #[test]
    fn zstd_partial_final_strip_verifies_xxh64_under_window_cap() {
        // ImageLength=5 with RowsPerStrip=4 yields a 1-row partial final strip (16 bytes vs 64 full strip).
        let mut params = CodecParams::for_strip(compression::ZSTD, 16, 5, 8, 1).unwrap();
        params.rows_per_strip = 4;
        // Force streaming Decoder path by setting max_single_mem_alloc below DEFAULT_MAX_WINDOW_SIZE.
        params.open_options.max_single_mem_alloc = Some(64 * 1024);

        let src: Vec<u8> = (0..16u8).collect();
        let enc = zstd_rs::compress_with_options(
            &src,
            zstd_rs::CompressOptions {
                level: 3,
                checksum: true,
                ..zstd_rs::CompressOptions::default()
            },
        )
        .unwrap();

        let mut codec = ZstdCodec::new();
        codec.setup_decode(&params).unwrap();
        let mut out = vec![0u8; src.len()];
        assert_eq!(
            codec.decode_strip_or_tile(&params, &enc, &mut out).unwrap(),
            src.len()
        );
        assert_eq!(out, src);

        let mut bad = enc.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(codec.decode_strip_or_tile(&params, &bad, &mut out).is_err());

        let trunc = &enc[..enc.len() - 2];
        assert!(
            codec
                .decode_strip_or_tile(&params, trunc, &mut out)
                .is_err()
        );

        // Encode honors capped OpenOptions before allocating output.
        let mut tiny = params.clone();
        tiny.open_options.max_single_mem_alloc = Some(16);
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &tiny,
            &src,
            &mut Vec::new(),
        ));
    }

    #[test]
    fn zstd_oversized_strip_partial_extra_non_aligned_and_options() {
        let mut codec = ZstdCodec::new();
        assert_eq!(
            codec.get_option(tag_ids::ZSTD_LEVEL),
            Some(CodecOptionValue::I32(DEFAULT_TIFF_ZSTD_LEVEL))
        );
        assert_eq!(codec.get_option(tag_ids::COMPRESSION), None);
        assert_eq!(
            codec.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(5)),
            Ok(true)
        );
        assert!(
            codec
                .set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(99))
                .is_err()
        );
        assert_eq!(
            codec.set_option(tag_ids::COMPRESSION, &CodecOptionValue::U32(1)),
            Ok(false)
        );

        let enc_32 = zstd_rs::compress(&[0xABu8; 32], 3).unwrap();

        // Full strip under window cap rejects oversized 32-byte zstd stream into 16-byte strip.
        let mut full_p = CodecParams::for_strip(compression::ZSTD, 16, 1, 8, 1).unwrap();
        full_p.open_options.max_single_mem_alloc = Some(64 * 1024);
        codec.setup_decode(&full_p).unwrap();
        let mut out_16 = [0u8; 16];
        assert!(
            codec
                .decode_strip_or_tile(&full_p, &enc_32, &mut out_16)
                .is_err()
        );

        // Partial final strip (full_strip_len=64 > output.len()=16) allows extra trailing bytes in stream.
        let mut partial_p = CodecParams::for_strip(compression::ZSTD, 16, 5, 8, 1).unwrap();
        partial_p.rows_per_strip = 4;
        partial_p.open_options.max_single_mem_alloc = Some(64 * 1024);
        assert_eq!(
            codec
                .decode_strip_or_tile(&partial_p, &enc_32, &mut out_16)
                .unwrap(),
            16
        );
        assert_eq!(out_16, [0xABu8; 16]);

        // Non-row-aligned output path (!is_row_aligned) under window cap.
        let enc_15 = zstd_rs::compress(&[0x55u8; 15], 3).unwrap();
        let mut out_15 = [0u8; 15];
        assert_eq!(
            codec
                .decode_strip_or_tile(&full_p, &enc_15, &mut out_15)
                .unwrap(),
            15
        );
        assert_eq!(out_15, [0x55u8; 15]);
    }

    #[test]
    fn zstd_budget_error_paths_for_decode_and_encode() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_invalid_param};
        use crate::common::OwnedAllocReservation;

        let mut codec = ZstdCodec::new();
        let enc_15 = zstd_rs::compress(&[0x55u8; 15], 3).unwrap();

        // 1. Non-row-aligned decode temp_guard failure via occupied attached tracker.
        let mut non_aligned_p = CodecParams::for_strip(compression::ZSTD, 16, 1, 8, 1).unwrap();
        non_aligned_p.open_options.max_cumulated_mem_alloc = Some(32);
        let t = non_aligned_p.resolved_tracker().unwrap();
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&t));
        hold.resize(24).unwrap();
        non_aligned_p.alloc_tracker = Some(t);
        codec.setup_decode(&non_aligned_p).unwrap();
        assert_alloc_limit(codec.decode_strip_or_tile(&non_aligned_p, &enc_15, &mut [0u8; 15]));
        drop(hold);

        // 2. Partial strip `full_strip_len > output.len()` budget exceeded.
        let mut partial_p = CodecParams::for_strip(compression::ZSTD, 16, 5, 8, 1).unwrap();
        partial_p.rows_per_strip = 4;
        partial_p.open_options.max_single_mem_alloc = Some(32);
        let enc_16 = zstd_rs::compress(&[0x55u8; 16], 3).unwrap();
        assert_alloc_limit(codec.decode_strip_or_tile(&partial_p, &enc_16, &mut [0u8; 16]));

        // 3. Encode invalid ratio (`resolved_tracker()?`), preallocated output (`OutputBudgetGuard::new`),
        //    invalid compression level (`compress` error), and `out_guard.reserve_exact` failure.
        let mut bad = CodecParams::for_strip(compression::ZSTD, 8, 1, 8, 1).unwrap();
        bad.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.encode_strip_or_tile(&bad, &[0u8; 8], &mut Vec::new()));

        let mut tiny16 = CodecParams::for_strip(compression::ZSTD, 8, 1, 8, 1).unwrap();
        tiny16.open_options.max_single_mem_alloc = Some(16);
        let mut pre_over = Vec::with_capacity(64);
        assert_alloc_limit(codec.encode_strip_or_tile(&tiny16, &[0u8; 8], &mut pre_over));

        let ok_p = CodecParams::for_strip(compression::ZSTD, 8, 1, 8, 1).unwrap();
        let mut cap80 = ok_p;
        cap80.open_options.max_single_mem_alloc = Some(80);
        let mut pre76 = vec![0u8; 76];
        pre76.shrink_to_fit();
        assert_alloc_limit(codec.encode_strip_or_tile(&cap80, &[0x42u8; 8], &mut pre76));
    }
}
