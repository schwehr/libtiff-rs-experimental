// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Deflate (`Compression = 8` `AdobeDeflate`, `Compression = 32946` legacy `Deflate`)
//! codec adapter backed by `deflate-rs`.

use std::sync::Arc;

use crate::codec_bridge::{CodecOptionValue, OutputBudgetGuard, RasterCodec, TrackedSlot};
use crate::codecs::{Codec, CodecParams};
use crate::common::{AllocTracker, OwnedAllocReservation, Result, TiffError, compression};
use crate::tags::tag_ids;
use deflate_rs::{
    Flush, LibdeflateCompressor, LibdeflateDecompressor, StreamStatus, Z_DEFAULT_COMPRESSION,
    ZlibDecoder, ZlibEncoder,
};

use super::{lift_codec, map_codec_err, req_i32};

/// Sub-codec selector matching `TIFFTAG_DEFLATE_SUBCODEC` (`DEFLATE_SUBCODEC_ZLIB = 0`).
pub const DEFLATE_SUBCODEC_ZLIB: i32 = 0;

/// Sub-codec selector matching `TIFFTAG_DEFLATE_SUBCODEC` (`DEFLATE_SUBCODEC_LIBDEFLATE = 1`).
pub const DEFLATE_SUBCODEC_LIBDEFLATE: i32 = 1;

/// Conservative tracked byte charges for persistent `deflate-rs` state.
const LIBDEFLATE_COMPRESSOR_BYTES: u64 = 900 * 1024;
const LIBDEFLATE_DECOMPRESSOR_BYTES: u64 = 32 * 1024;
const ZLIB_DECODER_WINDOW_BYTES: u64 = 74_240;
const ZLIB_DECODER_TABLES_BYTES: u64 = 37_376;

/// Per-allocation scratch/state slots inside `deflate_rs::ZlibEncoder` (`DeflateEngine` + `BitWriter`).
pub(crate) const DEFLATE_ZLIB_ENGINE_SLOTS: [usize; 7] = [
    131_072, // block_raw (128 KiB, doubles for input > 131_072)
    131_072, // tokens (64 KiB, can double across lazy-match flush boundary)
    196_864, // BitWriter::buf worst-case growth on mixed/incompressible input
    86_016,  // BlockEmitScratch + Box<DeflateEngine>
    65_536,  // window
    65_536,  // head
    65_536,  // prev
];

/// Pure-Rust `AdobeDeflate` (`8`) and legacy `Deflate` (`32946`) TIFF raster codec.
pub struct DeflateCodec {
    scheme: u16,
    name: &'static str,
    quality: i32,
    subcodec: i32,
    compressor: Option<LibdeflateCompressor>,
    compressor_res: TrackedSlot,
    decompressor: Option<LibdeflateDecompressor>,
    decompressor_res: TrackedSlot,
    zlib_decoder: Option<ZlibDecoder>,
    zlib_decoder_res: TrackedSlot,
    zlib_decoder_tables_res: TrackedSlot,
    scratch: Vec<u8>,
    scratch_res: TrackedSlot,
}

impl core::fmt::Debug for DeflateCodec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeflateCodec")
            .field("scheme", &self.scheme)
            .field("name", &self.name)
            .field("quality", &self.quality)
            .field("subcodec", &self.subcodec)
            .finish_non_exhaustive()
    }
}

impl DeflateCodec {
    /// Creates an `AdobeDeflate` (`Compression = 8`) codec with `libtiff` defaults
    /// (`ZIPQUALITY = -1`, `DEFLATE_SUBCODEC = 1` [`DEFLATE_SUBCODEC_LIBDEFLATE`]).
    #[must_use]
    pub const fn adobe_deflate() -> Self {
        Self::with_scheme(compression::ADOBE_DEFLATE, "AdobeDeflate")
    }

    /// Creates a legacy `Deflate` (`Compression = 32946`) codec with `libtiff` defaults.
    #[must_use]
    pub const fn legacy_deflate() -> Self {
        Self::with_scheme(compression::DEFLATE, "Deflate")
    }

    const fn with_scheme(scheme: u16, name: &'static str) -> Self {
        Self {
            scheme,
            name,
            quality: Z_DEFAULT_COMPRESSION,
            subcodec: DEFLATE_SUBCODEC_LIBDEFLATE,
            compressor: None,
            compressor_res: TrackedSlot::new(),
            decompressor: None,
            decompressor_res: TrackedSlot::new(),
            zlib_decoder: None,
            zlib_decoder_res: TrackedSlot::new(),
            zlib_decoder_tables_res: TrackedSlot::new(),
            scratch: Vec::new(),
            scratch_res: TrackedSlot::new(),
        }
    }

    fn effective_libdeflate_level(&self) -> i32 {
        if self.quality == Z_DEFAULT_COMPRESSION {
            6
        } else {
            self.quality
        }
    }

    fn effective_zlib_level(&self) -> i32 {
        if self.quality > 9 { 9 } else { self.quality }
    }

    pub(crate) fn zlib_stream_bound(input_len: usize) -> usize {
        let blocks = input_len.max(1).div_ceil(16_384);
        let raw_bound = input_len
            .saturating_add(blocks.saturating_mul(5))
            .saturating_add(2);
        raw_bound
            .saturating_add(6)
            .max(deflate_rs::compress_bound(input_len))
            .max(LibdeflateCompressor::zlib_bound(input_len))
    }

    fn zlib_stream_compress(
        level: i32,
        input: &[u8],
        output: &mut Vec<u8>,
        start: usize,
    ) -> Result<()> {
        struct OutputTruncateGuard<'a> {
            buf: &'a mut Vec<u8>,
            target_len: usize,
        }

        impl Drop for OutputTruncateGuard<'_> {
            fn drop(&mut self) {
                self.buf.truncate(self.target_len);
            }
        }

        let mut out_view = OutputTruncateGuard {
            buf: output,
            target_len: start,
        };
        let mut encoder = lift_codec(ZlibEncoder::new(level), "deflate-rs zlib encode")?;
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        loop {
            let end = (in_off + 65_536).min(input.len());
            let flush = if end == input.len() {
                Flush::Finish
            } else {
                Flush::None
            };
            let prog = lift_codec(
                encoder.compress(
                    &input[in_off..end],
                    &mut out_view.buf[start + out_off..],
                    flush,
                ),
                "deflate-rs zlib encode",
            )?;
            in_off += prog.consumed;
            out_off += prog.produced;
            if prog.status == StreamStatus::StreamEnd {
                out_view.target_len = start + out_off;
                return Ok(());
            }
            if prog.consumed == 0 && prog.produced == 0 {
                return Err(map_codec_err(
                    "deflate-rs zlib encode",
                    "stalled before stream end",
                ));
            }
        }
    }

    fn ensure_compressor(
        &mut self,
        tracker: &Arc<AllocTracker>,
    ) -> Result<&mut LibdeflateCompressor> {
        let level = self.effective_libdeflate_level();
        // Charge conservative pinned workspace size before allocating C/Rust libdeflate tables.
        self.compressor_res
            .reserve_bytes(tracker, LIBDEFLATE_COMPRESSOR_BYTES)?;
        if self.compressor.as_ref().is_none_or(|c| c.level() != level) {
            self.compressor = None;
            match LibdeflateCompressor::new(level) {
                Ok(comp) => self.compressor = Some(comp),
                Err(err) => {
                    self.compressor_res.release();
                    return Err(map_codec_err("deflate-rs compressor init", err));
                }
            }
        }
        Ok(self.compressor.as_mut().expect("compressor initialized"))
    }
}

impl Codec for DeflateCodec {
    fn name(&self) -> &str {
        self.name
    }

    fn scheme(&self) -> u16 {
        self.scheme
    }

    fn supports_predictor(&self) -> bool {
        true
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let tracker = params.resolved_tracker()?;
        if self.subcodec == DEFLATE_SUBCODEC_LIBDEFLATE {
            self.decompressor_res
                .reserve_bytes(&tracker, LIBDEFLATE_DECOMPRESSOR_BYTES)?;
            if self.decompressor.is_none() {
                self.decompressor = Some(LibdeflateDecompressor::new());
            }
        }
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
        let row_bytes = params.effective_row_bytes().unwrap_or(0);
        let is_row_aligned =
            !output.is_empty() && row_bytes > 0 && output.len().is_multiple_of(row_bytes);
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

        if self.subcodec == DEFLATE_SUBCODEC_LIBDEFLATE {
            self.decompressor_res
                .reserve_bytes(&tracker, LIBDEFLATE_DECOMPRESSOR_BYTES)?;
            let decomp = self
                .decompressor
                .get_or_insert_with(LibdeflateDecompressor::new);
            if let Ok(res) = decomp.zlib_decompress_ex(input, output) {
                return Ok(res.bytes_written);
            }
        }

        // Streaming ZlibDecoder path: handles DEFLATE_SUBCODEC_ZLIB, missing Adler32 trailers
        // at exact payload EOF, and partial final strips decompressing up to RowsPerStrip * row_bytes.
        self.zlib_decoder_res
            .reserve_bytes(&tracker, ZLIB_DECODER_WINDOW_BYTES)?;
        self.zlib_decoder_tables_res
            .reserve_bytes(&tracker, ZLIB_DECODER_TABLES_BYTES)?;
        let zdec = self.zlib_decoder.get_or_insert_with(ZlibDecoder::new);
        zdec.reset();

        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        while out_pos < output.len() {
            let prog = lift_codec(
                zdec.decompress(&input[in_pos..], &mut output[out_pos..]),
                "deflate-rs zlib decode",
            )?;
            in_pos += prog.consumed;
            out_pos += prog.produced;
            if prog.status == StreamStatus::StreamEnd {
                return Ok(out_pos);
            }
            if prog.consumed == 0 && prog.produced == 0 {
                break;
            }
        }

        if out_pos == output.len() {
            while in_pos < input.len() {
                let prog = lift_codec(
                    zdec.decompress(&input[in_pos..], &mut []),
                    "deflate-rs zlib decode",
                )?;
                in_pos += prog.consumed;
                if prog.status == StreamStatus::StreamEnd {
                    return Ok(out_pos);
                }
                if prog.consumed == 0 {
                    break;
                }
            }
            if in_pos == input.len() || (is_row_aligned && full_strip_len > output.len()) {
                return Ok(out_pos);
            }
        }

        Err(map_codec_err(
            "deflate-rs zlib decode",
            "truncated or oversized deflate stream",
        ))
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

        if self.subcodec == DEFLATE_SUBCODEC_LIBDEFLATE {
            let bound = LibdeflateCompressor::zlib_bound(input.len());
            let _ = self.ensure_compressor(&tracker)?;
            self.scratch_res
                .reserve_vec_for_len(&tracker, &mut self.scratch, bound)?;
            self.scratch.resize(bound, 0);
            let comp = self.compressor.as_mut().expect("compressor initialized");
            let written = lift_codec(
                comp.zlib_compress(input, &mut self.scratch),
                "deflate-rs libdeflate encode",
            )?;
            out_guard.reserve_exact(output, written)?;
            output.extend_from_slice(&self.scratch[..written]);
            return Ok(());
        }

        let bound = Self::zlib_stream_bound(input.len());
        let mut engine_guards = [const { None }; 7];
        if tracker.is_capped() {
            for (i, (slot, &bytes)) in engine_guards
                .iter_mut()
                .zip(&DEFLATE_ZLIB_ENGINE_SLOTS)
                .enumerate()
            {
                let req = if i == 0 && input.len() > 131_072 {
                    bytes.saturating_mul(2)
                } else {
                    bytes
                };
                let mut g = OwnedAllocReservation::zero(Arc::clone(&tracker));
                g.resize(u64::try_from(req).unwrap_or(u64::MAX))?;
                *slot = Some(g);
            }
        }
        let start = output.len();
        out_guard.reserve_exact(output, bound)?;
        output.resize(start + bound, 0);
        Self::zlib_stream_compress(self.effective_zlib_level(), input, output, start)
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.compressor = None;
        self.compressor_res.release();
        self.decompressor = None;
        self.decompressor_res.release();
        self.zlib_decoder = None;
        self.zlib_decoder_res.release();
        self.zlib_decoder_tables_res.release();
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.scratch_res.release();
    }
}

impl RasterCodec for DeflateCodec {
    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::ZIPQUALITY => {
                let q = req_i32(value, "TIFFTAG_ZIPQUALITY")?;
                if !(-1..=12).contains(&q) {
                    return Err(TiffError::InvalidParameter(format!(
                        "TIFFTAG_ZIPQUALITY {q} out of valid range -1..=12"
                    )));
                }
                self.quality = q;
                Ok(true)
            }
            tag_ids::DEFLATE_SUBCODEC => {
                let sc = req_i32(value, "TIFFTAG_DEFLATE_SUBCODEC")?;
                if sc != DEFLATE_SUBCODEC_ZLIB && sc != DEFLATE_SUBCODEC_LIBDEFLATE {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported TIFFTAG_DEFLATE_SUBCODEC value {sc}"
                    )));
                }
                self.subcodec = sc;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::ZIPQUALITY => Some(CodecOptionValue::I32(self.quality)),
            tag_ids::DEFLATE_SUBCODEC => Some(CodecOptionValue::I32(self.subcodec)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deflate_rs::zlib_compress;

    #[test]
    fn deflate_rejects_corrupt_adler32_and_oversized_scratch() {
        let params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 16, 4, 8, 1).unwrap();
        let src: Vec<u8> = (0..64u8).collect();
        let mut enc = Vec::new();
        let mut codec = DeflateCodec::adobe_deflate();
        codec.setup_encode(&params).unwrap();
        codec.pre_encode(&params, 0).unwrap();
        codec.encode_strip_or_tile(&params, &src, &mut enc).unwrap();
        codec.post_encode(&params, &mut enc).unwrap();

        // Corrupt 4-byte Adler-32 trailer: streaming fallback must reject, not return Ok.
        let mut bad_csum = enc.clone();
        let last = bad_csum.len() - 1;
        bad_csum[last] ^= 0xFF;
        codec.setup_decode(&params).unwrap();
        let mut dec = vec![0u8; src.len()];
        assert!(
            codec
                .decode_strip_or_tile(&params, &bad_csum, &mut dec)
                .is_err()
        );

        // Partial final strip with corrupt huge RowsPerStrip must not OOM-abort on scratch.
        let mut corrupt_rps = params.clone();
        corrupt_rps.rows_per_strip = u32::MAX - 1;
        corrupt_rps.image_length = u32::MAX;
        assert!(
            codec
                .decode_strip_or_tile(&corrupt_rps, &[0x00], &mut dec)
                .is_err()
        );

        // Encode honors max_single_mem_alloc on scratch reservation.
        let mut tiny_cap = params.clone();
        tiny_cap.open_options.max_single_mem_alloc = Some(8);
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &tiny_cap,
            &src,
            &mut Vec::new(),
        ));
    }

    #[test]
    fn deflate_enforces_persistent_state_budget_and_releases_on_cleanup() {
        let mut params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 64, 4, 8, 1).unwrap();
        params.open_options.max_cumulated_mem_alloc = Some(600 * 1024);
        let tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&tracker));

        let src = vec![0x5Au8; 256];
        let mut codec = DeflateCodec::adobe_deflate();
        // Compressor requires ~900 KiB reservation before instantiation.
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_strip_or_tile(
            &params,
            &src,
            &mut Vec::new(),
        ));
        assert_eq!(tracker.used_bytes(), 0);
        assert!(codec.compressor.is_none());

        // Increase budget, encode + decode, and verify cleanup releases all tracked reservations.
        params.alloc_tracker = None;
        params.open_options.max_cumulated_mem_alloc = Some(2 * 1024 * 1024);
        let big_tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&big_tracker));
        let mut encoded = Vec::new();
        codec.setup_encode(&params).unwrap();
        codec
            .encode_strip_or_tile(&params, &src, &mut encoded)
            .unwrap();
        assert!(big_tracker.used_bytes() >= LIBDEFLATE_COMPRESSOR_BYTES);
        codec.setup_decode(&params).unwrap();
        let mut decoded = vec![0u8; src.len()];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params, &encoded, &mut decoded)
                .unwrap(),
            src.len()
        );
        assert_eq!(decoded, src);
        assert!(
            big_tracker.used_bytes() >= LIBDEFLATE_COMPRESSOR_BYTES + LIBDEFLATE_DECOMPRESSOR_BYTES
        );
        codec.cleanup();
        assert_eq!(big_tracker.used_bytes(), 0);

        // ZLIB subcodec checks compress bound against tracker before allocating.
        let mut zlib_codec = DeflateCodec::adobe_deflate();
        zlib_codec
            .set_option(
                tag_ids::DEFLATE_SUBCODEC,
                &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
            )
            .unwrap();
        let mut tiny_cum = CodecParams::for_strip(compression::ADOBE_DEFLATE, 64, 4, 8, 1).unwrap();
        tiny_cum.open_options.max_cumulated_mem_alloc = Some(64);
        tiny_cum.alloc_tracker = Some(tiny_cum.resolved_tracker().unwrap());
        crate::codecs::test_asserts::assert_alloc_limit(zlib_codec.encode_strip_or_tile(
            &tiny_cum,
            &src,
            &mut Vec::new(),
        ));
    }

    #[test]
    fn deflate_zlib_empty_output_drain_partial_strip_and_error_paths() {
        let params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 4, 1, 8, 1).unwrap();
        let mut zlib_codec = DeflateCodec::adobe_deflate();
        zlib_codec
            .set_option(
                tag_ids::DEFLATE_SUBCODEC,
                &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
            )
            .unwrap();
        zlib_codec.setup_decode(&params).unwrap();

        // Empty output with valid empty zlib stream hits StreamEnd in trailer loop (line 219).
        let empty_z = zlib_compress(&[], 6).unwrap();
        assert_eq!(
            zlib_codec
                .decode_strip_or_tile(&params, &empty_z, &mut [])
                .unwrap(),
            0
        );
        // Empty output with corrupt stream hits lift_codec error in trailer loop (line 216).
        assert!(
            zlib_codec
                .decode_strip_or_tile(&params, &[0xFF, 0xFF], &mut [])
                .is_err()
        );

        // Partial final strip where >16-byte compressed stream holds 64 bytes and final
        // strip output is 32 bytes hits ZlibDecoder trailing consumed==0 break (line 223).
        let mut partial_p =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 32, 3, 8, 1).unwrap();
        partial_p.rows_per_strip = 2;
        let full_64_in: Vec<u8> = (0u8..64)
            .map(|i| i.wrapping_mul(73).wrapping_add(19))
            .collect();
        let full_64_z = zlib_compress(&full_64_in, 6).unwrap();
        let mut partial_out = [0u8; 32];
        let mut libdef_codec = DeflateCodec::adobe_deflate();
        libdef_codec.setup_decode(&partial_p).unwrap();
        assert_eq!(
            libdef_codec
                .decode_strip_or_tile(&partial_p, &full_64_z, &mut partial_out)
                .unwrap(),
            32
        );
        assert_eq!(partial_out[..], full_64_in[..32]);

        // Capped ZLIB subcodec encode rejects 4 KiB under-cap and exercises resize with realistic engine cap.
        let mut capped_zlib =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 32, 2, 8, 1).unwrap();
        capped_zlib.open_options.max_cumulated_mem_alloc = Some(4096);
        let mut zlib_enc_out = Vec::new();
        zlib_codec.setup_encode(&capped_zlib).unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(zlib_codec.encode_strip_or_tile(
            &capped_zlib,
            &full_64_in,
            &mut zlib_enc_out,
        ));
        capped_zlib.open_options.max_single_mem_alloc = Some(200_000);
        capped_zlib.open_options.max_cumulated_mem_alloc = Some(760 * 1024);
        zlib_codec
            .encode_strip_or_tile(&capped_zlib, &full_64_in, &mut zlib_enc_out)
            .unwrap();
        assert!(!zlib_enc_out.is_empty());
        let mut tiny_out = vec![0xAAu8; 1];
        assert!(DeflateCodec::zlib_stream_compress(6, &[1u8; 64], &mut tiny_out, 0).is_err());
        assert!(tiny_out.is_empty());

        // Invalid internal compressor/zlib quality values exercise error rollback paths (lines 113-115, 278).
        let mut bad_comp = DeflateCodec::adobe_deflate();
        bad_comp.quality = 99;
        let tracker = params.resolved_tracker().unwrap();
        crate::codecs::test_asserts::assert_codec_err(bad_comp.ensure_compressor(&tracker));
        assert_eq!(tracker.used_bytes(), 0);

        let mut bad_zlib = DeflateCodec::adobe_deflate();
        bad_zlib
            .set_option(
                tag_ids::DEFLATE_SUBCODEC,
                &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
            )
            .unwrap();
        bad_zlib.quality = -2;
        crate::codecs::test_asserts::assert_codec_err(bad_zlib.encode_strip_or_tile(
            &params,
            &[1, 2, 3, 4],
            &mut Vec::new(),
        ));
    }

    #[test]
    fn deflate_budget_errors_and_multi_stored_partial_drain_break() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_invalid_param};

        // 1. Invalid options fail setup_decode and encode_strip_or_tile `resolved_tracker()?`.
        let mut codec = DeflateCodec::adobe_deflate();
        let mut invalid = CodecParams::for_strip(compression::ADOBE_DEFLATE, 16, 1, 8, 1).unwrap();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.setup_decode(&invalid));
        assert_invalid_param(codec.encode_strip_or_tile(&invalid, &[0u8; 16], &mut Vec::new()));

        // 2. setup_decode decompressor_res fail (`max_single = 64`), encode OutputBudgetGuard::new fail.
        let mut cap64 = CodecParams::for_strip(compression::ADOBE_DEFLATE, 16, 1, 8, 1).unwrap();
        cap64.open_options.max_single_mem_alloc = Some(64);
        assert_alloc_limit(codec.setup_decode(&cap64));
        let mut oversized_out = Vec::with_capacity(128);
        assert_alloc_limit(codec.encode_strip_or_tile(&cap64, &[0u8; 16], &mut oversized_out));

        // 3. ZLIB decode zlib_decoder_res fail (`max_single = 64`, 16B output passes alloc guard).
        let mut zlib_codec = DeflateCodec::adobe_deflate();
        zlib_codec
            .set_option(
                tag_ids::DEFLATE_SUBCODEC,
                &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
            )
            .unwrap();
        zlib_codec.setup_decode(&CodecParams::default()).unwrap();
        let mut z_bad_stream = zlib_compress(&[1, 2, 3, 4], 6).unwrap();
        z_bad_stream.push(0xAA);
        assert_alloc_limit(zlib_codec.decode_strip_or_tile(&cap64, &z_bad_stream, &mut [0u8; 4]));

        // 4. Libdeflate encode scratch_res fail and out_guard.reserve_exact fail.
        let input256 = [0x42u8; 256];
        let bound256 = LibdeflateCompressor::zlib_bound(input256.len()) as u64;
        let mut p_scratch_fail =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 256, 1, 8, 1).unwrap();
        p_scratch_fail.open_options.max_cumulated_mem_alloc = Some(LIBDEFLATE_COMPRESSOR_BYTES + 4);
        p_scratch_fail.alloc_tracker = Some(p_scratch_fail.resolved_tracker().unwrap());
        assert_alloc_limit(codec.encode_strip_or_tile(&p_scratch_fail, &input256, &mut Vec::new()));

        codec.cleanup();
        let mut p_out_fail =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 256, 1, 8, 1).unwrap();
        p_out_fail.open_options.max_cumulated_mem_alloc =
            Some(LIBDEFLATE_COMPRESSOR_BYTES + bound256);
        p_out_fail.alloc_tracker = Some(p_out_fail.resolved_tracker().unwrap());
        assert_alloc_limit(codec.encode_strip_or_tile(&p_out_fail, &input256, &mut Vec::new()));

        // 5. ZLIB encode out_guard.reserve_exact fail (incompressible 64B compressed > remaining cumulated).
        let noisy64: Vec<u8> = (0u8..64)
            .map(|i| i.wrapping_mul(37).wrapping_add(5))
            .collect();
        let z_noisy = deflate_rs::zlib_compress(&noisy64, 6).unwrap();
        let z_cap = (z_noisy.len() as u64).max(LibdeflateCompressor::zlib_bound(64) as u64);
        let mut p_z_out_fail =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 64, 1, 8, 1).unwrap();
        p_z_out_fail.open_options.max_cumulated_mem_alloc = Some(z_cap + 4);
        p_z_out_fail.alloc_tracker = Some(p_z_out_fail.resolved_tracker().unwrap());
        assert_alloc_limit(zlib_codec.encode_strip_or_tile(
            &p_z_out_fail,
            &noisy64,
            &mut Vec::new(),
        ));

        // 6. Multi-block stored zlib stream with partial final strip triggers drain loop `prog.consumed == 0` break.
        let mut multi_z = vec![0x78u8, 0x01]; // zlib CMF/FLG
        // Non-final stored block of 32 bytes: BFINAL=0, BTYPE=00
        multi_z.push(0x00);
        multi_z.extend_from_slice(&32u16.to_le_bytes());
        multi_z.extend_from_slice(&(!32u16).to_le_bytes());
        multi_z.extend_from_slice(&[0x11u8; 32]);
        // Empty non-final stored block consumes 5 bytes in drain loop before final block (`prog.consumed > 0 && Ok`).
        multi_z.push(0x00);
        multi_z.extend_from_slice(&0u16.to_le_bytes());
        multi_z.extend_from_slice(&(!0u16).to_le_bytes());
        // Final stored block of 32 bytes: BFINAL=1, BTYPE=00
        multi_z.push(0x01);
        multi_z.extend_from_slice(&32u16.to_le_bytes());
        multi_z.extend_from_slice(&(!32u16).to_le_bytes());
        multi_z.extend_from_slice(&[0x22u8; 32]);
        multi_z.extend_from_slice(&[0x00; 4]); // placeholder trailer

        let mut partial_p =
            CodecParams::for_strip(compression::ADOBE_DEFLATE, 32, 3, 8, 1).unwrap();
        partial_p.rows_per_strip = 2;
        let mut partial_out = [0u8; 32];
        zlib_codec.setup_decode(&partial_p).unwrap();
        assert_eq!(
            zlib_codec
                .decode_strip_or_tile(&partial_p, &multi_z, &mut partial_out)
                .unwrap(),
            32
        );
        assert!(partial_out.iter().all(|&b| b == 0x11));

        // Cover Debug, legacy_deflate, and get_option/set_option in `--lib`.
        let mut leg = DeflateCodec::legacy_deflate();
        assert!(!format!("{leg:?}").is_empty());
        assert_eq!(
            leg.get_option(tag_ids::DEFLATE_SUBCODEC),
            Some(CodecOptionValue::I32(DEFLATE_SUBCODEC_LIBDEFLATE))
        );
        assert_eq!(leg.get_option(tag_ids::COMPRESSION), None);
        assert_eq!(
            leg.set_option(tag_ids::COMPRESSION, &CodecOptionValue::U32(1)),
            Ok(false)
        );
    }
}
