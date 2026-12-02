// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ISO JBIG (`Compression = 34661`, ITU-T T.85 bi-level) codec adapter backed by `jbig1-rs`.
//!
//! Matches upstream C `libtiff` `FillOrder` parity (`BUG-LIBTIFF-002`): raw BIE strip/tile streams
//! are bit-reversed within each byte when `FillOrder == Msb2Lsb (1)` and stored unreversed when
//! `FillOrder == Lsb2Msb (2)`.

use std::sync::Arc;

use crate::codec_bridge::{
    CodecOptionValue, OutputBudgetGuard, RasterCodec, TrackedSlot,
    check_decompression_budget_resolved,
};
use crate::codecs::{Codec, CodecParams};
use crate::common::{FillOrder, OwnedAllocReservation, Result, TiffError, compression};
use crate::tags::tag_ids;
use jbig1_rs::bih::options as jbig_options;
use jbig1_rs::{decode_t85_strip, encode_t85_strip_with_limit};

use super::{lift_codec, req_u32_bits, strip_actual_rows};

/// Pure-Rust `ISO JBIG` (`Compression = 34661`) TIFF raster codec.
#[derive(Debug)]
pub struct JbigCodec {
    options: u32,
    scratch: Vec<u8>,
    scratch_res: TrackedSlot,
}

impl Clone for JbigCodec {
    fn clone(&self) -> Self {
        Self {
            options: self.options,
            scratch: Vec::new(),
            scratch_res: TrackedSlot::new(),
        }
    }
}

impl Default for JbigCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl JbigCodec {
    /// Creates an `ISO JBIG` codec with default `JBIGOPTIONS = 0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            options: 0,
            scratch: Vec::new(),
            scratch_res: TrackedSlot::new(),
        }
    }

    fn validate_geometry(params: &CodecParams) -> Result<()> {
        if params.bits_per_sample != 1 || params.samples_per_pixel != 1 {
            return Err(TiffError::CodecError(format!(
                "ISO JBIG requires 1-bit single-sample images (got bps={}, spp={})",
                params.bits_per_sample, params.samples_per_pixel
            )));
        }
        Ok(())
    }

    fn strile_rows(params: &CodecParams, buf_len: usize) -> Result<(u32, u32)> {
        Self::validate_geometry(params)?;
        let (width, max_rows) = super::strile_geometry(params)?;
        let row_bytes = usize::try_from(width.div_ceil(8)).unwrap_or(usize::MAX);
        let rows = strip_actual_rows(params.is_tiled, max_rows, buf_len, row_bytes)?;
        Ok((width, rows))
    }

    pub(crate) fn map_jbig_encode_err(err: jbig1_rs::JbigError) -> TiffError {
        match err {
            jbig1_rs::JbigError::OutputLimitExceeded { limit } => {
                let limit_u64 = u64::try_from(limit).unwrap_or(u64::MAX);
                TiffError::AllocationLimitExceeded {
                    requested: limit_u64.saturating_add(1),
                    limit: limit_u64,
                }
            }
            other => super::map_codec_err("jbig1-rs encode", other),
        }
    }
}

impl Codec for JbigCodec {
    fn name(&self) -> &'static str {
        "ISO JBIG"
    }

    fn scheme(&self) -> u16 {
        compression::JBIG
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        Self::validate_geometry(params)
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
        let (tracker, _frame_guard) =
            check_decompression_budget_resolved(params, input.len(), output.len(), output.len())?;
        let (width, expected_rows) = Self::strile_rows(params, output.len())?;

        // Match upstream libtiff BIE FillOrder bit-reversal parity (BUG-LIBTIFF-002).
        let stream = if params.fill_order == FillOrder::Msb2Lsb {
            self.scratch_res
                .reserve_u8_for_params(params, &mut self.scratch, input.len())?;
            self.scratch.resize(input.len(), 0);
            self.scratch.copy_from_slice(input);
            tiff_simd::swab::reverse_bits_with_level(
                &mut self.scratch[..input.len()],
                tiff_simd::SimdLevel::detect(),
            );
            &self.scratch[..input.len()]
        } else {
            input
        };
        let mut dec_ws = OwnedAllocReservation::zero(Arc::clone(&tracker));
        if tracker.is_capped() {
            let ws_bytes = output.len().saturating_add((output.len() / 2).min(2048));
            dec_ws.resize(u64::try_from(ws_bytes).unwrap_or(u64::MAX))?;
        }
        let decoded = lift_codec(
            decode_t85_strip(stream, width, expected_rows),
            "jbig1-rs decode",
        )?;
        let dec_len = decoded.len();
        output[..dec_len].copy_from_slice(&decoded);
        drop(decoded);
        dec_ws.release_all();
        Ok(dec_len)
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        Self::validate_geometry(params)?;
        if params.is_tiled {
            return Err(TiffError::CodecError(String::from(
                "JBIGSetupEncode: ISO JBIG tile encoding is not implemented",
            )));
        }
        let eff_rps = if params.rows_per_strip == 0 || params.rows_per_strip == u32::MAX {
            params.image_length
        } else {
            params.rows_per_strip
        };
        if eff_rps < params.image_length {
            return Err(TiffError::CodecError(String::from(
                "JBIGEncode: Must write entire JBIG image in a single strip",
            )));
        }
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
        let (width, rows) = Self::strile_rows(params, input.len())?;
        let tpbon = (self.options & u32::from(jbig_options::TPBON)) != 0;
        let lrltwo = (self.options & u32::from(jbig_options::LRLTWO)) != 0;

        let mut g_qm = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let mut g_cx = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let mut g_enc = OwnedAllocReservation::zero(Arc::clone(&tracker));
        let max_out_cap = if tracker.is_capped() {
            let qm_bytes = (input.len() / 4).clamp(256, 256 * 1024);
            let est_enc = 256usize.saturating_add((input.len() / 8).min(2 * 1024 * 1024));
            g_qm.resize(u64::try_from(qm_bytes).unwrap_or(u64::MAX))?;
            g_cx.resize(2048)?;
            g_enc.resize(u64::try_from(est_enc).unwrap_or(u64::MAX))?;
            let single_cap = params
                .open_options
                .max_single_mem_alloc
                .map_or(usize::MAX, |v| usize::try_from(v).unwrap_or(usize::MAX));
            let cum_cap = tracker.remaining_cumulated().map_or(usize::MAX, |rem| {
                let avail = est_enc.saturating_add(usize::try_from(rem).unwrap_or(usize::MAX));
                if !output.is_empty() || output.capacity() > 0 {
                    avail / 2
                } else {
                    avail
                }
            });
            Some(single_cap.min(cum_cap))
        } else {
            None
        };

        let mut encoded =
            encode_t85_strip_with_limit(input, width, rows, tpbon, lrltwo, max_out_cap)
                .map_err(Self::map_jbig_encode_err)?;
        g_cx.release_all();
        g_qm.release_all();
        if tracker.is_capped() {
            let actual_enc =
                u64::try_from(encoded.capacity().max(encoded.len())).unwrap_or(u64::MAX);
            g_enc.resize(actual_enc)?;
        }
        if params.fill_order == FillOrder::Msb2Lsb {
            tiff_simd::swab::reverse_bits_with_level(&mut encoded, tiff_simd::SimdLevel::detect());
        }
        if output.is_empty() && output.capacity() == 0 {
            drop(g_enc);
            out_guard.reserve_for_cap(encoded.capacity().max(encoded.len()))?;
            *output = encoded;
        } else {
            out_guard.reserve_exact(output, encoded.len())?;
            output.extend_from_slice(&encoded);
            drop(encoded);
            g_enc.release_all();
        }
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.scratch_res.release();
    }
}

impl RasterCodec for JbigCodec {
    fn handles_fill_order_internally(&self) -> bool {
        true
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        if tag == tag_ids::JBIGOPTIONS {
            self.options = req_u32_bits(value, "TIFFTAG_JBIGOPTIONS")?;
            return Ok(true);
        }
        Ok(false)
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        (tag == tag_ids::JBIGOPTIONS).then_some(CodecOptionValue::U32(self.options))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jbig_enforces_single_strip_encode_and_scratch_budget() {
        let mut jbig = JbigCodec::new();
        let tiled = CodecParams::for_tile(compression::JBIG, 16, 16, 1, 1).unwrap();
        assert!(jbig.setup_encode(&tiled).is_err());

        let mut multi_strip = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        multi_strip.rows_per_strip = 2;
        assert!(jbig.setup_encode(&multi_strip).is_err());
        // Multi-strip decode setup still succeeds for existing files.
        assert!(jbig.setup_decode(&multi_strip).is_ok());

        // Msb2Lsb decode honors max_cumulated_mem_alloc on scratch reversal buffer.
        let mut single = CodecParams::for_strip(compression::JBIG, 8, 1, 1, 1).unwrap();
        single.fill_order = FillOrder::Msb2Lsb;
        single.open_options.max_cumulated_mem_alloc = Some(16);
        let big_input = vec![0u8; 64];
        let mut out = [0u8; 1];
        crate::codecs::test_asserts::assert_alloc_limit(
            jbig.decode_strip_or_tile(&single, &big_input, &mut out),
        );
    }

    #[test]
    fn jbig_tracks_persistent_scratch_against_shared_alloc_tracker() {
        use crate::common::OwnedAllocReservation;

        let mut params = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        let raw = vec![0xA5u8; 8];
        let mut enc = Vec::new();
        let mut jbig = JbigCodec::new();
        jbig.setup_encode(&params).unwrap();
        jbig.encode_strip_or_tile(&params, &raw, &mut enc).unwrap();

        let cap = (enc.len() as u64) + 32;
        params.open_options.max_cumulated_mem_alloc = Some(cap);
        let tracker = params.resolved_tracker().unwrap();
        // Simulate caller already holding 40 bytes (e.g. raw_buf + strile), leaving < enc.len().
        let mut caller_res = OwnedAllocReservation::zero(Arc::clone(&tracker));
        caller_res.resize(40).unwrap();
        params.alloc_tracker = Some(Arc::clone(&tracker));
        params.fill_order = FillOrder::Msb2Lsb;
        jbig.setup_decode(&params).unwrap();
        let mut out = vec![0u8; raw.len()];
        crate::codecs::test_asserts::assert_alloc_limit(
            jbig.decode_strip_or_tile(&params, &enc, &mut out),
        );

        // With sufficient budget, scratch stays charged until cleanup releases it.
        drop(caller_res);
        assert_eq!(
            jbig.decode_strip_or_tile(&params, &enc, &mut out).unwrap(),
            raw.len()
        );
        assert_eq!(out, raw);
        assert!(tracker.used_bytes() >= enc.len() as u64);
        jbig.cleanup();
        assert_eq!(tracker.used_bytes(), 0);
    }

    #[test]
    fn jbig_clone_preserves_options_and_roundtrips() {
        let mut jbig = JbigCodec::new();
        jbig.set_option(
            tag_ids::JBIGOPTIONS,
            &CodecOptionValue::U32(u32::from(jbig_options::TPBON)),
        )
        .unwrap();
        let mut cloned = jbig.clone();
        assert_eq!(
            cloned.get_option(tag_ids::JBIGOPTIONS),
            Some(CodecOptionValue::U32(u32::from(jbig_options::TPBON)))
        );

        let params = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        let raw = vec![0x3Cu8; 8];
        let mut enc = Vec::new();
        cloned.setup_encode(&params).unwrap();
        cloned
            .encode_strip_or_tile(&params, &raw, &mut enc)
            .unwrap();
        cloned.setup_decode(&params).unwrap();
        let mut out = vec![0u8; raw.len()];
        assert_eq!(
            cloned
                .decode_strip_or_tile(&params, &enc, &mut out)
                .unwrap(),
            raw.len()
        );
        assert_eq!(out, raw);
    }

    #[test]
    fn jbig_encode_budget_error_paths() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_invalid_param};

        let mut jbig = JbigCodec::new();
        let raw = vec![0x5Au8; 8];

        // Invalid open_options fail params.resolved_tracker()?
        let mut invalid = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(jbig.encode_strip_or_tile(&invalid, &raw, &mut Vec::new()));

        // Oversized pre-allocated output fails OutputBudgetGuard::new()?
        let mut cap16 = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        cap16.open_options.max_single_mem_alloc = Some(16);
        let mut pre64 = Vec::with_capacity(64);
        assert_alloc_limit(jbig.encode_strip_or_tile(&cap16, &raw, &mut pre64));

        // Pre-filled output near cap fails out_guard.reserve_exact(output, encoded.len())?
        let mut cap2048 = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        cap2048.open_options.max_single_mem_alloc = Some(2048);
        let mut pre2040 = vec![0u8; 2040];
        pre2040.shrink_to_fit();
        assert_alloc_limit(jbig.encode_strip_or_tile(&cap2048, &raw, &mut pre2040));

        // Direct non-limit encode error mapping coverage.
        assert!(matches!(
            JbigCodec::map_jbig_encode_err(jbig1_rs::JbigError::InvalidInput("bad")),
            TiffError::CodecError(_)
        ));
    }
}
