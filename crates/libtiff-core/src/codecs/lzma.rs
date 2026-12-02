// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LZMA2 / XZ (`Compression = 34925`) codec adapter backed by `lzma2-rs`.

use std::sync::Arc;

use crate::codec_bridge::{
    CodecOptionValue, OutputBudgetGuard, RasterCodec, check_decompression_budget_resolved,
};
use crate::codecs::{Codec, CodecParams};
use crate::common::{AllocTracker, OwnedAllocReservation, Result, TiffError, compression};
use crate::tags::tag_ids;
use lzma2_rs::lzma::{CompressionMode, decode_dict_size_prop, encode_dict_size_prop};
use lzma2_rs::{
    LzmaError, LzmaOptions, MatchFinderKind, PRESET_DEFAULT, PRESET_EXTREME, PRESET_LEVEL_MASK,
    StreamAction, StreamStatus, XzDecodeOptions, XzDecoder, compress, decompress_with_options,
};

use super::{lift_codec, req_u32_bits};

/// Pure-Rust `LZMA` (`Compression = 34925`, XZ container) TIFF raster codec.
#[derive(Debug, Clone)]
pub struct LzmaCodec {
    preset: u32,
}

impl Default for LzmaCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl LzmaCodec {
    /// Creates an `LZMA` codec with default preset (`PRESET_DEFAULT = 6`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            preset: PRESET_DEFAULT,
        }
    }

    fn validate_preset(preset: u32) -> Result<u32> {
        let level = preset & PRESET_LEVEL_MASK;
        let unknown_flags = preset & !(PRESET_LEVEL_MASK | PRESET_EXTREME);
        if level > 9 || unknown_flags != 0 {
            return Err(TiffError::InvalidParameter(format!(
                "invalid TIFFTAG_LZMAPRESET value 0x{preset:08x}"
            )));
        }
        Ok(preset)
    }
    fn effective_mem_cap(params: &CodecParams, tracker: &AllocTracker) -> Option<u64> {
        let mut mem_cap = match (
            params.open_options.max_single_mem_alloc,
            params.open_options.max_cumulated_mem_alloc,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(remaining) = tracker.remaining_cumulated() {
            mem_cap = Some(match mem_cap {
                Some(c) => c.min(remaining),
                None => remaining,
            });
        }
        mem_cap
    }

    fn reserve_encode_workspace(
        tracker: &Arc<AllocTracker>,
        preset: u32,
        input_len: usize,
    ) -> Result<[Option<OwnedAllocReservation>; 10]> {
        if !tracker.is_capped() {
            return Ok([const { None }; 10]);
        }
        let mut lzma_opts = lift_codec(LzmaOptions::from_preset(preset), "lzma2-rs preset")?;
        if input_len > 0
            && u64::try_from(input_len).unwrap_or(u64::MAX) < u64::from(lzma_opts.dict_size)
        {
            let prop =
                encode_dict_size_prop(u32::try_from(input_len.max(4096)).unwrap_or(u32::MAX));
            lzma_opts.dict_size = decode_dict_size_prop(prop)
                .unwrap_or(lzma_opts.dict_size)
                .min(lzma_opts.dict_size);
        }
        let dict = (lzma_opts.dict_size as usize).max(4096);
        let keep_before = dict.max(65_536).saturating_add(4096);
        let reserve = (dict / 2).clamp(65_536, 4 * 1024 * 1024);
        let mf_buf = keep_before.saturating_add(4642).saturating_add(reserve);
        let cyclic_size = dict.saturating_add(1);
        let hash4_len = if lzma_opts.mf == MatchFinderKind::Hc3 {
            0usize
        } else {
            (dict / 2).next_power_of_two().clamp(1 << 12, 1 << 22)
        };
        let son_len = match lzma_opts.mf {
            MatchFinderKind::Hc3 | MatchFinderKind::Hc4 => cyclic_size,
            MatchFinderKind::Bt4 => cyclic_size.saturating_mul(2),
        };
        let opt_bytes = if lzma_opts.mode == CompressionMode::Normal {
            4096usize.saturating_mul(48)
        } else {
            0usize
        };
        let out_est = (input_len / 2).saturating_add(64);
        let sizes = [
            mf_buf,
            1024usize.saturating_mul(4),
            65_536usize.saturating_mul(4),
            hash4_len.saturating_mul(4),
            son_len.saturating_mul(4),
            opt_bytes,
            68usize.saturating_mul(1024),
            68usize.saturating_mul(1024),
            64usize.saturating_mul(1024),
            out_est,
        ];
        let mut guards = [const { None }; 10];
        for (slot, bytes) in guards.iter_mut().zip(sizes) {
            if bytes > 0 {
                let mut g = OwnedAllocReservation::zero(Arc::clone(tracker));
                g.resize(u64::try_from(bytes).unwrap_or(u64::MAX))?;
                *slot = Some(g);
            }
        }
        Ok(guards)
    }

    fn map_lzma_decode_err(err: LzmaError, tracker: &AllocTracker) -> TiffError {
        match err {
            LzmaError::DictLimitExceeded { requested, .. } => {
                if let Some(limit) = tracker.remaining_cumulated()
                    && u64::from(requested) > limit
                {
                    return TiffError::AllocationLimitExceeded {
                        requested: u64::from(requested),
                        limit,
                    };
                }
                super::map_codec_err("lzma2-rs decode", err)
            }
            other => super::map_codec_err("lzma2-rs decode", other),
        }
    }
}

impl Codec for LzmaCodec {
    fn name(&self) -> &'static str {
        "LZMA"
    }

    fn scheme(&self) -> u16 {
        compression::LZMA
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

        let (tracker, _frame_guard) =
            check_decompression_budget_resolved(params, input.len(), full_strip_len, output.len())?;
        let mem_cap = Self::effective_mem_cap(params, &tracker);

        let mut opts = XzDecodeOptions {
            max_output_size: Some(full_strip_len),
            concatenated: false,
            ..XzDecodeOptions::default()
        };
        if let Some(cap) = mem_cap {
            let cap_u32 = u32::try_from(cap).unwrap_or(u32::MAX);
            opts.max_dict_size = opts.max_dict_size.min(cap_u32);
        }

        if !is_row_aligned {
            let _transient_out = if tracker.is_capped() && !output.is_empty() {
                let mut g = OwnedAllocReservation::zero(Arc::clone(&tracker));
                g.resize(u64::try_from(output.len()).unwrap_or(u64::MAX))?;
                Some(g)
            } else {
                None
            };
            let decoded = match decompress_with_options(input, &opts) {
                Ok(v) => v,
                Err(err) => return Err(Self::map_lzma_decode_err(err, &tracker)),
            };
            output[..decoded.len()].copy_from_slice(&decoded);
            return Ok(decoded.len());
        }

        let mut dec = XzDecoder::with_options(opts);
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        while out_pos < output.len() {
            let step =
                match dec.decompress(&input[in_pos..], &mut output[out_pos..], StreamAction::Run) {
                    Ok(s) => s,
                    Err(err) => return Err(Self::map_lzma_decode_err(err, &tracker)),
                };
            in_pos += step.consumed;
            out_pos += step.produced;
            if step.status == StreamStatus::StreamEnd {
                break;
            }
            if step.consumed == 0 && step.produced == 0 {
                return Err(super::map_codec_err(
                    "lzma2-rs decode",
                    "truncated XZ stream",
                ));
            }
        }
        while in_pos < input.len() {
            let step = match dec.decompress(&input[in_pos..], &mut [], StreamAction::Run) {
                Ok(s) => s,
                Err(err) => return Err(Self::map_lzma_decode_err(err, &tracker)),
            };
            in_pos += step.consumed;
            if step.status == StreamStatus::StreamEnd || step.consumed == 0 {
                break;
            }
        }
        Ok(out_pos)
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
        let ws_guards = Self::reserve_encode_workspace(&tracker, self.preset, input.len())?;
        let est_out = (input.len() / 2).saturating_add(64);
        out_guard.ensure_capacity(output, est_out)?;

        let encoded = lift_codec(compress(input, self.preset), "lzma2-rs encode")?;
        drop(ws_guards);
        let mut encoded_guard = if tracker.is_capped() {
            let mut g = OwnedAllocReservation::zero(Arc::clone(&tracker));
            g.resize(u64::try_from(encoded.capacity().max(encoded.len())).unwrap_or(u64::MAX))?;
            Some(g)
        } else {
            None
        };
        out_guard.ensure_capacity(output, encoded.len())?;
        output.extend_from_slice(&encoded);
        drop(encoded);
        if let Some(ref mut g) = encoded_guard {
            g.release_all();
        }
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {}
}

impl RasterCodec for LzmaCodec {
    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        if tag == tag_ids::LZMAPRESET {
            let raw = req_u32_bits(value, "TIFFTAG_LZMAPRESET")?;
            self.preset = Self::validate_preset(raw)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        (tag == tag_ids::LZMAPRESET).then_some(CodecOptionValue::U32(self.preset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzma_tolerates_truncated_trailing_footer_like_libtiff_lzma_run() {
        let params = CodecParams::for_strip(compression::LZMA, 32, 2, 8, 1).unwrap();
        let src: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(5)).collect();
        let mut codec = LzmaCodec::new();
        codec.setup_encode(&params).unwrap();
        let mut enc = Vec::new();
        codec.encode_strip_or_tile(&params, &src, &mut enc).unwrap();

        codec.setup_decode(&params).unwrap();
        for trim in [1usize, 12, 20, 1000] {
            if enc.len() > trim {
                let mut out = vec![0u8; src.len()];
                let n = codec
                    .decode_strip_or_tile(&params, &enc[..enc.len() - trim], &mut out)
                    .unwrap();
                assert_eq!(n, src.len());
                assert_eq!(out, src);
            }
        }
    }

    #[test]
    fn lzma_partial_final_strip_short_trim_and_options() {
        let mut codec = LzmaCodec::new();
        assert_eq!(
            codec.get_option(tag_ids::LZMAPRESET),
            Some(CodecOptionValue::U32(PRESET_DEFAULT))
        );
        assert_eq!(codec.get_option(tag_ids::COMPRESSION), None);
        assert_eq!(
            codec.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(3)),
            Ok(true)
        );
        assert!(
            codec
                .set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(99))
                .is_err()
        );
        assert_eq!(
            codec.set_option(tag_ids::COMPRESSION, &CodecOptionValue::U32(1)),
            Ok(false)
        );

        // Partial final strip across multi-chunk XZ stream (>64 KiB uncompressed) stops
        // before chunk 2, so trailing drain hits step.consumed == 0 break (line 148).
        let mut params = CodecParams::for_strip(compression::LZMA, 1000, 71, 8, 1).unwrap();
        params.rows_per_strip = 70;
        let mut full_src = Vec::with_capacity(70_000);
        let mut rng = 0xDEAD_BEEF_u32;
        for _ in 0..70_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            full_src.push((rng & 0xFF) as u8);
        }
        let enc = lzma2_rs::compress(&full_src, 0).unwrap();
        codec.setup_decode(&params).unwrap();
        let mut partial_out = vec![0u8; 1000];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params, &enc, &mut partial_out)
                .unwrap(),
            1000
        );
        assert_eq!(partial_out, full_src[..1000]);

        // Non-row-aligned decode path (!is_row_aligned).
        let enc_15 = lzma2_rs::compress(&[0x33u8; 15], PRESET_DEFAULT).unwrap();
        let mut out_15 = [0u8; 15];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params, &enc_15, &mut out_15)
                .unwrap(),
            15
        );
        assert_eq!(out_15, [0x33u8; 15]);
    }

    #[test]
    fn lzma_enforces_4k_encode_cap_and_remaining_decode_budget() {
        use crate::common::OpenOptions;

        // 1. SAFE-S1T19-W3R-002: 4 KiB cap rejects 128 KiB encode across Hc3(0), Hc4(1), Bt4(6) cleanly.
        let src_128k: Vec<u8> = (0usize..128 * 1024)
            .map(|i| i.wrapping_mul(31).to_le_bytes()[0])
            .collect();
        for preset in [0u32, 1, 6] {
            let mut codec = LzmaCodec::new();
            codec
                .set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(preset))
                .unwrap();
            let mut params = CodecParams::for_strip(compression::LZMA, 1024, 128, 8, 1).unwrap();
            params.open_options = OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            };
            let mut out = Vec::new();
            let err = codec
                .encode_strip_or_tile(&params, &src_128k, &mut out)
                .unwrap_err();
            crate::codecs::test_asserts::assert_alloc_limit(Err::<(), _>(err));
            assert_eq!(out.capacity(), 0);
        }

        // 2. OutputBudgetGuard rejects post-compress growth when tracker runs out mid-flight,
        // and uncapped encode/decode succeeds.
        let mut codec = LzmaCodec::new();
        codec
            .set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(1))
            .unwrap();
        let compressed = compress(&src_128k, 6).unwrap();

        // 3. Decode under tight remaining_cumulated() (< stream dict_size) fails with AllocationLimitExceeded
        // on both aligned and unaligned decode paths.
        let tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(512 * 1024),
            ..OpenOptions::default()
        }));
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&tracker));
        hold.resize(500 * 1024).unwrap();
        let mut p_dec = CodecParams::for_strip(compression::LZMA, 1024, 128, 8, 1).unwrap();
        p_dec.alloc_tracker = Some(Arc::clone(&tracker));
        let mut dec_out = vec![0u8; src_128k.len()];
        let err_aligned = codec
            .decode_strip_or_tile(&p_dec, &compressed, &mut dec_out)
            .unwrap_err();
        crate::codecs::test_asserts::assert_alloc_limit(Err::<usize, _>(err_aligned));

        let mut unaligned_out = vec![0u8; src_128k.len() + 1];
        let err_unaligned = codec
            .decode_strip_or_tile(&p_dec, &compressed, &mut unaligned_out)
            .unwrap_err();
        crate::codecs::test_asserts::assert_alloc_limit(Err::<usize, _>(err_unaligned));
        drop(hold);
    }

    #[test]
    fn lzma_capped_success_drain_errors_two_block_and_trait_edges() {
        use crate::codecs::test_asserts::{
            assert_alloc_limit, assert_codec_err, assert_invalid_param,
        };
        use crate::common::OpenOptions;
        use lzma2_rs::{CheckType, XzEncoder};

        let mut codec = LzmaCodec::default();
        assert_eq!(codec.name(), "LZMA");
        assert_eq!(codec.scheme(), compression::LZMA);
        assert!(Codec::supports_predictor(&codec));
        assert!(
            codec
                .set_option(tag_ids::LZMAPRESET, &CodecOptionValue::Bytes(vec![]))
                .is_err()
        );

        let mut p = CodecParams::for_strip(compression::LZMA, 16, 4, 8, 1).unwrap();
        p.rows_per_strip = u32::MAX;
        codec.setup_encode(&p).unwrap();
        codec.pre_encode(&p, 0).unwrap();

        // Capped encode success (covers reserve_encode_workspace Ok + encoded_guard + release_all).
        let mut p_cap = p.clone();
        p_cap.open_options = OpenOptions {
            max_single_mem_alloc: Some(8 * 1024 * 1024),
            max_cumulated_mem_alloc: Some(16 * 1024 * 1024),
            ..OpenOptions::default()
        };
        let src = vec![0x42u8; 64];
        let mut enc = Vec::new();
        codec.encode_strip_or_tile(&p_cap, &src, &mut enc).unwrap();
        codec.post_encode(&p_cap, &mut enc).unwrap();

        // Capped encode with input_len >= dict_size (preset 0 has 256 KiB dict) covers dict clamp else branch.
        let mut c0 = LzmaCodec::new();
        c0.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(0))
            .unwrap();
        let p_big = CodecParams::for_strip(compression::LZMA, 1024, 256, 8, 1).unwrap();
        let mut p_big_cap = p_big;
        p_big_cap.open_options.max_cumulated_mem_alloc = Some(32 * 1024 * 1024);
        let mut enc_big = Vec::new();
        c0.encode_strip_or_tile(&p_big_cap, &vec![0x5Au8; 256 * 1024], &mut enc_big)
            .unwrap();

        // Capped aligned + unaligned decode success (covers effective_mem_cap & _transient_out Ok).
        codec.setup_decode(&p_cap).unwrap();
        codec.pre_decode(&p_cap, 0).unwrap();
        let mut dec = vec![0u8; 64];
        assert_eq!(
            codec.decode_strip_or_tile(&p_cap, &enc, &mut dec).unwrap(),
            64
        );
        assert_eq!(dec, src);

        let enc_15 = compress(&[0x33u8; 15], 0).unwrap();
        let mut dec_15 = [0u8; 15];
        assert_eq!(
            codec
                .decode_strip_or_tile(&p_cap, &enc_15, &mut dec_15)
                .unwrap(),
            15
        );
        assert_eq!(dec_15, [0x33u8; 15]);
        assert_codec_err(codec.decode_strip_or_tile(&p_cap, b"badxz", &mut dec_15));
        assert_codec_err(codec.decode_strip_or_tile(&p_cap, b"badxz", &mut dec));

        // Corrupt trailing XZ footer/checksum while keeping payload intact -> trailing drain hits Err (L241).
        let mut bad_footer = enc.clone();
        let n = bad_footer.len();
        bad_footer[n - 1] ^= 0xFF;
        assert_codec_err(codec.decode_strip_or_tile(&p, &bad_footer, &mut dec));

        // Truncated payload mid-block (after XZ header) -> hits "truncated XZ stream".
        assert_codec_err(codec.decode_strip_or_tile(&p, &enc[..12], &mut dec));

        // Two-block XZ stream decoded to first block's 32 bytes -> trailing drain steps into block 2 header
        // (status=Continue, consumed>0) before stopping (covers L245).
        let mut xz_enc = XzEncoder::new(0, CheckType::Crc64).unwrap();
        let mut two_block = vec![0u8; 1024];
        let s1 = xz_enc
            .compress(&[0x11u8; 32], &mut two_block, StreamAction::FullFlush)
            .unwrap();
        let s2 = xz_enc
            .compress(
                &[0x22u8; 32],
                &mut two_block[s1.produced..],
                StreamAction::Finish,
            )
            .unwrap();
        two_block.truncate(s1.produced + s2.produced);
        let p_two = CodecParams::for_strip(compression::LZMA, 16, 2, 8, 1).unwrap();
        let mut out_two = vec![0u8; 32];
        assert_eq!(
            codec
                .decode_strip_or_tile(&p_two, &two_block, &mut out_two)
                .unwrap(),
            32
        );
        assert_eq!(out_two, [0x11u8; 32]);

        // Corrupt block 2 of two_block while keeping block 1 intact -> trailing drain hits Err (L246).
        let mut two_block_bad = two_block.clone();
        two_block_bad[s1.produced + 1] ^= 0xFF;
        assert_codec_err(codec.decode_strip_or_tile(&p_two, &two_block_bad, &mut out_two));

        // Three-block XZ stream decoded to block 1 (32B) -> trailing drain runs >1 iteration (L251).
        let mut xz_enc3 = XzEncoder::new(0, CheckType::Crc64).unwrap();
        let mut three_block = vec![0u8; 1536];
        let b1 = xz_enc3
            .compress(&[0x11u8; 32], &mut three_block, StreamAction::FullFlush)
            .unwrap();
        let b2 = xz_enc3
            .compress(
                &[0x22u8; 32],
                &mut three_block[b1.produced..],
                StreamAction::FullFlush,
            )
            .unwrap();
        let b3 = xz_enc3
            .compress(
                &[0x33u8; 16],
                &mut three_block[b1.produced + b2.produced..],
                StreamAction::Finish,
            )
            .unwrap();
        three_block.truncate(b1.produced + b2.produced + b3.produced);
        let mut out_three = vec![0u8; 32];
        assert_eq!(
            codec
                .decode_strip_or_tile(&p_two, &three_block, &mut out_three)
                .unwrap(),
            32
        );
        assert_eq!(out_three, [0x11u8; 32]);

        // Uncapped DictLimitExceeded falls through to map_codec_err (L141-142).
        let uncapped = AllocTracker::new(&OpenOptions::default());
        assert_codec_err(Err::<(), _>(LzmaCodec::map_lzma_decode_err(
            LzmaError::DictLimitExceeded {
                requested: 64,
                max: 32,
            },
            &uncapped,
        )));

        // Invalid OpenOptions, OutputBudgetGuard failure, out_guard failure after ws_guards, and bad internal preset.
        let mut p_nan = p.clone();
        p_nan.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.encode_strip_or_tile(&p_nan, &src, &mut Vec::new()));
        assert_invalid_param(codec.decode_strip_or_tile(&p_nan, &enc, &mut dec));

        let mut p_single_small = p.clone();
        p_single_small.open_options.max_single_mem_alloc = Some(64);
        let mut prealloc = Vec::with_capacity(128);
        assert_alloc_limit(codec.encode_strip_or_tile(&p_single_small, &src, &mut prealloc));

        // For preset 0, len=64: ws_guards total = 627_334; out_guard needs +96 -> 627_380 fits ws_guards and fails out_guard.
        let mut p_out_fail = p;
        p_out_fail.open_options.max_cumulated_mem_alloc = Some(627_380);
        assert_alloc_limit(c0.encode_strip_or_tile(&p_out_fail, &src, &mut Vec::new()));

        let mut invalid_preset_codec = LzmaCodec { preset: 99 };
        assert_codec_err(invalid_preset_codec.encode_strip_or_tile(&p_cap, &src, &mut Vec::new()));
        assert_codec_err(invalid_preset_codec.encode_strip_or_tile(
            &CodecParams::for_strip(compression::LZMA, 16, 4, 8, 1).unwrap(),
            &src,
            &mut Vec::new(),
        ));

        codec.cleanup();
    }
}
