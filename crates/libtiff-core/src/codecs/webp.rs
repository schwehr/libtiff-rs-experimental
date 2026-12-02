// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! WebP (`Compression = 50001`) codec adapter backed by `webp-rs`.

use std::sync::Arc;

use crate::codec_bridge::{
    CodecOptionValue, OutputBudgetGuard, RasterCodec, check_decompression_budget_resolved,
};
use crate::codecs::{Codec, CodecParams};
use crate::common::{
    AllocTracker, OwnedAllocReservation, Photometric, PlanarConfig, Result, TiffError, compression,
};
use crate::tags::tag_ids;
use webp_rs::{
    DecodeOptions, EncodeOptions, PixelFormat, WebpError, WebpFormat, WebpInfo,
    decode_with_options, encode_with_options, probe_info,
};

use super::{req_bool_int, req_i32, strip_actual_rows};

const MAX_WEBP_DIM: u32 = 16_383;
const CLUSTER_HIST_BYTES: usize = 3_328;
const META_G_VEC_BYTES: usize = 1_304 * 4;

struct EncodeWorkspaceGuard {
    _slots: [Option<OwnedAllocReservation>; 11],
    _phase_agg: Option<OwnedAllocReservation>,
}

fn meta_tile_count(width: usize, height: usize, pixels: usize) -> usize {
    let mut hbits = if pixels >= 524_288 { 5u32 } else { 4u32 };
    while hbits < 9 {
        let unit = 1usize << hbits;
        let nt = width.div_ceil(unit).saturating_mul(height.div_ceil(unit));
        if nt <= 64 || nt.saturating_mul(4096) <= pixels.saturating_mul(12) {
            return nt;
        }
        hbits += 1;
    }
    let unit = 1usize << hbits;
    width.div_ceil(unit).saturating_mul(height.div_ceil(unit))
}

fn reserve_guard_slots<const N: usize>(
    tracker: &Arc<AllocTracker>,
    sizes: &[usize; N],
) -> Result<[Option<OwnedAllocReservation>; N]> {
    let mut guards = [const { None }; N];
    for (slot, &bytes) in guards.iter_mut().zip(sizes) {
        if bytes > 0 {
            let mut g = OwnedAllocReservation::zero(Arc::clone(tracker));
            g.resize(u64::try_from(bytes).unwrap_or(u64::MAX))?;
            *slot = Some(g);
        }
    }
    Ok(guards)
}

/// Pure-Rust `WEBP` (`Compression = 50001`) TIFF raster codec.
#[derive(Debug, Clone)]
pub struct WebpCodec {
    level: i32,
    lossless: bool,
    lossless_exact: bool,
}

impl Default for WebpCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl WebpCodec {
    /// Creates a `WEBP` codec with `libtiff` defaults
    /// (`WEBP_LEVEL = 75`, `WEBP_LOSSLESS = false`, `WEBP_LOSSLESS_EXACT = true`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level: 75,
            lossless: false,
            lossless_exact: true,
        }
    }

    fn pixel_format(params: &CodecParams) -> Result<(PixelFormat, usize)> {
        if params.bits_per_sample != 8 || params.planar_config != PlanarConfig::Contig {
            return Err(TiffError::CodecError(format!(
                "WEBP requires 8-bit contiguous RGB/RGBA (got bps={}, planar={:?})",
                params.bits_per_sample, params.planar_config
            )));
        }
        if !matches!(params.photometric, Photometric::Rgb) {
            return Err(TiffError::CodecError(format!(
                "WEBP requires Photometric::Rgb (got {:?})",
                params.photometric
            )));
        }
        match params.samples_per_pixel {
            3 => Ok((PixelFormat::Rgb, 3)),
            4 => Ok((PixelFormat::Rgba, 4)),
            spp => Err(TiffError::CodecError(format!(
                "WEBP supports 3 (RGB) or 4 (RGBA) samples per pixel (got {spp})"
            ))),
        }
    }

    fn validate_dims(width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || width > MAX_WEBP_DIM || height > MAX_WEBP_DIM {
            return Err(TiffError::InvalidDimensions(format!(
                "WEBP dimensions {width}x{height} outside 1..={MAX_WEBP_DIM}"
            )));
        }
        Ok(())
    }

    fn strile_geometry_checked(
        params: &CodecParams,
        buf_len: usize,
    ) -> Result<(PixelFormat, usize, u32, u32, usize)> {
        let (fmt, ch) = Self::pixel_format(params)?;
        let (width, max_rows) = super::strile_geometry(params)?;
        #[cfg(target_pointer_width = "64")]
        let row_bytes = (width as usize) * ch;
        #[cfg(not(target_pointer_width = "64"))]
        let row_bytes = super::checked_product3(width as usize, ch, 1, "WEBP row bytes overflow")?;
        let rows = strip_actual_rows(params.is_tiled, max_rows, buf_len, row_bytes)?;
        Self::validate_dims(width, rows)?;
        Ok((fmt, ch, width, rows, row_bytes))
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

    fn map_webp_err(
        err: WebpError,
        context: &str,
        tracker: &AllocTracker,
        requested_hint: u64,
    ) -> TiffError {
        match err {
            WebpError::AllocationLimitExceeded(_) if tracker.is_capped() => {
                let limit = tracker.remaining_cumulated().unwrap_or(0);
                TiffError::AllocationLimitExceeded {
                    requested: requested_hint.max(limit.saturating_add(1)),
                    limit,
                }
            }
            other => super::map_codec_err(context, other),
        }
    }

    fn reserve_encode_workspace(
        tracker: &Arc<AllocTracker>,
        width: u32,
        rows: u32,
        ch: usize,
        single_channel: bool,
        enc_opts: &EncodeOptions,
        out_est: usize,
    ) -> Result<Option<EncodeWorkspaceGuard>> {
        if !tracker.is_capped() {
            return Ok(None);
        }
        let pixels = (width as usize).saturating_mul(rows as usize);
        let hash_bytes = if pixels >= 1024 {
            (1usize << 18).saturating_mul(4)
        } else {
            0
        };
        let can_meta = pixels >= 16_384
            && ((enc_opts.lossless && enc_opts.level >= 3)
                || (!enc_opts.lossless && ch == 4 && enc_opts.alpha_compression));
        let (sizes, hash_slots) = if enc_opts.lossless {
            let argb = pixels.saturating_mul(4);
            let (hs_a, hs_b, hs_c, hs_d) = if enc_opts.level > 0 {
                (65_536usize, 65_536, 32_768, 8_192)
            } else {
                (32_768usize, 32_768, 32_768, 32_768)
            };
            if enc_opts.level == 0 {
                let work = pixels.saturating_mul(4);
                let raw = pixels.saturating_mul(8);
                let tokens = pixels.saturating_mul(16);
                let writer_ws = out_est.max(pixels.saturating_mul(4));
                (
                    [
                        argb, work, raw, tokens, hs_a, hs_b, hs_c, hs_d, 32_768, writer_ws, 0,
                    ],
                    [0usize; 4],
                )
            } else {
                let pred_work = pixels.saturating_mul(16);
                let dp_a = pixels.saturating_mul(16);
                let dp_b = pixels.saturating_mul(16);
                let (hash_mode, prev_mode) =
                    if hash_bytes > 0 && (!single_channel || enc_opts.level >= 5) {
                        (hash_bytes, pixels.saturating_mul(4))
                    } else {
                        (0, 0)
                    };
                let (hash4, prev4) = if enc_opts.level >= 3 && hash_bytes > 0 {
                    (hash_bytes, pixels.saturating_mul(4))
                } else {
                    (0, 0)
                };
                (
                    [
                        argb, pred_work, dp_a, dp_b, hs_a, hs_b, hs_c, hs_d, out_est, 0, 0,
                    ],
                    [hash_mode, prev_mode, hash4, prev4],
                )
            }
        } else {
            let mbs = (width as usize)
                .div_ceil(16)
                .saturating_mul((rows as usize).div_ceil(16));
            let yuv = pixels.saturating_add(
                (width as usize)
                    .div_ceil(2)
                    .saturating_mul((rows as usize).div_ceil(2))
                    .saturating_mul(2),
            );
            let mb_work = mbs.saturating_mul(2048).max(4096);
            if ch == 4 {
                let comp = usize::from(enc_opts.alpha_compression);
                let alph_work = comp.saturating_mul(pixels.saturating_mul(16));
                let (hs_a, hs_b, hs_c, hs_d) = (
                    comp.saturating_mul(65_536),
                    comp.saturating_mul(65_536),
                    comp.saturating_mul(20_480),
                    comp.saturating_mul(16_384),
                );
                (
                    [
                        yuv,
                        mb_work,
                        pixels.saturating_mul(6),
                        alph_work,
                        alph_work,
                        alph_work,
                        hs_a,
                        hs_b,
                        hs_c,
                        hs_d,
                        out_est,
                    ],
                    [
                        comp.saturating_mul(hash_bytes),
                        comp.saturating_mul(hash_bytes),
                        0,
                        0,
                    ],
                )
            } else {
                ([yuv, mb_work, out_est, 0, 0, 0, 0, 0, 0, 0, 0], [0usize; 4])
            }
        };

        let guards = reserve_guard_slots(tracker, &sizes)?;
        let mut hash_sum = 0usize;
        for b in hash_slots {
            tracker.check_single(u64::try_from(b).unwrap_or(u64::MAX))?;
            hash_sum = hash_sum.saturating_add(b);
        }
        let meta_sum = if can_meta {
            let nt = meta_tile_count(width as usize, rows as usize, pixels);
            let cl_n = nt.min(64);
            let tile_hists_b = nt.saturating_mul(CLUSTER_HIST_BYTES);
            let clusters_b = cl_n.saturating_mul(CLUSTER_HIST_BYTES);
            tracker.check_single(u64::try_from(tile_hists_b).unwrap_or(u64::MAX))?;
            tracker.check_single(u64::try_from(clusters_b).unwrap_or(u64::MAX))?;
            tracker.check_single(u64::try_from(META_G_VEC_BYTES).unwrap_or(u64::MAX))?;
            let meta_g = nt
                .saturating_add(cl_n.saturating_mul(3))
                .saturating_mul(META_G_VEC_BYTES);
            tile_hists_b
                .saturating_add(clusters_b.saturating_mul(3))
                .saturating_add(meta_g)
        } else {
            0
        };
        let phase_bytes = hash_sum.max(meta_sum);
        let phase_agg = if phase_bytes > 0 {
            Some(
                tracker
                    .try_alloc_owned_aggregate(u64::try_from(phase_bytes).unwrap_or(u64::MAX))?,
            )
        } else {
            None
        };
        Ok(Some(EncodeWorkspaceGuard {
            _slots: guards,
            _phase_agg: phase_agg,
        }))
    }

    fn reserve_decode_workspace(
        tracker: &Arc<AllocTracker>,
        width: u32,
        rows: u32,
        ch: usize,
        info: WebpInfo,
    ) -> Result<(
        [Option<OwnedAllocReservation>; 12],
        Option<OwnedAllocReservation>,
    )> {
        let pixels = (width as usize).saturating_mul(rows as usize);
        match info.format {
            WebpFormat::Lossless => {
                let sizes = [
                    pixels.saturating_mul(4),
                    12_288,
                    6_144,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ];
                let guards = reserve_guard_slots(tracker, &sizes)?;
                Ok((guards, None))
            }
            WebpFormat::Lossy => {
                let mb_w = (width as usize).div_ceil(16);
                let y_stride = mb_w.saturating_mul(16);
                let uv_stride = mb_w.saturating_mul(8);
                let sizes = [
                    y_stride.saturating_mul(24),
                    uv_stride.saturating_mul(14),
                    uv_stride.saturating_mul(14),
                    width as usize,
                    width as usize,
                    (width as usize).saturating_mul(ch),
                    mb_w.saturating_mul(4),
                    mb_w.saturating_mul(9),
                    y_stride,
                    uv_stride,
                    uv_stride,
                    mb_w.saturating_mul(2)
                        .saturating_add(256)
                        .saturating_add(if info.has_alpha { pixels } else { 0 }),
                ];
                let guards = reserve_guard_slots(tracker, &sizes)?;
                let alpha_extra =
                    if info.has_alpha {
                        let argb_b = pixels.saturating_mul(4);
                        tracker.check_single(u64::try_from(argb_b).unwrap_or(u64::MAX))?;
                        tracker.check_single(12_288)?;
                        let packed_max = if width <= 1 {
                            pixels
                        } else {
                            (width as usize)
                                .div_ceil(2)
                                .saturating_mul(rows as usize)
                                .saturating_mul(4)
                        };
                        let alph_phase = argb_b.saturating_add(packed_max).saturating_add(18_432);
                        let vp8_sum: usize = sizes.iter().copied().sum();
                        let vp8_plus_out = vp8_sum.saturating_add(pixels.saturating_mul(ch));
                        let extra = alph_phase.saturating_sub(vp8_plus_out);
                        if extra > 0 {
                            Some(tracker.try_alloc_owned_aggregate(
                                u64::try_from(extra).unwrap_or(u64::MAX),
                            )?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                Ok((guards, alpha_extra))
            }
        }
    }
}

impl Codec for WebpCodec {
    fn name(&self) -> &'static str {
        "WEBP"
    }

    fn scheme(&self) -> u16 {
        compression::WEBP
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = Self::pixel_format(params)?;
        let (w, h) = super::strile_geometry(params)?;
        Self::validate_dims(w, h)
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
        let (fmt, ch, width, expected_rows, _) =
            Self::strile_geometry_checked(params, output.len())?;
        let (tracker, _frame_guard) =
            check_decompression_budget_resolved(params, input.len(), output.len(), output.len())?;

        let probed = probe_info(input).ok();
        let mut dec_opts = DecodeOptions::default();
        dec_opts.max_pixels = dec_opts
            .max_pixels
            .min(u64::from(width).saturating_mul(u64::from(expected_rows)));
        if let Some(cap) = Self::effective_mem_cap(params, &tracker) {
            let eff_ch = if probed.is_some_and(|i| i.format == WebpFormat::Lossless) {
                ch.max(4)
            } else {
                ch
            };
            let max_px = cap / u64::try_from(eff_ch).unwrap_or(4);
            dec_opts.max_pixels = dec_opts.max_pixels.min(max_px);
        }

        if let Some(info) = probed
            && (info.width != width || info.height != expected_rows)
        {
            return Err(TiffError::CodecError(format!(
                "WEBP frame dimensions {}x{} do not match expected {width}x{expected_rows}",
                info.width, info.height
            )));
        }

        let (mut dec_out_guard, dec_work_guard) = if tracker.is_capped()
            && let Some(info) = probed
        {
            let pixels = (width as usize).saturating_mul(expected_rows as usize);
            let out_bytes = pixels.saturating_mul(ch);
            let mut g_out = OwnedAllocReservation::zero(Arc::clone(&tracker));
            g_out.resize(u64::try_from(out_bytes).unwrap_or(u64::MAX))?;
            let work = Self::reserve_decode_workspace(&tracker, width, expected_rows, ch, info)?;
            (Some(g_out), Some(work))
        } else {
            (None, None)
        };
        dec_opts.max_memory_bytes = tracker.remaining_cumulated().map(|r| {
            usize::try_from(r)
                .unwrap_or(usize::MAX)
                .saturating_add(18_432)
        });
        dec_opts.max_single_alloc_bytes = params
            .open_options
            .max_single_mem_alloc
            .map(|s| usize::try_from(s).unwrap_or(usize::MAX));

        let decoded = match decode_with_options(input, fmt, &dec_opts) {
            Ok(img) => img,
            Err(err) => {
                return Err(Self::map_webp_err(
                    err,
                    "webp-rs decode",
                    &tracker,
                    u64::try_from(output.len()).unwrap_or(u64::MAX),
                ));
            }
        };
        drop(dec_work_guard);
        output.copy_from_slice(&decoded.pixels);
        drop(decoded);
        if let Some(ref mut g) = dec_out_guard {
            g.release_all();
        }
        Ok(output.len())
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = Self::pixel_format(params)?;
        let (w, h) = super::strile_geometry(params)?;
        Self::validate_dims(w, h)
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
        let (fmt, ch, width, rows, row_bytes) = Self::strile_geometry_checked(params, input.len())?;
        let tracker = params.resolved_tracker()?;
        let mut out_guard =
            OutputBudgetGuard::new(Arc::clone(&tracker), params.alloc_tracker.is_some(), output)?;
        let enc_opts = if self.lossless {
            // Map TIFFTAG_WEBP_LEVEL (0..=100) cleanly to VP8L effort level 0..=9.
            let eff_level = u8::try_from((self.level.clamp(0, 100) * 9 + 50) / 100).unwrap_or(6);
            EncodeOptions {
                lossless: true,
                level: eff_level,
                exact: self.lossless_exact,
                ..EncodeOptions::default()
            }
        } else {
            let q = u16::try_from(self.level.clamp(0, 100)).unwrap_or(75);
            EncodeOptions {
                lossless: false,
                quality: f32::from(q),
                ..EncodeOptions::default()
            }
        };
        let pixels = (width as usize).saturating_mul(rows as usize);
        let single_channel = enc_opts.lossless
            && tracker.is_capped()
            && input
                .chunks_exact(ch)
                .all(|px| px[0] == px[1] && px[1] == px[2] && (ch == 3 || px[3] == 255));
        let out_est = if enc_opts.lossless {
            pixels.saturating_mul(ch).max(4096)
        } else {
            (pixels.saturating_mul(ch) / 2).max(4096)
        };
        let ws_guards = Self::reserve_encode_workspace(
            &tracker,
            width,
            rows,
            ch,
            single_channel,
            &enc_opts,
            out_est,
        )?;
        out_guard.ensure_capacity(output, out_est)?;

        let est_u64 = u64::try_from(out_est).unwrap_or(u64::MAX);
        let encoded = match encode_with_options(input, width, rows, row_bytes, fmt, &enc_opts) {
            Ok(bytes) => bytes,
            Err(e) => return Err(Self::map_webp_err(e, "webp-rs encode", &tracker, est_u64)),
        };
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

impl RasterCodec for WebpCodec {
    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::WEBP_LEVEL => {
                let lvl = req_i32(value, "TIFFTAG_WEBP_LEVEL")?;
                if !(0..=100).contains(&lvl) {
                    return Err(TiffError::InvalidParameter(format!(
                        "TIFFTAG_WEBP_LEVEL {lvl} outside 0..=100"
                    )));
                }
                self.level = lvl;
                Ok(true)
            }
            tag_ids::WEBP_LOSSLESS => {
                self.lossless = req_bool_int(value, "TIFFTAG_WEBP_LOSSLESS")?;
                Ok(true)
            }
            tag_ids::WEBP_LOSSLESS_EXACT => {
                self.lossless_exact = req_bool_int(value, "TIFFTAG_WEBP_LOSSLESS_EXACT")?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::WEBP_LEVEL => Some(CodecOptionValue::I32(self.level)),
            tag_ids::WEBP_LOSSLESS => Some(CodecOptionValue::I32(i32::from(self.lossless))),
            tag_ids::WEBP_LOSSLESS_EXACT => {
                Some(CodecOptionValue::I32(i32::from(self.lossless_exact)))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::OpenOptions;

    #[test]
    fn webp_roundtrip_options_and_validation_edges() {
        let mut codec = WebpCodec::new();
        assert_eq!(codec.name(), "WEBP");
        assert_eq!(codec.scheme(), compression::WEBP);
        assert_eq!(
            codec.get_option(tag_ids::WEBP_LEVEL),
            Some(CodecOptionValue::I32(75))
        );
        assert_eq!(
            codec.get_option(tag_ids::WEBP_LOSSLESS),
            Some(CodecOptionValue::I32(0))
        );
        assert_eq!(
            codec.get_option(tag_ids::WEBP_LOSSLESS_EXACT),
            Some(CodecOptionValue::I32(1))
        );
        assert_eq!(codec.get_option(tag_ids::COMPRESSION), None);

        assert_eq!(
            codec.set_option(tag_ids::COMPRESSION, &CodecOptionValue::I32(1)),
            Ok(false)
        );
        assert!(
            codec
                .set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(101))
                .is_err()
        );
        assert_eq!(
            codec.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(90)),
            Ok(true)
        );
        assert_eq!(
            codec.set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::I32(1)),
            Ok(true)
        );
        assert_eq!(
            codec.set_option(tag_ids::WEBP_LOSSLESS_EXACT, &CodecOptionValue::I32(0)),
            Ok(true)
        );

        let mut bad_bps = CodecParams::for_strip(compression::WEBP, 8, 8, 16, 3).unwrap();
        bad_bps.photometric = Photometric::Rgb;
        assert!(codec.setup_encode(&bad_bps).is_err());

        let bad_photo = CodecParams::for_strip(compression::WEBP, 8, 8, 8, 3).unwrap();
        assert!(codec.setup_decode(&bad_photo).is_err());

        let mut bad_spp = CodecParams::for_strip(compression::WEBP, 8, 8, 8, 2).unwrap();
        bad_spp.photometric = Photometric::Rgb;
        assert!(codec.setup_encode(&bad_spp).is_err());

        let mut bad_dim = CodecParams::for_strip(compression::WEBP, 17_000, 8, 8, 3).unwrap();
        bad_dim.photometric = Photometric::Rgb;
        assert!(codec.setup_decode(&bad_dim).is_err());

        for (lossless, spp) in [(false, 3u16), (false, 4), (true, 3), (true, 4)] {
            codec
                .set_option(
                    tag_ids::WEBP_LOSSLESS,
                    &CodecOptionValue::I32(i32::from(lossless)),
                )
                .unwrap();
            let w = 32u32;
            let h = 32u32;
            let mut params = CodecParams::for_strip(compression::WEBP, w, h, 8, spp).unwrap();
            params.photometric = Photometric::Rgb;
            let pixels: Vec<u8> = (0..(w * h * u32::from(spp)) as usize)
                .map(|i| (i * 37).to_le_bytes()[0])
                .collect();
            codec.setup_encode(&params).unwrap();
            codec.pre_encode(&params, 0).unwrap();
            let mut encoded = Vec::new();
            codec
                .encode_strip_or_tile(&params, &pixels, &mut encoded)
                .unwrap();
            codec.post_encode(&params, &mut encoded).unwrap();

            codec.setup_decode(&params).unwrap();
            codec.pre_decode(&params, 0).unwrap();
            let mut decoded = vec![0u8; pixels.len()];
            let written = codec
                .decode_strip_or_tile(&params, &encoded, &mut decoded)
                .unwrap();
            assert_eq!(written, pixels.len());
            if lossless && spp == 3 {
                assert_eq!(decoded, pixels);
            }

            // Dimension mismatch via probe_info returns CodecError without decoding.
            let mut wrong = CodecParams::for_strip(compression::WEBP, 16, 64, 8, spp).unwrap();
            wrong.photometric = Photometric::Rgb;
            assert!(
                codec
                    .decode_strip_or_tile(&wrong, &encoded, &mut decoded)
                    .is_err()
            );
        }
        // Invalid WebP bitstream errors cleanly cleanly even when probed fails.
        let mut p_ok = CodecParams::for_strip(compression::WEBP, 4, 4, 8, 3).unwrap();
        p_ok.photometric = Photometric::Rgb;
        assert!(
            codec
                .decode_strip_or_tile(&p_ok, b"not-webp", &mut [0u8; 48])
                .is_err()
        );
        codec.cleanup();
    }

    #[test]
    fn webp_enforces_4k_encode_cap_and_remaining_cumulated_decode_cap() {
        let w = 256u32;
        let h = 171u32; // ~131 KiB RGB
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| (i * 19).to_le_bytes()[0])
            .collect();
        let rgba: Vec<u8> = (0..(w * h * 4) as usize)
            .map(|i| (i * 23).to_le_bytes()[0])
            .collect();

        // SAFE-S1T19-W3R-002: 4 KiB cap rejects lossy RGB/RGBA and lossless levels cleanly.
        for (lossless, level, spp, src) in [
            (false, 75, 3u16, rgb.as_slice()),
            (false, 75, 4u16, rgba.as_slice()),
            (true, 0, 3u16, rgb.as_slice()),
            (true, 75, 3u16, rgb.as_slice()),
        ] {
            let mut c = WebpCodec::new();
            c.set_option(
                tag_ids::WEBP_LOSSLESS,
                &CodecOptionValue::I32(i32::from(lossless)),
            )
            .unwrap();
            c.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(level))
                .unwrap();
            let mut params = CodecParams::for_strip(compression::WEBP, w, h, 8, spp).unwrap();
            params.photometric = Photometric::Rgb;
            params.open_options = OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            };
            let mut out = Vec::new();
            let err = c.encode_strip_or_tile(&params, src, &mut out).unwrap_err();
            crate::codecs::test_asserts::assert_alloc_limit(Err::<(), _>(err));
            assert_eq!(out.capacity(), 0);
        }

        // SAFE-S1T19-W3R-001: decode_strip_or_tile enforces remaining_cumulated() for both Lossy and Lossless.
        for (lossless, spp, src) in [(false, 3u16, rgb.as_slice()), (true, 4u16, rgba.as_slice())] {
            let mut enc = WebpCodec::new();
            enc.set_option(
                tag_ids::WEBP_LOSSLESS,
                &CodecOptionValue::I32(i32::from(lossless)),
            )
            .unwrap();
            let mut p_enc = CodecParams::for_strip(compression::WEBP, w, h, 8, spp).unwrap();
            p_enc.photometric = Photometric::Rgb;
            let mut bitstream = Vec::new();
            enc.encode_strip_or_tile(&p_enc, src, &mut bitstream)
                .unwrap();

            let cap = 256u64 * 1024;
            let tracker = Arc::new(AllocTracker::new(&OpenOptions {
                max_cumulated_mem_alloc: Some(cap),
                ..OpenOptions::default()
            }));
            let mut hold = OwnedAllocReservation::zero(Arc::clone(&tracker));
            hold.resize(cap - 8192).unwrap();
            let mut p_dec = p_enc;
            p_dec.alloc_tracker = Some(Arc::clone(&tracker));
            let mut dec_out = vec![0u8; src.len()];
            let err = enc
                .decode_strip_or_tile(&p_dec, &bitstream, &mut dec_out)
                .unwrap_err();
            crate::codecs::test_asserts::assert_alloc_limit(Err::<usize, _>(err));
            drop(hold);
        }
    }

    #[test]
    fn webp_capped_encode_decode_work_guards_and_error_paths() {
        use crate::codecs::test_asserts::{
            assert_alloc_limit, assert_codec_err, assert_invalid_param,
        };

        let mut codec = WebpCodec::default();
        assert!(
            codec
                .set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::Bytes(vec![]))
                .is_err()
        );
        assert!(
            codec
                .set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::Bytes(vec![]))
                .is_err()
        );
        assert!(
            codec
                .set_option(
                    tag_ids::WEBP_LOSSLESS_EXACT,
                    &CodecOptionValue::Bytes(vec![])
                )
                .is_err()
        );

        // strile_geometry_checked and budget error propagation inside encode/decode.
        let mut p_bad = CodecParams::for_strip(compression::WEBP, 8, 8, 16, 3).unwrap();
        p_bad.photometric = Photometric::Rgb;
        assert_codec_err(codec.encode_strip_or_tile(&p_bad, &[0u8; 8 * 8 * 6], &mut Vec::new()));
        assert_codec_err(codec.decode_strip_or_tile(&p_bad, &[], &mut [0u8; 8 * 8 * 6]));

        p_bad.bits_per_sample = 8;
        p_bad.image_width = 0;
        assert!(
            codec
                .encode_strip_or_tile(&p_bad, &[0u8; 16], &mut Vec::new())
                .is_err()
        );
        assert!(
            codec
                .decode_strip_or_tile(&p_bad, &[], &mut [0u8; 16])
                .is_err()
        );

        p_bad.image_width = 8;
        assert!(
            codec
                .encode_strip_or_tile(&p_bad, &[0u8; 5], &mut Vec::new())
                .is_err()
        );

        p_bad.image_length = 20_000;
        p_bad.rows_per_strip = 20_000;
        assert!(
            codec
                .encode_strip_or_tile(&p_bad, &vec![0u8; 8 * 20_000 * 3], &mut Vec::new())
                .is_err()
        );

        // Invalid OpenOptions and pre-allocated OutputBudgetGuard errors.
        let mut p_nan = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 3).unwrap();
        p_nan.photometric = Photometric::Rgb;
        p_nan.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(codec.encode_strip_or_tile(&p_nan, &[0u8; 96], &mut Vec::new()));
        assert_invalid_param(codec.decode_strip_or_tile(&p_nan, &[], &mut [0u8; 96]));

        let mut p_small_single = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 3).unwrap();
        p_small_single.photometric = Photometric::Rgb;
        p_small_single.open_options.max_single_mem_alloc = Some(64);
        let mut prealloc = Vec::with_capacity(128);
        assert_alloc_limit(codec.encode_strip_or_tile(&p_small_single, &[0u8; 96], &mut prealloc));

        // Capped encode & decode success across Lossy RGB, Lossy RGBA (with alpha), and Lossless (>=1024 px).
        let (w, h) = (32u32, 32u32);
        let rgb: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| (i * 17).to_le_bytes()[0])
            .collect();
        let mut rgba: Vec<u8> = (0..(w * h * 4) as usize)
            .map(|i| (i * 29).to_le_bytes()[0])
            .collect();
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 128;
        }

        for (lossless, spp, src) in [
            (false, 3u16, rgb.as_slice()),
            (false, 4u16, rgba.as_slice()),
            (true, 4u16, rgba.as_slice()),
        ] {
            let mut c = WebpCodec::default();
            c.set_option(
                tag_ids::WEBP_LOSSLESS,
                &CodecOptionValue::I32(i32::from(lossless)),
            )
            .unwrap();
            let mut p_cap = CodecParams::for_strip(compression::WEBP, w, h, 8, spp).unwrap();
            p_cap.photometric = Photometric::Rgb;
            p_cap.open_options = OpenOptions {
                max_single_mem_alloc: Some(4 * 1024 * 1024),
                max_cumulated_mem_alloc: Some(8 * 1024 * 1024),
                ..OpenOptions::default()
            };
            let mut enc = Vec::new();
            c.encode_strip_or_tile(&p_cap, src, &mut enc).unwrap();

            let mut dec = vec![0u8; src.len()];
            assert_eq!(
                c.decode_strip_or_tile(&p_cap, &enc, &mut dec).unwrap(),
                src.len()
            );

            // Single-only cap enforces per-allocation decode workspace checks via tracker.is_capped().
            let mut p_single_only = p_cap.clone();
            p_single_only.open_options.max_cumulated_mem_alloc = None;
            assert_eq!(
                c.decode_strip_or_tile(&p_single_only, &enc, &mut dec)
                    .unwrap(),
                src.len()
            );

            // Tight remaining_cumulated() where g_out succeeds (>= out_bytes) and g_work fails (< out_bytes + work_bytes).
            let out_bytes = (w * h * u32::from(spp)) as u64;
            let tight = Arc::new(AllocTracker::new(&OpenOptions {
                max_cumulated_mem_alloc: Some(out_bytes + 128),
                ..OpenOptions::default()
            }));
            let mut p_work_fail = CodecParams::for_strip(compression::WEBP, w, h, 8, spp).unwrap();
            p_work_fail.photometric = Photometric::Rgb;
            p_work_fail.alloc_tracker = Some(tight);
            assert_alloc_limit(c.decode_strip_or_tile(&p_work_fail, &enc, &mut dec));
        }

        // out_guard.ensure_capacity(output, out_est) failure after reserve_encode_workspace succeeds.
        // Lossy 8x4 RGB workspace: yuv(48) + mb_work(4096) + out_est(4096) = 8240; 2*out_est needs 12336.
        let mut p_out_fail = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 3).unwrap();
        p_out_fail.photometric = Photometric::Rgb;
        p_out_fail.open_options.max_cumulated_mem_alloc = Some(9000);
        assert_alloc_limit(codec.encode_strip_or_tile(&p_out_fail, &[0u8; 96], &mut Vec::new()));

        // Direct map_webp_err coverage for capped/uncapped AllocationLimitExceeded and non-limit errors.
        let uncapped = AllocTracker::new(&OpenOptions::default());
        let capped = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        });
        assert_alloc_limit(Err::<(), _>(WebpCodec::map_webp_err(
            WebpError::AllocationLimitExceeded("cap"),
            "webp-rs decode",
            &capped,
            128,
        )));
        assert_codec_err(Err::<(), _>(WebpCodec::map_webp_err(
            WebpError::AllocationLimitExceeded("cap"),
            "webp-rs decode",
            &uncapped,
            128,
        )));
        assert_codec_err(Err::<(), _>(WebpCodec::map_webp_err(
            WebpError::InvalidBitstream("bad"),
            "webp-rs encode",
            &capped,
            128,
        )));

        assert_eq!(meta_tile_count(128, 128, 16_384), 64);
        assert_eq!(meta_tile_count(1024, 512, 524_288), 512);
        assert_eq!(meta_tile_count(16_383, 2, 32_766), 64);
        assert_eq!(meta_tile_count(100_000, 1, 100_000), 196);
    }
}
