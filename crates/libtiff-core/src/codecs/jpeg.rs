// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! JPEG DCT / Lossless (`Compression = 7`) codec adapter backed by `jpeg-rs`.
//!
//! Supports 8-bit Baseline (`SOF0`), 12-bit Extended Sequential (`SOF1`), Lossless `SOF3`
//! (`JPEGPROC = 14` or `BitsPerSample = 16`), `TIFFTAG_JPEGQUALITY`, `TIFFTAG_JPEGCOLORMODE`
//! (`RAW`/`RGB`), `TIFFTAG_JPEGTABLESMODE` (`QUANT`/`HUFF`), `TIFFTAG_JPEGTABLES` abbreviated
//! streams, and `YCbCrSubSampling` `[H, V]` inference.

use core::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::codec_bridge::{
    CodecOptionValue, OutputBudgetGuard, RasterCodec, TrackedSlot,
    check_decompression_budget_resolved,
};
use crate::codecs::{Codec, CodecParams};
use crate::common::{
    AllocTracker, ByteOrder, OwnedAllocReservation, Photometric, PlanarConfig, Result,
    SampleFormat, TiffError, compression,
};
use crate::strile::StrileLayout;
use crate::tags::{TagValue, tag_ids};
use jpeg_rs::{
    ColorSpace, DecodeOptions, DecodeWorkspace, EncodeConfig, EncodeWorkspace, EncodingMode,
    JpegError, SampleBuffer, Subsampling, Tables, TablesMode, decode_raw_mcu,
    decode_with_workspace_view, encode_raw_mcu_u8, encode_raw_mcu_u16, encode_tables_only,
    encode_with_tables_u16, encode_with_tables_workspace_u8_into, parse_tables_stream,
    raw_mcu_buffer_len,
};

use super::{lift_codec, req_i32, req_u32, strile_geometry};

const ENCODE_WS_TABLES_BYTES: u64 = 100 * 1024;

/// `TIFFTAG_JPEGCOLORMODE`: raw JPEG/YCbCr samples (`0`, default).
pub const JPEGCOLORMODE_RAW: i32 = 0;

/// `TIFFTAG_JPEGCOLORMODE`: convert YCbCr <-> RGB automatically (`1`).
pub const JPEGCOLORMODE_RGB: i32 = 1;

/// `TIFFTAG_JPEGTABLESMODE`: emit quantization tables in `JPEGTables` (`1`).
pub const JPEGTABLESMODE_QUANT: u32 = 1;

/// `TIFFTAG_JPEGTABLESMODE`: emit Huffman tables in `JPEGTables` (`2`).
pub const JPEGTABLESMODE_HUFF: u32 = 2;

/// `TIFFTAG_JPEGPROC`: Baseline / Extended DCT (`1`, default).
pub const JPEGPROC_BASELINE: u32 = 1;

/// `TIFFTAG_JPEGPROC`: Lossless Huffman predictive coding (`14`, `SOF3`).
pub const JPEGPROC_LOSSLESS: u32 = 14;

/// Pure-Rust `JPEG` (`Compression = 7`) TIFF raster codec.
pub struct JpegCodec {
    quality: i32,
    color_mode: i32,
    tables_mode: u32,
    jpeg_proc: u32,
    explicit_subsampling: Option<[u8; 2]>,
    observed_subsampling: AtomicU32,
    observed_strip_shape: AtomicU32,
    observed_rps: AtomicU32,
    strip_counter: u32,
    jpeg_tables: Option<Vec<u8>>,
    parsed_tables: Option<Tables>,
    pending_jpegtables_sync: bool,
    scratch_u16: Vec<u16>,
    encode_ws: EncodeWorkspace,
    decode_ws: DecodeWorkspace,
    cached_encode_cfg: Option<(u16, u16, Photometric, PlanarConfig, EncodeConfig)>,
    jpeg_tables_res: TrackedSlot,
    scratch_u16_res: TrackedSlot,
    encode_ws_tables_res: TrackedSlot,
    encode_ws_tables_peak: u64,
    encode_ws_scratch_res: TrackedSlot,
    encode_ws_scratch_peak: u64,
    decode_ws_out_res: TrackedSlot,
    decode_ws_out_peak: u64,
    decode_ws_strip_res: TrackedSlot,
    decode_ws_strip_peak: u64,
    decode_ws_huff_res: TrackedSlot,
    decode_ws_huff_peak: u64,
    last_tracker: Option<Arc<AllocTracker>>,
}

impl core::fmt::Debug for JpegCodec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegCodec")
            .field("quality", &self.quality)
            .field("color_mode", &self.color_mode)
            .field("tables_mode", &self.tables_mode)
            .field("jpeg_proc", &self.jpeg_proc)
            .field("has_tables", &self.jpeg_tables.is_some())
            .finish_non_exhaustive()
    }
}

impl Clone for JpegCodec {
    fn clone(&self) -> Self {
        Self {
            quality: self.quality,
            color_mode: self.color_mode,
            tables_mode: self.tables_mode,
            jpeg_proc: self.jpeg_proc,
            explicit_subsampling: self.explicit_subsampling,
            observed_subsampling: AtomicU32::new(self.observed_subsampling.load(Ordering::Relaxed)),
            observed_strip_shape: AtomicU32::new(self.observed_strip_shape.load(Ordering::Relaxed)),
            observed_rps: AtomicU32::new(self.observed_rps.load(Ordering::Relaxed)),
            strip_counter: self.strip_counter,
            jpeg_tables: None,
            parsed_tables: self.parsed_tables.clone(),
            pending_jpegtables_sync: false,
            scratch_u16: Vec::new(),
            encode_ws: EncodeWorkspace::new(),
            decode_ws: DecodeWorkspace::new(),
            cached_encode_cfg: None,
            jpeg_tables_res: TrackedSlot::new(),
            scratch_u16_res: TrackedSlot::new(),
            encode_ws_tables_res: TrackedSlot::new(),
            encode_ws_tables_peak: 0,
            encode_ws_scratch_res: TrackedSlot::new(),
            encode_ws_scratch_peak: 0,
            decode_ws_out_res: TrackedSlot::new(),
            decode_ws_out_peak: 0,
            decode_ws_strip_res: TrackedSlot::new(),
            decode_ws_strip_peak: 0,
            decode_ws_huff_res: TrackedSlot::new(),
            decode_ws_huff_peak: 0,
            last_tracker: None,
        }
    }
}

impl Default for JpegCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegCodec {
    /// Creates a `JPEG` codec with `libtiff` defaults (`quality = 75`, `color_mode = RAW`,
    /// `tables_mode = QUANT | HUFF`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            quality: 75,
            color_mode: JPEGCOLORMODE_RAW,
            tables_mode: JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF,
            jpeg_proc: JPEGPROC_BASELINE,
            explicit_subsampling: None,
            observed_subsampling: AtomicU32::new(0),
            observed_strip_shape: AtomicU32::new(0),
            observed_rps: AtomicU32::new(0),
            strip_counter: 0,
            jpeg_tables: None,
            parsed_tables: None,
            pending_jpegtables_sync: false,
            scratch_u16: Vec::new(),
            encode_ws: EncodeWorkspace::new(),
            decode_ws: DecodeWorkspace::new(),
            cached_encode_cfg: None,
            jpeg_tables_res: TrackedSlot::new(),
            scratch_u16_res: TrackedSlot::new(),
            encode_ws_tables_res: TrackedSlot::new(),
            encode_ws_tables_peak: 0,
            encode_ws_scratch_res: TrackedSlot::new(),
            encode_ws_scratch_peak: 0,
            decode_ws_out_res: TrackedSlot::new(),
            decode_ws_out_peak: 0,
            decode_ws_strip_res: TrackedSlot::new(),
            decode_ws_strip_peak: 0,
            decode_ws_huff_res: TrackedSlot::new(),
            decode_ws_huff_peak: 0,
            last_tracker: None,
        }
    }

    /// Inspects a JPEG stream's first `SOF` marker to extract `[H, V]` luma subsampling factors.
    #[must_use]
    pub fn inspect_sof_subsampling(data: &[u8]) -> Option<[u8; 2]> {
        Self::inspect_sof_header(data).map(|(_, _, hv)| hv)
    }

    fn inspect_sof_header(data: &[u8]) -> Option<(u8, usize, [u8; 2])> {
        let mut i = 0usize;
        while i + 1 < data.len() {
            if data[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < data.len() && data[i] == 0xFF {
                i += 1;
            }
            if i >= data.len() {
                break;
            }
            let marker = data[i];
            i += 1;
            match marker {
                0x00 | 0x01 | 0xD0..=0xD8 => {}
                0xD9 | 0xDA => break,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                    if i + 8 > data.len() {
                        return None;
                    }
                    let seg_len = usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
                    let nf = usize::from(data[i + 7]);
                    if nf == 0 || seg_len < 8 + 3 * nf || i + seg_len > data.len() {
                        return None;
                    }
                    let mut max_h = 0u8;
                    let mut max_v = 0u8;
                    for c in 0..nf {
                        let hv = data[i + 8 + c * 3 + 1];
                        max_h = max_h.max(hv >> 4);
                        max_v = max_v.max(hv & 0x0F);
                    }
                    return (max_h > 0 && max_v > 0).then_some((marker, nf, [max_h, max_v]));
                }
                _ => {
                    if i + 2 > data.len() {
                        return None;
                    }
                    let seg_len = usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
                    if seg_len < 2 || i + seg_len > data.len() {
                        return None;
                    }
                    i += seg_len;
                }
            }
        }
        None
    }

    /// Converts `[H, V]` subsampling factors (`1 | 2 | 4`) to `jpeg_rs::Subsampling`.
    pub fn subsampling_from_hv(h: u8, v: u8) -> Result<Subsampling> {
        match (h, v) {
            (1, 1) => Ok(Subsampling::S444),
            (2, 1) => Ok(Subsampling::S422),
            (2, 2) => Ok(Subsampling::S420),
            (4, 1) => Ok(Subsampling::S411),
            (1, 2) => Ok(Subsampling::S440),
            (4, 2 | 4) | (2, 4) => Ok(Subsampling::Custom([(h, v), (1, 1), (1, 1), (1, 1)])),
            _ => Err(TiffError::InvalidTag(530)),
        }
    }

    const fn subsampling_hv(ss: Subsampling) -> [u8; 2] {
        match ss {
            Subsampling::S444 => [1, 1],
            Subsampling::S422 => [2, 1],
            Subsampling::S420 => [2, 2],
            Subsampling::S440 => [1, 2],
            Subsampling::S411 => [4, 1],
            Subsampling::Custom(f) => [f[0].0, f[0].1],
        }
    }

    fn current_subsampling(&self) -> [u8; 2] {
        let obs = self.observed_subsampling.load(Ordering::Relaxed);
        if obs != 0 {
            return [((obs >> 16) & 0xFF) as u8, (obs & 0xFF) as u8];
        }
        self.explicit_subsampling.unwrap_or([2, 2])
    }

    fn resolve_color_space(
        &self,
        params: &CodecParams,
    ) -> Result<(ColorSpace, Subsampling, usize)> {
        if !matches!(params.sample_format, SampleFormat::Uint) {
            return Err(TiffError::CodecError(format!(
                "JPEG requires unsigned integer samples (got {:?})",
                params.sample_format
            )));
        }
        if params.planar_config == PlanarConfig::Separate {
            return Ok((ColorSpace::Grayscale, Subsampling::S444, 1));
        }
        match (params.photometric, params.samples_per_pixel) {
            (Photometric::MinIsBlack | Photometric::MinIsWhite, 1) => {
                Ok((ColorSpace::Grayscale, Subsampling::S444, 1))
            }
            (Photometric::Rgb, 3) => Ok((ColorSpace::Rgb, Subsampling::S444, 3)),
            (Photometric::Separated, 4) => Ok((ColorSpace::Cmyk, Subsampling::S444, 4)),
            (Photometric::YCbCr, 3) => {
                let [h, v] = self.current_subsampling();
                let ss = Self::subsampling_from_hv(h, v)?;
                Ok((ColorSpace::YCbCr, ss, 3))
            }
            (Photometric::Rgb, 4) => Ok((ColorSpace::Unknown(4), Subsampling::S444, 4)),
            (p, s) => Err(TiffError::CodecError(format!(
                "unsupported JPEG photometric/spp combination: {p:?}, spp={s}"
            ))),
        }
    }

    fn encoding_mode(&self, precision: u8) -> Result<EncodingMode> {
        if self.jpeg_proc == JPEGPROC_LOSSLESS || (precision != 8 && precision != 12) {
            if !(2..=16).contains(&precision) {
                return Err(TiffError::CodecError(format!(
                    "JPEG lossless precision {precision} outside 2..=16"
                )));
            }
            return Ok(EncodingMode::Lossless {
                predictor: 1,
                point_transform: 0,
            });
        }
        if precision == 12 {
            Ok(EncodingMode::ExtendedSequential)
        } else {
            Ok(EncodingMode::Baseline)
        }
    }

    fn build_encode_config(&self, params: &CodecParams, w: u32, h: u32) -> Result<EncodeConfig> {
        let precision =
            u8::try_from(params.bits_per_sample).map_err(|_| TiffError::InvalidTag(258))?;
        let (cs, ss, _) = self.resolve_color_space(params)?;
        let mode = self.encoding_mode(precision)?;
        let quality = u8::try_from(self.quality.clamp(1, 100)).unwrap_or(75);
        let mut cfg = EncodeConfig::new(w, h, cs);
        cfg.precision = precision;
        cfg.subsampling = ss;
        cfg.mode = mode;
        cfg.quality = quality;
        cfg.optimize_huffman = matches!(mode, EncodingMode::Lossless { .. });
        cfg.write_jfif = false;
        cfg.write_adobe_app14 = matches!(cs, ColorSpace::Rgb | ColorSpace::Cmyk);
        Ok(cfg)
    }

    fn build_encode_config_cached(
        &mut self,
        params: &CodecParams,
        w: u32,
        h: u32,
        ss: Subsampling,
    ) -> Result<EncodeConfig> {
        if let Some((bps, spp, photo, planar, ref tpl)) = self.cached_encode_cfg
            && matches!(params.sample_format, SampleFormat::Uint)
            && bps == params.bits_per_sample
            && spp == params.samples_per_pixel
            && photo == params.photometric
            && planar == params.planar_config
        {
            let mut cfg = tpl.clone();
            cfg.width = w;
            cfg.height = h;
            cfg.subsampling = ss;
            return Ok(cfg);
        }
        let mut cfg = self.build_encode_config(params, w, h)?;
        cfg.subsampling = ss;
        self.cached_encode_cfg = Some((
            params.bits_per_sample,
            params.samples_per_pixel,
            params.photometric,
            params.planar_config,
            cfg.clone(),
        ));
        Ok(cfg)
    }

    fn strip_emit_mode(&self) -> TablesMode {
        match &self.parsed_tables {
            None => TablesMode::BOTH,
            Some(t) => TablesMode {
                quant: !t.quant.iter().any(Option::is_some),
                huff: !t.dc_huff.iter().any(Option::is_some),
            },
        }
    }

    pub(crate) fn ycbcr_rgb_row_bytes_for_width(
        color_mode: i32,
        layout: &StrileLayout,
        width: u32,
    ) -> Option<Result<u64>> {
        if color_mode == JPEGCOLORMODE_RGB
            && layout.photometric == Photometric::YCbCr
            && layout.planar_config == PlanarConfig::Contig
        {
            let total_bits = u64::from(width)
                * u64::from(layout.samples_per_pixel)
                * u64::from(layout.bits_per_sample);
            return Some(Ok(total_bits.div_ceil(8)));
        }
        None
    }

    pub(crate) fn ycbcr_rgb_row_bytes(
        color_mode: i32,
        layout: &StrileLayout,
    ) -> Option<Result<u64>> {
        let width = if layout.is_tiled {
            layout.tile_width
        } else {
            layout.image_width
        };
        Self::ycbcr_rgb_row_bytes_for_width(color_mode, layout, width)
    }

    fn parse_subsampling_bytes(bytes: &[u8]) -> Result<[u8; 2]> {
        if bytes.len() < 2 {
            return Err(TiffError::InvalidParameter(String::from(
                "TIFFTAG_YCBCRSUBSAMPLING expects [H, V] bytes",
            )));
        }
        let (h, v) = if bytes.len() >= 4 {
            (bytes[0], bytes[2])
        } else {
            (bytes[0], bytes[1])
        };
        let _ = Self::subsampling_from_hv(h, v)?;
        Ok([h, v])
    }

    fn apply_subsampling(&mut self, h: u8, v: u8) {
        self.explicit_subsampling = Some([h, v]);
        self.observed_subsampling
            .store((u32::from(h) << 16) | u32::from(v), Ordering::Relaxed);
        self.cached_encode_cfg = None;
    }

    fn set_jpegtables_bytes(
        &mut self,
        bytes: &[u8],
        store_raw_copy: bool,
        tracker: Option<&Arc<AllocTracker>>,
    ) -> Result<bool> {
        if bytes.is_empty() {
            self.jpeg_tables = None;
            self.parsed_tables = None;
            self.jpeg_tables_res.release();
        } else {
            let mut parse_ws = tracker
                .filter(|t| t.is_capped())
                .map(|t| OwnedAllocReservation::zero(Arc::clone(t)));
            if let Some(ref mut ws) = parse_ws {
                ws.resize(512)?;
            }
            if store_raw_copy && let Some(t) = tracker.filter(|t| t.is_capped()) {
                let bytes_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
                self.jpeg_tables_res.reserve_bytes(t, bytes_u64)?;
            } else {
                self.jpeg_tables = None;
                self.jpeg_tables_res.release();
            }
            let parsed = match lift_codec(parse_tables_stream(bytes), "TIFFTAG_JPEGTABLES parse") {
                Ok(p) => p,
                Err(err) => {
                    self.jpeg_tables = None;
                    self.jpeg_tables_res.release();
                    return Err(err);
                }
            };
            if store_raw_copy {
                self.jpeg_tables = None;
                let mut buf = Vec::new();
                if let Err(err) =
                    super::try_reserve_codec(&mut buf, bytes.len(), true, "TIFFTAG_JPEGTABLES copy")
                {
                    self.jpeg_tables_res.release();
                    return Err(err);
                }
                buf.extend_from_slice(bytes);
                self.jpeg_tables = Some(buf);
            }
            self.parsed_tables = Some(parsed);
        }
        self.encode_ws.reset_tables();
        self.encode_ws_tables_res.release();
        self.encode_ws_tables_peak = 0;
        self.decode_ws.reset_tables();
        Ok(true)
    }

    pub(crate) fn parse_subsampling_opt(
        value: &CodecOptionValue,
        default_v: u8,
    ) -> Result<[u8; 2]> {
        if let CodecOptionValue::Bytes(bytes) = value {
            return Self::parse_subsampling_bytes(bytes);
        }
        let raw = req_u32(value, "TIFFTAG_YCBCRSUBSAMPLING")?;
        let (h, v) = if raw > 4 {
            (
                u8::try_from((raw >> 16) & 0xFF).unwrap_or(2),
                u8::try_from(raw & 0xFF).unwrap_or(2),
            )
        } else {
            (u8::try_from(raw).unwrap_or(2), default_v)
        };
        let _ = Self::subsampling_from_hv(h, v)?;
        Ok([h, v])
    }

    fn bind_tracker_and_charge_tables(&mut self, tracker: &Arc<AllocTracker>) -> Result<()> {
        if tracker.is_capped() {
            if let Some(ref raw) = self.jpeg_tables {
                let bytes_u64 = u64::try_from(raw.capacity().max(raw.len())).unwrap_or(u64::MAX);
                self.jpeg_tables_res.reserve_bytes(tracker, bytes_u64)?;
            }
        } else {
            self.jpeg_tables_res.release();
        }
        self.last_tracker = Some(Arc::clone(tracker));
        Ok(())
    }

    fn ensure_encode_tables(&mut self, params: &CodecParams) -> Result<()> {
        if self.parsed_tables.is_some() {
            return Ok(());
        }
        let is_lossless = self.jpeg_proc == JPEGPROC_LOSSLESS
            || (params.bits_per_sample != 8 && params.bits_per_sample != 12);
        let tag_mode = TablesMode {
            quant: !is_lossless && (self.tables_mode & JPEGTABLESMODE_QUANT) != 0,
            huff: (self.tables_mode & JPEGTABLESMODE_HUFF) != 0,
        };
        if !tag_mode.quant && !tag_mode.huff {
            return Ok(());
        }
        let (w, h) = strile_geometry(params)?;
        let cfg = self.build_encode_config(params, w, h)?;
        let tracker = params.resolved_tracker()?;
        let est_tables = u64::from(tag_mode.quant) * 140 + u64::from(tag_mode.huff) * 450;
        Self::check_tracker_delta(&tracker, &[est_tables], est_tables)?;
        let bytes = lift_codec(encode_tables_only(&cfg, tag_mode), "jpeg-rs tables")?;
        let parsed = lift_codec(parse_tables_stream(&bytes), "jpeg-rs parse tables")?;
        let table_bytes = u64::try_from(bytes.capacity().max(bytes.len())).unwrap_or(u64::MAX);
        self.jpeg_tables_res.reserve_bytes(&tracker, table_bytes)?;
        self.jpeg_tables = Some(bytes);
        self.parsed_tables = Some(parsed);
        self.pending_jpegtables_sync = true;
        Ok(())
    }

    pub(crate) fn map_jpeg_err(
        err: JpegError,
        context: &str,
        tracker: &AllocTracker,
        requested_hint: u64,
    ) -> TiffError {
        match err {
            JpegError::LimitExceeded(msg)
                if tracker.is_capped()
                    && (msg.contains("memory") || msg.contains("allocation failed")) =>
            {
                let limit = tracker.remaining_cumulated().unwrap_or(0);
                TiffError::AllocationLimitExceeded {
                    requested: requested_hint.max(limit.saturating_add(1)),
                    limit,
                }
            }
            other => super::map_codec_err(context, other),
        }
    }

    pub(crate) fn lift_jpeg_codec<T>(
        res: core::result::Result<T, JpegError>,
        context: &str,
        tracker: &AllocTracker,
        requested_hint: u64,
    ) -> Result<T> {
        match res {
            Ok(v) => Ok(v),
            Err(err) => Err(Self::map_jpeg_err(err, context, tracker, requested_hint)),
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_options_for_input(
        params: &CodecParams,
        max_width: u32,
        max_height: u32,
        input_len: usize,
        output_len: usize,
    ) -> DecodeOptions {
        Self::decode_options_for_input_with_tracker(
            params,
            max_width,
            max_height,
            input_len,
            output_len,
            params.alloc_tracker.as_deref(),
            0,
        )
    }

    pub(crate) fn decode_options_for_input_with_tracker(
        params: &CodecParams,
        max_width: u32,
        max_height: u32,
        input_len: usize,
        output_len: usize,
        tracker: Option<&AllocTracker>,
        already_reserved_for_decode: u64,
    ) -> DecodeOptions {
        let mut opts = DecodeOptions::default();
        opts.max_width = opts.max_width.min(max_width);
        opts.max_height = opts.max_height.min(max_height);
        opts.max_pixels = opts
            .max_pixels
            .min((max_width as usize).saturating_mul(max_height as usize));
        let mut mem_cap = match (
            params.open_options.max_single_mem_alloc,
            params.open_options.max_cumulated_mem_alloc,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(remaining) = tracker.and_then(AllocTracker::remaining_cumulated) {
            let effective_rem = remaining.saturating_add(already_reserved_for_decode);
            mem_cap = Some(match mem_cap {
                Some(c) => c.min(effective_rem),
                None => effective_rem,
            });
        }
        if let Some(cap) = mem_cap {
            opts.max_memory_bytes = opts
                .max_memory_bytes
                .min(usize::try_from(cap).unwrap_or(usize::MAX));
        }
        if input_len != usize::MAX
            && let Some(ratio) = params.open_options.max_compression_ratio
            && ratio.is_finite()
            && ratio > 0.0
        {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let ratio_cap = {
                let limit_f = (input_len.max(1) as f64) * ratio;
                if limit_f.is_finite() && limit_f >= 0.0 && limit_f < (usize::MAX as f64) {
                    (limit_f.ceil() as usize)
                        .saturating_mul(4)
                        .max(output_len.saturating_mul(4))
                } else {
                    usize::MAX
                }
            };
            opts.max_memory_bytes = opts.max_memory_bytes.min(ratio_cap);
        }
        opts
    }

    pub(crate) fn infer_decode_rows(
        params: &CodecParams,
        width: u32,
        max_rows: u32,
        expected_spp: usize,
        is_raw_ycbcr: bool,
        subsampling: [u8; 2],
        output_len: usize,
    ) -> Result<u32> {
        if params.is_tiled {
            return Ok(max_rows);
        }
        if is_raw_ycbcr {
            let h = u64::from(subsampling[0].max(1));
            let v = u64::from(subsampling[1].max(1));
            let bps = u64::from(params.bits_per_sample.max(1));
            let blocks_x = u64::from(width).div_ceil(h);
            let row_samples = blocks_x * (h * v + 2);
            #[cfg(target_pointer_width = "64")]
            #[allow(clippy::cast_possible_truncation)]
            let block_row_bytes = (row_samples * bps).div_ceil(8) as usize;
            #[cfg(not(target_pointer_width = "64"))]
            let block_row_bytes = usize::try_from((row_samples * bps).div_ceil(8))
                .map_err(|_| TiffError::Overflow("JPEG raw row bytes"))?;
            if block_row_bytes > 0 && output_len.is_multiple_of(block_row_bytes) {
                let blocks_y = output_len / block_row_bytes;
                return Ok(u32::try_from(
                    blocks_y.saturating_mul(usize::from(subsampling[1].max(1))),
                )
                .unwrap_or(max_rows)
                .clamp(1, max_rows));
            }
            return Ok(max_rows);
        }
        let bps = usize::from(params.bits_per_sample.max(1));
        #[cfg(target_pointer_width = "64")]
        let row_samples = (width as usize) * expected_spp;
        #[cfg(not(target_pointer_width = "64"))]
        let row_samples =
            super::checked_product3(width as usize, expected_spp, 1, "JPEG row samples")?;
        let row_bytes = if bps == 12 {
            (row_samples * 12).div_ceil(8)
        } else {
            row_samples * if bps <= 8 { 1 } else { 2 }
        };
        if row_bytes > 0 && output_len.is_multiple_of(row_bytes) {
            super::strip_actual_rows(false, max_rows, output_len, row_bytes)
        } else {
            Ok(max_rows)
        }
    }

    fn unpack_12bit_be_into(src: &[u8], sample_count: usize, out: &mut Vec<u16>) {
        let mut i = 0usize;
        let mut produced = 0usize;
        while produced + 1 < sample_count {
            let b0 = u16::from(src[i]);
            let b1 = u16::from(src[i + 1]);
            let b2 = u16::from(src[i + 2]);
            out.push((b0 << 4) | (b1 >> 4));
            out.push(((b1 & 0x0F) << 8) | b2);
            i += 3;
            produced += 2;
        }
        if produced < sample_count {
            let b0 = u16::from(src[i]);
            let b1 = u16::from(src[i + 1]);
            out.push((b0 << 4) | (b1 >> 4));
        }
    }

    fn pack_12bit_be(samples: &[u16], dst: &mut [u8]) -> usize {
        let mut di = 0usize;
        let mut si = 0usize;
        while si + 1 < samples.len() {
            let s0 = samples[si] & 0x0FFF;
            let s1 = samples[si + 1] & 0x0FFF;
            dst[di] = (s0 >> 4).to_le_bytes()[0];
            dst[di + 1] = (((s0 & 0x0F) << 4) | (s1 >> 8)).to_le_bytes()[0];
            dst[di + 2] = s1.to_le_bytes()[0];
            di += 3;
            si += 2;
        }
        if si < samples.len() {
            let s0 = samples[si] & 0x0FFF;
            dst[di] = (s0 >> 4).to_le_bytes()[0];
            dst[di + 1] = ((s0 & 0x0F) << 4).to_le_bytes()[0];
            di += 2;
        }
        di
    }

    pub(crate) fn copy_u16_samples_out(
        samples: &[u16],
        bps: u16,
        row_samples: usize,
        row_count: usize,
        byte_order: ByteOrder,
        dst: &mut [u8],
    ) -> Result<usize> {
        if bps == 12 {
            let row_packed_bytes = (row_samples * 12).div_ceil(8);
            let total_packed = super::checked_product3(
                row_count,
                row_packed_bytes,
                1,
                "JPEG 12-bit packed output size",
            )?;
            if total_packed > dst.len() {
                return Err(TiffError::OutOfBounds(format!(
                    "JPEG 12-bit packed output {total_packed} exceeds buffer {}",
                    dst.len()
                )));
            }
            if row_samples == 0 || row_count == 0 || samples.len() != row_samples * row_count {
                return Err(TiffError::CodecError(format!(
                    "JPEG 12-bit sample count {} != {}x{}",
                    samples.len(),
                    row_samples,
                    row_count
                )));
            }
            for r in 0..row_count {
                let s_start = r * row_samples;
                let d_start = r * row_packed_bytes;
                Self::pack_12bit_be(
                    &samples[s_start..s_start + row_samples],
                    &mut dst[d_start..d_start + row_packed_bytes],
                );
            }
            return Ok(total_packed);
        }
        #[cfg(target_pointer_width = "64")]
        let need = samples.len() * 2;
        #[cfg(not(target_pointer_width = "64"))]
        let need = super::checked_product3(samples.len(), 2, 1, "JPEG 16-bit output size")?;
        if need > dst.len() {
            return Err(TiffError::OutOfBounds(format!(
                "JPEG 16-bit output {need} exceeds buffer {}",
                dst.len()
            )));
        }
        for (i, &val) in samples.iter().enumerate() {
            let bytes = match byte_order {
                ByteOrder::Little => val.to_le_bytes(),
                ByteOrder::Big => val.to_be_bytes(),
            };
            dst[i * 2..i * 2 + 2].copy_from_slice(&bytes);
        }
        Ok(need)
    }

    fn read_u16_samples_into(
        src: &[u8],
        row_samples: usize,
        row_count: usize,
        bps: u16,
        byte_order: ByteOrder,
        out: &mut Vec<u16>,
    ) -> Result<()> {
        let sample_count =
            super::checked_product3(row_samples, row_count, 1, "JPEG 16-bit sample count")?;
        if bps == 12 {
            let row_packed_bytes = (row_samples * 12).div_ceil(8);
            let total_packed = super::checked_product3(
                row_count,
                row_packed_bytes,
                1,
                "JPEG 12-bit packed input size",
            )?;
            if src.len() == total_packed {
                out.clear();
                super::try_reserve_codec(out, sample_count, true, "JPEG 12-bit scratch alloc")?;
                for r in 0..row_count {
                    let s_start = r * row_packed_bytes;
                    Self::unpack_12bit_be_into(
                        &src[s_start..s_start + row_packed_bytes],
                        row_samples,
                        out,
                    );
                }
                return Ok(());
            }
        }
        let need = super::checked_product3(sample_count, 2, 1, "JPEG 16-bit input size")?;
        if src.len() != need {
            return Err(TiffError::InvalidDimensions(format!(
                "JPEG 16-bit input length {} != expected {need}",
                src.len()
            )));
        }
        out.clear();
        super::try_reserve_codec(out, sample_count, true, "JPEG 16-bit scratch alloc")?;
        for chunk in src.chunks_exact(2) {
            let arr = [chunk[0], chunk[1]];
            out.push(match byte_order {
                ByteOrder::Little => u16::from_le_bytes(arr),
                ByteOrder::Big => u16::from_be_bytes(arr),
            });
        }
        Ok(())
    }

    fn infer_raw_ycbcr_encode_rows(
        &self,
        params: &CodecParams,
        w: u32,
        max_rows: u32,
        input_len: usize,
        h: u8,
        v: u8,
    ) -> Result<u32> {
        if params.is_tiled {
            return Ok(max_rows);
        }
        let blocks_x = (w as usize).div_ceil(usize::from(h));
        let unit_samples = usize::from(h) * usize::from(v) + 2;
        let bps = usize::from(params.bits_per_sample);
        let block_row_bytes = (blocks_x * unit_samples * bps).div_ceil(8);
        if block_row_bytes == 0 || !input_len.is_multiple_of(block_row_bytes) {
            return Err(TiffError::InvalidDimensions(format!(
                "raw YCbCr input length {input_len} not multiple of block row size {block_row_bytes}"
            )));
        }
        let blocks_y = input_len / block_row_bytes;
        let full_blocks_y = (max_rows as usize).div_ceil(usize::from(v));

        let img_len = self.observed_strip_shape.load(Ordering::Relaxed);
        let rps = self.observed_rps.load(Ordering::Relaxed);
        let total_rows = if img_len > 0 {
            img_len
        } else {
            params.image_length
        };
        let eff_rps = if rps > 0 { rps } else { params.rows_per_strip };
        let rem = total_rows % eff_rps.max(1);
        let last_rows = if rem == 0 { max_rows } else { rem };

        if total_rows <= eff_rps.max(1) {
            return Ok(total_rows);
        }
        if blocks_y < full_blocks_y {
            return Ok(last_rows);
        }
        let strips_per_plane = total_rows.div_ceil(eff_rps.max(1));
        let idx_in_plane = self.strip_counter.saturating_sub(1) % strips_per_plane.max(1);
        if idx_in_plane == strips_per_plane.saturating_sub(1) && rem != 0 {
            return Ok(last_rows);
        }
        Ok(max_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_decoded_slices_to_output(
        u8_samples: Option<&[u8]>,
        u16_samples: Option<&[u16]>,
        precision: u8,
        bps: u16,
        row_samples: usize,
        row_count: usize,
        byte_order: ByteOrder,
        output: &mut [u8],
    ) -> Result<usize> {
        match (u8_samples, u16_samples, bps <= 8) {
            (Some(bytes), None, true) if u16::from(precision) == bps => {
                if bytes.len() > output.len() {
                    return Err(TiffError::OutOfBounds(format!(
                        "JPEG output {} exceeds buffer {}",
                        bytes.len(),
                        output.len()
                    )));
                }
                output[..bytes.len()].copy_from_slice(bytes);
                Ok(bytes.len())
            }
            (None, Some(words), false) if u16::from(precision) == bps => {
                Self::copy_u16_samples_out(words, bps, row_samples, row_count, byte_order, output)
            }
            _ => Err(TiffError::CodecError(format!(
                "JPEG sample precision {precision} mismatches TIFF BitsPerSample={bps}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_decoded_image_to_output(
        decoded_samples: &SampleBuffer,
        precision: u8,
        bps: u16,
        row_samples: usize,
        row_count: usize,
        byte_order: ByteOrder,
        output: &mut [u8],
    ) -> Result<usize> {
        match decoded_samples {
            SampleBuffer::U8(bytes) => Self::copy_decoded_slices_to_output(
                Some(bytes),
                None,
                precision,
                bps,
                row_samples,
                row_count,
                byte_order,
                output,
            ),
            SampleBuffer::U16(words) => Self::copy_decoded_slices_to_output(
                None,
                Some(words),
                precision,
                bps,
                row_samples,
                row_count,
                byte_order,
                output,
            ),
        }
    }

    fn check_tracker_delta(
        tracker: &Arc<AllocTracker>,
        single_reqs: &[u64],
        delta: u64,
    ) -> Result<()> {
        for &bytes in single_reqs {
            if bytes > 0 {
                tracker.check_single(bytes)?;
            }
        }
        if delta > 0
            && let Some(rem) = tracker.remaining_cumulated()
            && delta > rem
        {
            let used = tracker.used_bytes();
            return Err(TiffError::AllocationLimitExceeded {
                requested: used.saturating_add(delta),
                limit: used.saturating_add(rem),
            });
        }
        Ok(())
    }

    fn reserve_decode_ws(
        &mut self,
        tracker: &Arc<AllocTracker>,
        out_bytes: usize,
        strip_bytes: usize,
        huff_bytes: usize,
    ) -> Result<u64> {
        let new_out = self
            .decode_ws_out_peak
            .max(u64::try_from(out_bytes).unwrap_or(u64::MAX));
        let new_strip = self
            .decode_ws_strip_peak
            .max(u64::try_from(strip_bytes).unwrap_or(u64::MAX));
        let new_huff = self
            .decode_ws_huff_peak
            .max(u64::try_from(huff_bytes).unwrap_or(u64::MAX));
        let delta = (new_out - self.decode_ws_out_peak)
            .saturating_add(new_strip - self.decode_ws_strip_peak)
            .saturating_add(new_huff - self.decode_ws_huff_peak);
        Self::check_tracker_delta(tracker, &[new_out, new_strip, new_huff], delta)?;
        self.decode_ws_out_res.reserve_bytes(tracker, new_out)?;
        self.decode_ws_strip_res.reserve_bytes(tracker, new_strip)?;
        self.decode_ws_huff_res.reserve_bytes(tracker, new_huff)?;
        self.decode_ws_out_peak = new_out;
        self.decode_ws_strip_peak = new_strip;
        self.decode_ws_huff_peak = new_huff;
        Ok(new_out.saturating_add(new_strip).saturating_add(new_huff))
    }

    fn release_decode_ws(&mut self) {
        self.decode_ws.clear();
        self.decode_ws_out_res.release();
        self.decode_ws_out_peak = 0;
        self.decode_ws_strip_res.release();
        self.decode_ws_strip_peak = 0;
        self.decode_ws_huff_res.release();
        self.decode_ws_huff_peak = 0;
    }

    fn reserve_encode_ws(
        &mut self,
        tracker: &Arc<AllocTracker>,
        tables_bytes: u64,
        scratch_bytes: u64,
        extra_output_delta: u64,
    ) -> Result<()> {
        let new_tables = self.encode_ws_tables_peak.max(tables_bytes);
        let new_scratch = self.encode_ws_scratch_peak.max(scratch_bytes);
        let delta_tables = new_tables - self.encode_ws_tables_peak;
        let delta_scratch = new_scratch - self.encode_ws_scratch_peak;
        let total_delta = delta_tables
            .saturating_add(delta_scratch)
            .saturating_add(extra_output_delta);
        Self::check_tracker_delta(tracker, &[new_tables, new_scratch], total_delta)?;
        if new_tables > self.encode_ws_tables_peak {
            self.encode_ws_tables_res
                .reserve_bytes(tracker, new_tables)?;
            self.encode_ws_tables_peak = new_tables;
        }
        if new_scratch > self.encode_ws_scratch_peak {
            self.encode_ws_scratch_res
                .reserve_bytes(tracker, new_scratch)?;
            self.encode_ws_scratch_peak = new_scratch;
        }
        Ok(())
    }

    fn finish_guarded_output(
        tracker: &Arc<AllocTracker>,
        out_guard: &mut OutputBudgetGuard,
        output: &mut Vec<u8>,
        encoded: Vec<u8>,
    ) -> Result<()> {
        let mut encoded_guard = if tracker.is_capped() {
            let mut g = OwnedAllocReservation::zero(Arc::clone(tracker));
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

    fn expected_u16_input_len(
        src_len: usize,
        sample_count: usize,
        row_samples: usize,
        row_count: usize,
        bps: u16,
    ) -> Result<()> {
        if bps == 12 {
            let row_packed_bytes = (row_samples * 12).div_ceil(8);
            let total_packed = super::checked_product3(
                row_count,
                row_packed_bytes,
                1,
                "JPEG 12-bit packed input size",
            )?;
            if src_len == total_packed {
                return Ok(());
            }
        }
        let need = super::checked_product3(sample_count, 2, 1, "JPEG 16-bit input size")?;
        if src_len != need {
            return Err(TiffError::InvalidDimensions(format!(
                "JPEG 16-bit input length {src_len} != expected {need}"
            )));
        }
        Ok(())
    }
}

impl Codec for JpegCodec {
    fn name(&self) -> &'static str {
        "JPEG"
    }

    fn scheme(&self) -> u16 {
        compression::JPEG
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = self.resolve_color_space(params)?;
        let _ = strile_geometry(params)?;
        let tracker = params.resolved_tracker()?;
        self.bind_tracker_and_charge_tables(&tracker)?;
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
        let (tracker, _frame_guard) =
            check_decompression_budget_resolved(params, input.len(), output.len(), output.len())?;
        self.bind_tracker_and_charge_tables(&tracker)?;
        let (_, _, expected_spp) = self.resolve_color_space(params)?;
        let (width, max_rows) = strile_geometry(params)?;

        let is_raw_ycbcr = params.photometric == Photometric::YCbCr
            && params.planar_config == PlanarConfig::Contig
            && self.color_mode == JPEGCOLORMODE_RAW;
        let strip_rows = Self::infer_decode_rows(
            params,
            width,
            max_rows,
            expected_spp,
            is_raw_ycbcr,
            self.current_subsampling(),
            output.len(),
        )?;

        if is_raw_ycbcr {
            let dec_opts = Self::decode_options_for_input_with_tracker(
                params,
                width,
                strip_rows,
                input.len(),
                output.len(),
                Some(&tracker),
                0,
            );
            let decoded = match decode_raw_mcu(input, self.parsed_tables.as_ref(), &dec_opts) {
                Ok(v) => v,
                Err(err) => {
                    return Err(Self::map_jpeg_err(
                        err,
                        "jpeg-rs raw mcu decode",
                        &tracker,
                        u64::try_from(output.len()).unwrap_or(u64::MAX),
                    ));
                }
            };
            if decoded.width != width || decoded.height == 0 || decoded.height > max_rows {
                return Err(TiffError::CodecError(format!(
                    "JPEG MCU frame {}x{} incompatible with TIFF strile {width}x<= {max_rows}",
                    decoded.width, decoded.height
                )));
            }
            self.observed_subsampling.store(
                (u32::from(decoded.h_samp) << 16) | u32::from(decoded.v_samp),
                Ordering::Relaxed,
            );
            let h = usize::from(decoded.h_samp.max(1));
            let v = usize::from(decoded.v_samp.max(1));
            let block_row_samples = (width as usize).div_ceil(h) * (h * v + 2);
            let blocks_y = (decoded.height as usize).div_ceil(v);
            return Self::copy_decoded_image_to_output(
                &decoded.samples,
                decoded.precision,
                params.bits_per_sample,
                block_row_samples,
                blocks_y,
                params.byte_order,
                output,
            );
        }

        let sof_meta = Self::inspect_sof_header(input);
        let sof_comps = sof_meta.map_or(expected_spp, |(_, nf, _)| nf.max(expected_spp));
        let sample_bytes = if params.bits_per_sample <= 8 {
            1usize
        } else {
            2usize
        };
        let out_bytes = (width as usize)
            .saturating_mul(strip_rows as usize)
            .saturating_mul(sof_comps)
            .saturating_mul(sample_bytes);
        let strip_bytes = if sof_comps == 1 && params.bits_per_sample <= 8 {
            0usize
        } else {
            (width as usize)
                .next_multiple_of(16)
                .saturating_mul(if sof_comps >= 4 { 40 } else { 32 })
                .saturating_mul(sample_bytes)
        };
        let huff_bytes = if sof_comps <= 1 { 20 * 1024 } else { 40 * 1024 };
        let had_ws_out = self.decode_ws_out_peak > 0;
        let ws_reserved = self.reserve_decode_ws(&tracker, out_bytes, strip_bytes, huff_bytes)?;
        let is_sequential = sof_meta.is_some_and(|(m, _, _)| m == 0xC0 || m == 0xC1);
        let already_reserved = if is_sequential { ws_reserved } else { 0 };
        let dec_opts = Self::decode_options_for_input_with_tracker(
            params,
            width,
            strip_rows,
            input.len(),
            output.len(),
            Some(&tracker),
            already_reserved,
        );

        let view = match decode_with_workspace_view(
            input,
            self.parsed_tables.as_ref(),
            &dec_opts,
            &mut self.decode_ws,
        ) {
            Ok(view) => view,
            Err(err) => {
                if !had_ws_out {
                    self.release_decode_ws();
                }
                return Err(Self::map_jpeg_err(
                    err,
                    "jpeg-rs decode",
                    &tracker,
                    u64::try_from(out_bytes).unwrap_or(u64::MAX),
                ));
            }
        };

        if view.width != width || view.height == 0 || view.height > max_rows {
            return Err(TiffError::CodecError(format!(
                "JPEG frame {}x{} incompatible with TIFF strile {width}x<= {max_rows}",
                view.width, view.height
            )));
        }
        if view.component_count != expected_spp {
            return Err(TiffError::CodecError(format!(
                "JPEG component count {} != expected {expected_spp}",
                view.component_count
            )));
        }
        if view.jpeg_color_space == ColorSpace::YCbCr && view.component_count > 0 {
            self.observed_subsampling.store(
                (u32::from(view.max_sampling[0]) << 16) | u32::from(view.max_sampling[1]),
                Ordering::Relaxed,
            );
        }

        #[cfg(target_pointer_width = "64")]
        let row_samples = (view.width as usize) * expected_spp;
        #[cfg(not(target_pointer_width = "64"))]
        let row_samples =
            super::checked_product3(view.width as usize, expected_spp, 1, "JPEG row samples")?;
        let u8_s = (view.precision <= 8).then_some(view.samples_u8);
        let u16_s = (view.precision > 8).then_some(view.samples_u16);
        Self::copy_decoded_slices_to_output(
            u8_s,
            u16_s,
            view.precision,
            params.bits_per_sample,
            row_samples,
            view.height as usize,
            params.byte_order,
            output,
        )
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = self.resolve_color_space(params)?;
        let _ = strile_geometry(params)?;
        self.strip_counter = 0;
        let tracker = params.resolved_tracker()?;
        self.bind_tracker_and_charge_tables(&tracker)?;
        self.ensure_encode_tables(params)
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
        self.bind_tracker_and_charge_tables(&tracker)?;
        self.ensure_encode_tables(params)?;
        self.strip_counter = self.strip_counter.saturating_add(1);
        let (width, max_rows) = strile_geometry(params)?;
        let (cs, ss, expected_spp) = self.resolve_color_space(params)?;
        let is_raw_ycbcr = cs == ColorSpace::YCbCr && self.color_mode == JPEGCOLORMODE_RAW;

        let rows = if is_raw_ycbcr {
            let [h, v] = self.current_subsampling();
            self.infer_raw_ycbcr_encode_rows(params, width, max_rows, input.len(), h, v)?
        } else if params.is_tiled {
            max_rows
        } else {
            #[cfg(target_pointer_width = "64")]
            let pixel_row_samples = (width as usize) * expected_spp;
            #[cfg(not(target_pointer_width = "64"))]
            let pixel_row_samples =
                super::checked_product3(width as usize, expected_spp, 1, "JPEG row samples")?;
            let bps = usize::from(params.bits_per_sample);
            let row_bytes = if bps == 8 {
                pixel_row_samples
            } else if bps == 12
                && input
                    .len()
                    .is_multiple_of((pixel_row_samples * 12).div_ceil(8))
            {
                (pixel_row_samples * 12).div_ceil(8)
            } else {
                pixel_row_samples * 2
            };
            super::strip_actual_rows(false, max_rows, input.len(), row_bytes)?
        };

        let mut cfg = self.build_encode_config_cached(params, width, rows, ss)?;
        let emit_mode = self.strip_emit_mode();
        if self
            .parsed_tables
            .as_ref()
            .is_some_and(|t| t.dc_huff.iter().any(Option::is_some))
        {
            cfg.optimize_huffman = false;
        }

        self.bind_tracker_and_charge_tables(&tracker)?;
        let mut out_guard =
            OutputBudgetGuard::new(Arc::clone(&tracker), params.alloc_tracker.is_some(), output)?;
        let bytes_order = params.byte_order;
        let bps_val = params.bits_per_sample;
        let [sh, sv] = Self::subsampling_hv(cfg.subsampling);
        if !is_raw_ycbcr && cfg.precision <= 8 {
            #[cfg(target_pointer_width = "64")]
            let row_samples = (width as usize) * expected_spp;
            #[cfg(not(target_pointer_width = "64"))]
            let row_samples =
                super::checked_product3(width as usize, expected_spp, 1, "JPEG row sample count")?;
            let sample_count =
                super::checked_product3(row_samples, rows as usize, 1, "JPEG pixel sample count")?;
            if input.len() != sample_count {
                return Err(TiffError::InvalidDimensions(format!(
                    "JPEG pixel input length {} != expected {sample_count}",
                    input.len()
                )));
            }
            let est_out = if matches!(cfg.mode, EncodingMode::Lossless { .. }) {
                sample_count.saturating_add(4096)
            } else {
                let raw_est = if expected_spp >= 3 && sh == 1 && sv == 1 && cfg.quality >= 90 {
                    sample_count.saturating_mul(2)
                } else if expected_spp == 1 && cfg.quality >= 90 {
                    sample_count
                } else {
                    (sample_count / 4).saturating_mul(3)
                };
                raw_est.max(4096)
            };
            let needed_out_delta =
                est_out.saturating_sub(output.capacity().saturating_sub(output.len()));
            let out_extra_u64 = u64::try_from(needed_out_delta).unwrap_or(u64::MAX);
            let mut transient_guards: [Option<OwnedAllocReservation>; 2] = [None, None];
            if matches!(cfg.mode, EncodingMode::Lossless { .. }) {
                let is_fast_lossless_u8 = cfg.precision == 8
                    && sh == 1
                    && sv == 1
                    && (expected_spp == 1 || expected_spp == 3);
                let lossless_ws_bytes = if is_fast_lossless_u8 {
                    24 * 1024
                } else {
                    sample_count.saturating_mul(4).saturating_add(4096)
                };
                let lossless_ws_u64 = u64::try_from(lossless_ws_bytes).unwrap_or(u64::MAX);
                Self::check_tracker_delta(
                    &tracker,
                    &[lossless_ws_u64],
                    out_extra_u64.saturating_add(lossless_ws_u64),
                )?;
                if tracker.is_capped() {
                    let mut g = OwnedAllocReservation::zero(Arc::clone(&tracker));
                    g.resize(lossless_ws_u64)?;
                    transient_guards[0] = Some(g);
                }
            } else {
                let scratch_bytes = if expected_spp > 1 {
                    u64::try_from((width as usize).next_multiple_of(16).saturating_mul(80))
                        .unwrap_or(u64::MAX)
                } else {
                    0
                };
                let non_streaming = matches!(cfg.mode, EncodingMode::Progressive)
                    || (cfg.optimize_huffman && emit_mode.huff);
                let extra_work = if non_streaming && tracker.is_capped() {
                    u64::try_from(sample_count.saturating_mul(3)).unwrap_or(u64::MAX)
                } else {
                    0
                };
                self.reserve_encode_ws(
                    &tracker,
                    ENCODE_WS_TABLES_BYTES,
                    scratch_bytes,
                    out_extra_u64.saturating_add(extra_work),
                )?;
                if non_streaming && tracker.is_capped() {
                    let mut g0 = OwnedAllocReservation::zero(Arc::clone(&tracker));
                    g0.resize(u64::try_from(sample_count).unwrap_or(u64::MAX))?;
                    let mut g1 = OwnedAllocReservation::zero(Arc::clone(&tracker));
                    g1.resize(u64::try_from(sample_count.saturating_mul(2)).unwrap_or(u64::MAX))?;
                    transient_guards[0] = Some(g0);
                    transient_guards[1] = Some(g1);
                }
            }
            out_guard.ensure_capacity(output, est_out)?;
            if tracker.is_capped() {
                let single_cap = params
                    .open_options
                    .max_single_mem_alloc
                    .map_or(usize::MAX, |v| usize::try_from(v).unwrap_or(usize::MAX));
                let cum_cap = tracker.remaining_cumulated().map_or(usize::MAX, |rem| {
                    output
                        .capacity()
                        .saturating_add(usize::try_from(rem).unwrap_or(usize::MAX))
                });
                cfg.max_output_bytes = Some(single_cap.min(cum_cap));
            }
            if let Err(err) = encode_with_tables_workspace_u8_into(
                input,
                &cfg,
                self.parsed_tables.as_ref(),
                emit_mode,
                &mut self.encode_ws,
                output,
            ) {
                return Err(Self::map_jpeg_err(
                    err,
                    "jpeg-rs encode",
                    &tracker,
                    u64::try_from(est_out).unwrap_or(u64::MAX),
                ));
            }
            drop(transient_guards);
            out_guard.reserve_for_cap(output.capacity())?;
            return Ok(());
        }

        let (encoded, est_out, need_tables) = if is_raw_ycbcr {
            let [h, v] = self.current_subsampling();
            let sample_count = raw_mcu_buffer_len(width as usize, rows as usize, h, v)
                .ok_or(TiffError::Overflow("JPEG MCU sample count"))?;
            if cfg.precision <= 8 {
                if input.len() != sample_count {
                    return Err(TiffError::InvalidDimensions(format!(
                        "raw YCbCr input length {} != expected {sample_count}",
                        input.len()
                    )));
                }
                let est = ((sample_count / 4).saturating_mul(3)).max(4096);
                (None, est, true)
            } else {
                let block_row_samples = (width as usize).div_ceil(usize::from(h))
                    * (usize::from(h) * usize::from(v) + 2);
                let blocks_y = (rows as usize).div_ceil(usize::from(v));
                Self::expected_u16_input_len(
                    input.len(),
                    sample_count,
                    block_row_samples,
                    blocks_y,
                    bps_val,
                )?;
                self.scratch_u16_res.reserve_vec_for_len(
                    &tracker,
                    &mut self.scratch_u16,
                    sample_count,
                )?;
                Self::read_u16_samples_into(
                    input,
                    block_row_samples,
                    blocks_y,
                    bps_val,
                    bytes_order,
                    &mut self.scratch_u16,
                )?;
                let est = sample_count.saturating_mul(2).max(4096);
                (Some((sample_count, true)), est, true)
            }
        } else {
            #[cfg(target_pointer_width = "64")]
            let row_samples = (width as usize) * expected_spp;
            #[cfg(not(target_pointer_width = "64"))]
            let row_samples =
                super::checked_product3(width as usize, expected_spp, 1, "JPEG row sample count")?;
            let sample_count =
                super::checked_product3(row_samples, rows as usize, 1, "JPEG pixel sample count")?;
            Self::expected_u16_input_len(
                input.len(),
                sample_count,
                row_samples,
                rows as usize,
                bps_val,
            )?;
            self.scratch_u16_res.reserve_vec_for_len(
                &tracker,
                &mut self.scratch_u16,
                sample_count,
            )?;
            Self::read_u16_samples_into(
                input,
                row_samples,
                rows as usize,
                bps_val,
                bytes_order,
                &mut self.scratch_u16,
            )?;
            let est = sample_count.saturating_mul(2).max(4096);
            (
                Some((sample_count, false)),
                est,
                !matches!(cfg.mode, EncodingMode::Lossless { .. }),
            )
        };

        let mut work_guards: [Option<OwnedAllocReservation>; 4] = [None, None, None, None];
        if tracker.is_capped() {
            let work_sizes: [u64; 4] = match encoded {
                None => {
                    let sc = u64::try_from(input.len()).unwrap_or(u64::MAX);
                    [
                        sc,
                        sc.saturating_mul(2),
                        ENCODE_WS_TABLES_BYTES,
                        u64::try_from(est_out).unwrap_or(u64::MAX),
                    ]
                }
                Some((sc, true)) => {
                    let sc = u64::try_from(sc).unwrap_or(u64::MAX);
                    [
                        sc.saturating_mul(2),
                        sc.saturating_mul(3),
                        sc.saturating_mul(2).saturating_add(ENCODE_WS_TABLES_BYTES),
                        u64::try_from(est_out).unwrap_or(u64::MAX),
                    ]
                }
                Some((sc, false)) => {
                    let sc = u64::try_from(sc).unwrap_or(u64::MAX);
                    let internal_work = if need_tables {
                        sc.saturating_mul(4).saturating_add(ENCODE_WS_TABLES_BYTES)
                    } else {
                        sc.saturating_mul(2).saturating_add(65_536)
                    };
                    [
                        sc.saturating_mul(2),
                        sc.saturating_mul(2),
                        internal_work,
                        u64::try_from(est_out).unwrap_or(u64::MAX),
                    ]
                }
            };
            let mut wg_sum = 0u64;
            for (slot, bytes) in work_guards.iter_mut().zip(work_sizes) {
                if bytes > 0 {
                    let mut g = OwnedAllocReservation::zero(Arc::clone(&tracker));
                    g.resize(bytes)?;
                    *slot = Some(g);
                    wg_sum = wg_sum.saturating_add(bytes);
                }
            }
            let single_cap = params
                .open_options
                .max_single_mem_alloc
                .map_or(usize::MAX, |v| usize::try_from(v).unwrap_or(usize::MAX));
            let cum_cap = tracker.remaining_cumulated().map_or(usize::MAX, |rem| {
                let rem_sz = usize::try_from(rem).unwrap_or(usize::MAX);
                let while_work = est_out.saturating_add(rem_sz);
                let during_finish = usize::try_from(wg_sum)
                    .unwrap_or(usize::MAX)
                    .saturating_add(rem_sz)
                    / 2;
                while_work.min(during_finish)
            });
            cfg.max_output_bytes = Some(single_cap.min(cum_cap));
        }

        let encoded_res = match encoded {
            None => encode_raw_mcu_u8(input, &cfg, self.parsed_tables.as_ref(), emit_mode),
            Some((_, true)) => encode_raw_mcu_u16(
                &self.scratch_u16,
                &cfg,
                self.parsed_tables.as_ref(),
                emit_mode,
            ),
            Some((_, false)) => encode_with_tables_u16(
                &self.scratch_u16,
                &cfg,
                self.parsed_tables.as_ref(),
                emit_mode,
            ),
        };
        drop(work_guards);
        let encoded_bytes = match encoded_res {
            Ok(v) => v,
            Err(err) => {
                return Err(Self::map_jpeg_err(
                    err,
                    "jpeg-rs encode",
                    &tracker,
                    u64::try_from(est_out).unwrap_or(u64::MAX),
                ));
            }
        };
        Self::finish_guarded_output(&tracker, &mut out_guard, output, encoded_bytes)
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn inspect_sof_subsampling(&self, data: &[u8]) -> Option<[u16; 2]> {
        Self::inspect_sof_subsampling(data).map(|[h, v]| [u16::from(h), u16::from(v)])
    }

    fn cleanup(&mut self) {
        self.strip_counter = 0;
        self.pending_jpegtables_sync = false;
        self.jpeg_tables = None;
        self.parsed_tables = None;
        self.scratch_u16.clear();
        self.scratch_u16.shrink_to_fit();
        self.encode_ws.clear();
        self.cached_encode_cfg = None;
        self.jpeg_tables_res.release();
        self.scratch_u16_res.release();
        self.encode_ws_tables_res.release();
        self.encode_ws_tables_peak = 0;
        self.encode_ws_scratch_res.release();
        self.encode_ws_scratch_peak = 0;
        self.last_tracker = None;
        self.release_decode_ws();
    }
}

impl RasterCodec for JpegCodec {
    fn effective_user_row_bytes(&self, layout: &StrileLayout) -> Option<Result<u64>> {
        self.observed_strip_shape
            .store(layout.image_length, Ordering::Relaxed);
        self.observed_rps
            .store(layout.rows_per_strip, Ordering::Relaxed);
        Self::ycbcr_rgb_row_bytes(self.color_mode, layout)
    }

    fn effective_user_row_bytes_for_width(
        &self,
        layout: &StrileLayout,
        width: u32,
    ) -> Option<Result<u64>> {
        Self::ycbcr_rgb_row_bytes_for_width(self.color_mode, layout, width)
    }

    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        match tag {
            tag_ids::JPEGQUALITY => {
                let q = req_i32(value, "TIFFTAG_JPEGQUALITY")?;
                if !(1..=100).contains(&q) {
                    return Err(TiffError::InvalidParameter(format!(
                        "TIFFTAG_JPEGQUALITY {q} outside 1..=100"
                    )));
                }
                self.quality = q;
                self.jpeg_tables = None;
                self.parsed_tables = None;
                self.encode_ws.reset_tables();
                self.decode_ws.reset_tables();
                self.jpeg_tables_res.release();
                self.encode_ws_tables_res.release();
                self.encode_ws_tables_peak = 0;
                self.cached_encode_cfg = None;
                Ok(true)
            }
            tag_ids::JPEGCOLORMODE => {
                let mode = req_i32(value, "TIFFTAG_JPEGCOLORMODE")?;
                if mode != JPEGCOLORMODE_RAW && mode != JPEGCOLORMODE_RGB {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported TIFFTAG_JPEGCOLORMODE {mode}"
                    )));
                }
                self.color_mode = mode;
                self.cached_encode_cfg = None;
                Ok(true)
            }
            tag_ids::JPEGTABLESMODE => {
                let tm = req_u32(value, "TIFFTAG_JPEGTABLESMODE")?;
                if tm > (JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF) {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported TIFFTAG_JPEGTABLESMODE 0x{tm:x}"
                    )));
                }
                self.tables_mode = tm;
                self.jpeg_tables = None;
                self.parsed_tables = None;
                self.encode_ws.reset_tables();
                self.decode_ws.reset_tables();
                self.jpeg_tables_res.release();
                self.encode_ws_tables_res.release();
                self.encode_ws_tables_peak = 0;
                self.cached_encode_cfg = None;
                Ok(true)
            }
            tag_ids::JPEGTABLES => match value {
                CodecOptionValue::Bytes(bytes) => {
                    let tracker = self.last_tracker.clone();
                    self.set_jpegtables_bytes(bytes, true, tracker.as_ref())
                }
                _ => Err(TiffError::InvalidParameter(String::from(
                    "TIFFTAG_JPEGTABLES expects byte buffer",
                ))),
            },
            tag_ids::JPEGPROC => {
                let proc_val = req_u32(value, "TIFFTAG_JPEGPROC")?;
                if proc_val != JPEGPROC_BASELINE && proc_val != JPEGPROC_LOSSLESS {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported TIFFTAG_JPEGPROC {proc_val}"
                    )));
                }
                self.jpeg_proc = proc_val;
                self.cached_encode_cfg = None;
                Ok(true)
            }
            tag_ids::YCBCRSUBSAMPLING => {
                let [h, v] = Self::parse_subsampling_opt(value, self.current_subsampling()[1])?;
                self.apply_subsampling(h, v);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn set_bytes_option_tracked(
        &mut self,
        tag: u32,
        bytes: &[u8],
        store_raw_copy: bool,
        tracker: &Arc<AllocTracker>,
    ) -> Result<bool> {
        self.last_tracker = Some(Arc::clone(tracker));
        match tag {
            tag_ids::JPEGTABLES => self.set_jpegtables_bytes(bytes, store_raw_copy, Some(tracker)),
            tag_ids::YCBCRSUBSAMPLING => {
                let [h, v] = Self::parse_subsampling_bytes(bytes)?;
                self.apply_subsampling(h, v);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
        match tag {
            tag_ids::JPEGQUALITY => Some(CodecOptionValue::I32(self.quality)),
            tag_ids::JPEGCOLORMODE => Some(CodecOptionValue::I32(self.color_mode)),
            tag_ids::JPEGTABLESMODE => Some(CodecOptionValue::U32(self.tables_mode)),
            tag_ids::JPEGTABLES => self.jpeg_tables.clone().map(CodecOptionValue::Bytes),
            tag_ids::JPEGPROC => Some(CodecOptionValue::U32(self.jpeg_proc)),
            _ => None,
        }
    }

    fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
        if self.pending_jpegtables_sync {
            self.pending_jpegtables_sync = false;
            if let Some(bytes) = &self.jpeg_tables {
                return vec![(tag_ids::JPEGTABLES, TagValue::Undefined(bytes.clone()))];
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_rejects_12bit_short_frame_and_precision_mismatch() {
        // 2x4, bps=12 strip buffer is 12 bytes (row_packed_bytes = 3 * 4 = 12).
        // Short 2x3 frame has only 6 samples (total_packed = 9 != 12) -> must NOT fall back to 16-bit LE.
        let mut dst = [0u8; 12];
        let samples = [0xABC_u16; 6];
        let written =
            JpegCodec::copy_u16_samples_out(&samples, 12, 2, 3, ByteOrder::Little, &mut dst)
                .unwrap();
        assert_eq!(written, 9);
        let mut dst_u16 = [0u8; 8];
        assert_eq!(
            JpegCodec::copy_u16_samples_out(
                &[100, 200, 300, 400],
                16,
                2,
                2,
                ByteOrder::Little,
                &mut dst_u16
            )
            .unwrap(),
            8
        );

        // Exact precision enforcement in copy_decoded_image_to_output.
        let u8_buf = SampleBuffer::U8(vec![10, 20, 30, 40]);
        assert!(
            JpegCodec::copy_decoded_image_to_output(
                &u8_buf,
                4,
                8,
                4,
                1,
                ByteOrder::Little,
                &mut [0; 4]
            )
            .is_err()
        );
        let u16_buf = SampleBuffer::U16(vec![10, 20, 30, 40]);
        assert!(
            JpegCodec::copy_decoded_image_to_output(
                &u16_buf,
                12,
                16,
                4,
                1,
                ByteOrder::Little,
                &mut [0; 8]
            )
            .is_err()
        );
        assert!(
            JpegCodec::copy_decoded_image_to_output(
                &u16_buf,
                16,
                12,
                4,
                1,
                ByteOrder::Little,
                &mut [0; 6]
            )
            .is_err()
        );
    }

    #[test]
    fn jpeg_sof_hook_and_ratio_budget_use_actual_strip_rows() {
        let mut codec = JpegCodec::new();
        let mut enc_params = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        enc_params.photometric = Photometric::Rgb;
        let mut enc_rgb = Vec::new();
        codec.setup_encode(&enc_params).unwrap();
        codec
            .encode_strip_or_tile(&enc_params, &vec![128u8; 16 * 16 * 3], &mut enc_rgb)
            .unwrap();
        assert_eq!(
            Codec::inspect_sof_subsampling(&codec, &enc_rgb),
            Some([1, 1])
        );

        let mut p = CodecParams::for_strip(compression::JPEG, 2048, 2049, 8, 3).unwrap();
        p.rows_per_strip = 2048;
        p.open_options.max_compression_ratio = Some(10.0);
        let rows = JpegCodec::infer_decode_rows(&p, 2048, 2048, 3, false, [2, 2], 6144).unwrap();
        assert_eq!(rows, 1);
        let opts = JpegCodec::decode_options_for_input(&p, 2048, rows, 740, 6144);
        assert_eq!(opts.max_height, 1);
        assert!(opts.max_memory_bytes <= 740 * 10 * 4);

        let mut p_both = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_both.open_options.max_single_mem_alloc = Some(1024);
        p_both.open_options.max_cumulated_mem_alloc = Some(2048);
        p_both.open_options.max_compression_ratio = Some(f64::MAX);
        let o1 = JpegCodec::decode_options_for_input(&p_both, 16, 16, 100, 768);
        assert_eq!(o1.max_memory_bytes, 1024);
        p_both.open_options.max_single_mem_alloc = None;
        let o2 = JpegCodec::decode_options_for_input(&p_both, 16, 16, 100, 768);
        assert_eq!(o2.max_memory_bytes, 2048);
    }

    #[test]
    fn jpeg_effective_user_row_bytes_for_width_and_workspace_reuse() {
        let mut codec = JpegCodec::new();
        codec
            .set_option(
                tag_ids::JPEGCOLORMODE,
                &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
            )
            .unwrap();
        let layout = StrileLayout::new_stripped(32, 16, 3, 8, 16)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(2, 2);
        assert_eq!(
            codec
                .effective_user_row_bytes_for_width(&layout, 64)
                .transpose()
                .unwrap(),
            Some(64 * 3)
        );
        assert_eq!(
            codec
                .effective_user_row_bytes_for_width(&layout, 16)
                .transpose()
                .unwrap(),
            Some(16 * 3)
        );

        let mut enc_params = CodecParams::for_strip(compression::JPEG, 32, 16, 8, 3).unwrap();
        enc_params.photometric = Photometric::YCbCr;
        codec
            .set_option(
                tag_ids::YCBCRSUBSAMPLING,
                &CodecOptionValue::U32(0x0002_0002),
            )
            .unwrap();
        codec.setup_encode(&enc_params).unwrap();

        let row = [120u8; 32 * 3];
        let mut strip_in = Vec::with_capacity(32 * 16 * 3);
        for _ in 0..16 {
            strip_in.extend_from_slice(&row);
        }
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        codec
            .encode_strip_or_tile(&enc_params, &strip_in, &mut s1)
            .unwrap();
        codec
            .encode_strip_or_tile(&enc_params, &strip_in, &mut s2)
            .unwrap();
        assert_eq!(s1, s2);

        let mut dec_params = enc_params.clone();
        dec_params.rows_per_strip = 16;
        codec.setup_decode(&dec_params).unwrap();
        let mut out1 = vec![0u8; strip_in.len()];
        let mut out2 = vec![0u8; strip_in.len()];
        assert_eq!(
            codec
                .decode_strip_or_tile(&dec_params, &s1, &mut out1)
                .unwrap(),
            strip_in.len()
        );
        assert_eq!(
            codec
                .decode_strip_or_tile(&dec_params, &s2, &mut out2)
                .unwrap(),
            strip_in.len()
        );
        assert_eq!(out1, out2);

        codec.cleanup();
        assert!(codec.cached_encode_cfg.is_none());
    }

    #[test]
    fn jpeg_tiled_row_bytes_12bit_copy_errors_and_empty_decode_output() {
        let mut codec = JpegCodec::new();
        codec
            .set_option(
                tag_ids::JPEGCOLORMODE,
                &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
            )
            .unwrap();
        let tiled = StrileLayout::new_tiled(64, 64, 16, 16, 8, 3)
            .with_photometric(Photometric::YCbCr)
            .with_ycbcr_subsampling(2, 2);
        assert_eq!(
            codec.effective_user_row_bytes(&tiled).transpose().unwrap(),
            Some(16 * 3)
        );

        // 12-bit packed output overflow (line 546) and sample-count mismatch (lines 554-559).
        crate::codecs::test_asserts::assert_overflow(JpegCodec::copy_u16_samples_out(
            &[],
            12,
            2,
            usize::MAX,
            ByteOrder::Little,
            &mut [],
        ));
        crate::codecs::test_asserts::assert_codec_err(JpegCodec::copy_u16_samples_out(
            &[1, 2],
            12,
            2,
            2,
            ByteOrder::Little,
            &mut [0u8; 6],
        ));
        crate::codecs::test_asserts::assert_codec_err(JpegCodec::copy_u16_samples_out(
            &[],
            12,
            0,
            0,
            ByteOrder::Little,
            &mut [],
        ));

        // Empty output triggers infer_decode_rows error propagation in decode_strip_or_tile (line 795).
        let mut rgb_params = CodecParams::for_strip(compression::JPEG, 4, 2, 8, 3).unwrap();
        rgb_params.photometric = Photometric::Rgb;
        codec.setup_decode(&rgb_params).unwrap();
        assert!(
            codec
                .decode_strip_or_tile(&rgb_params, &[0xFF, 0xD8], &mut [])
                .is_err()
        );
    }

    #[test]
    fn jpeg_resolve_color_space_cache_sample_format_and_u16_overflow() {
        use crate::codecs::test_asserts::{
            ExpectedErr, assert_codec_err, assert_err, assert_overflow,
        };

        // 1. Invalid observed subsampling hits subsampling_from_hv `?` in resolve_color_space.
        let codec = JpegCodec::new();
        codec
            .observed_subsampling
            .store((3 << 16) | 1, Ordering::Relaxed);
        let mut ycbcr = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 3).unwrap();
        ycbcr.photometric = Photometric::YCbCr;
        assert_err(
            codec.resolve_color_space(&ycbcr),
            ExpectedErr::InvalidTag(530),
        );

        // Direct read_u16_samples_into overflow (`L607`).
        assert_overflow(JpegCodec::read_u16_samples_into(
            &[],
            usize::MAX / 2,
            4,
            16,
            ByteOrder::Little,
            &mut Vec::new(),
        ));

        // 2. build_encode_config_cached cache invalidation when SampleFormat != Uint.
        let mut gray = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 1).unwrap();
        gray.photometric = Photometric::MinIsBlack;
        gray.sample_format = SampleFormat::Uint;
        let mut c2 = JpegCodec::new();
        let cfg1 = c2
            .build_encode_config_cached(&gray, 8, 8, Subsampling::S444)
            .unwrap();
        assert_eq!(cfg1.precision, 8);
        gray.sample_format = SampleFormat::Int;
        assert_codec_err(c2.build_encode_config_cached(&gray, 8, 8, Subsampling::S444));

        // 3. Tiled 16-bit CMYK with u32::MAX tile dimensions hits pixel sample count overflow (`L987`).
        let mut cmyk_huge =
            CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 16, 4).unwrap();
        cmyk_huge.photometric = Photometric::Separated;
        let mut c3 = JpegCodec::new();
        c3.tables_mode = 0;
        assert_overflow(c3.encode_strip_or_tile(&cmyk_huge, &[], &mut Vec::new()));
    }

    #[test]
    fn jpeg_tracks_retained_workspaces_and_enforces_4k_encode_and_remaining_decode_caps() {
        use crate::common::{OpenOptions, OwnedAllocReservation};
        use crate::io::MemIo;
        use crate::raster_io::TiffFile;

        let width = 128u32;
        let height = 342u32;
        let sample_len = (width * height * 3) as usize; // ~131,328 bytes (> 128 KiB)
        let rgb_in: Vec<u8> = (0..sample_len)
            .map(|i| i.wrapping_mul(29).to_le_bytes()[0])
            .collect();

        // 1. SAFE-S1T19-W3R-002: 4 KiB cap rejects 8-bit Baseline, optimize_huffman, Lossless, and 16-bit encode cleanly.
        for (bps, tables_mode, proc_val, input_slice) in [
            (
                8u16,
                JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF,
                JPEGPROC_BASELINE,
                rgb_in.as_slice(),
            ),
            (8u16, 0u32, JPEGPROC_BASELINE, rgb_in.as_slice()),
            (8u16, 0u32, JPEGPROC_LOSSLESS, rgb_in.as_slice()),
            (16u16, 0u32, JPEGPROC_LOSSLESS, rgb_in.as_slice()),
        ] {
            let mut enc_codec = JpegCodec::new();
            enc_codec.tables_mode = tables_mode;
            enc_codec.jpeg_proc = proc_val;
            let h_adj = if bps == 16 { height / 2 } else { height };
            let mut params =
                CodecParams::for_strip(compression::JPEG, width, h_adj, bps, 3).unwrap();
            let valid_len = (width as usize) * (h_adj as usize) * 3 * usize::from(bps / 8);
            let slice = &input_slice[..valid_len.min(input_slice.len())];
            params.photometric = Photometric::Rgb;
            params.open_options = OpenOptions {
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            };
            let mut out = Vec::new();
            let err = enc_codec
                .encode_strip_or_tile(&params, slice, &mut out)
                .unwrap_err();
            crate::codecs::test_asserts::assert_alloc_limit(Err::<(), _>(err));
            assert_eq!(out.capacity(), 0);
        }

        // 2. Encode & decode retain tracked workspace reservations and release completely on cleanup().
        let tracker_enc = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
            ..OpenOptions::default()
        }));
        let mut enc_codec = JpegCodec::new();
        let mut p_enc = CodecParams::for_strip(compression::JPEG, 32, 32, 8, 3).unwrap();
        p_enc.photometric = Photometric::Rgb;
        p_enc.alloc_tracker = Some(Arc::clone(&tracker_enc));
        enc_codec.setup_encode(&p_enc).unwrap();
        let tables_used = tracker_enc.used_bytes();
        assert!(tables_used > 0);
        let strip_src = vec![100u8; 32 * 32 * 3];
        let mut enc_strip = Vec::new();
        enc_codec
            .encode_strip_or_tile(&p_enc, &strip_src, &mut enc_strip)
            .unwrap();
        let after_strip1 = tracker_enc.used_bytes();
        assert!(after_strip1 > tables_used);
        let mut enc_strip2 = Vec::new();
        enc_codec
            .encode_strip_or_tile(&p_enc, &strip_src, &mut enc_strip2)
            .unwrap();
        assert!(tracker_enc.used_bytes() >= after_strip1);
        let jpegtables_bytes = enc_codec.jpeg_tables.clone().unwrap();
        enc_codec.cleanup();
        assert_eq!(tracker_enc.used_bytes(), 0);
        assert!(enc_codec.jpeg_tables.is_none());
        assert!(enc_codec.parsed_tables.is_none());

        let tracker_dec = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(512 * 1024),
            ..OpenOptions::default()
        }));
        let mut dec_codec = JpegCodec::new();
        dec_codec
            .set_option(
                tag_ids::JPEGTABLES,
                &CodecOptionValue::Bytes(jpegtables_bytes.clone()),
            )
            .unwrap();
        let mut p_dec = CodecParams::for_strip(compression::JPEG, 32, 32, 8, 3).unwrap();
        p_dec.photometric = Photometric::Rgb;
        p_dec.alloc_tracker = Some(Arc::clone(&tracker_dec));
        dec_codec.setup_decode(&p_dec).unwrap();
        let mut dec_out = vec![0u8; 32 * 32 * 3];
        dec_codec
            .decode_strip_or_tile(&p_dec, &enc_strip, &mut dec_out)
            .unwrap();
        assert!(tracker_dec.used_bytes() > 0);
        dec_codec.cleanup();
        assert_eq!(tracker_dec.used_bytes(), 0);

        // First-decode error on corrupt data releases decode_ws immediately.
        let mut bad_codec = JpegCodec::new();
        assert!(
            bad_codec
                .decode_strip_or_tile(&p_dec, &[0xFF, 0xD8, 0xFF, 0xD9], &mut dec_out)
                .is_err()
        );
        assert_eq!(tracker_dec.used_bytes(), 0);

        // 3. SAFE-S1T19-W3R-001: remaining_cumulated() blocks decode when pre-held bytes leave too little headroom.
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&tracker_dec));
        hold.resize(500 * 1024).unwrap();
        let mut tight_dec = JpegCodec::new();
        tight_dec
            .set_option(
                tag_ids::JPEGTABLES,
                &CodecOptionValue::Bytes(jpegtables_bytes),
            )
            .unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(tight_dec.decode_strip_or_tile(
            &p_dec,
            &enc_strip,
            &mut dec_out,
        ));
        drop(hold);

        // Progressive JPEG decode also enforces remaining_cumulated() cleanly via decode_options.
        let prog_cfg = EncodeConfig::new(32, 32, ColorSpace::Rgb)
            .with_mode(EncodingMode::Progressive)
            .with_subsampling(Subsampling::S444);
        let prog_bytes = jpeg_rs::encode_u8(&strip_src, &prog_cfg).unwrap();
        let tracker_prog = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(50 * 1024),
            ..OpenOptions::default()
        }));
        let mut hold_prog = OwnedAllocReservation::zero(Arc::clone(&tracker_prog));
        hold_prog.resize(3072).unwrap();
        let mut p_prog = p_dec.clone();
        p_prog.alloc_tracker = Some(Arc::clone(&tracker_prog));
        let mut prog_codec = JpegCodec::new();
        crate::codecs::test_asserts::assert_alloc_limit(prog_codec.decode_strip_or_tile(
            &p_prog,
            &prog_bytes,
            &mut dec_out,
        ));
        drop(hold_prog);

        // 4. End-to-end 1024x1024 RGB JPEG read_rgba_image under 8 MiB fails cleanly (no untracked spike).
        let mem_tiff = {
            let mut tf = TiffFile::open(MemIo::from_vec(Vec::new()), "w").unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1024]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1024]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
                .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JPEG]),
            )
            .unwrap();
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1024]))
                .unwrap();
            let big_rgb: Vec<u8> = (0usize..1024 * 1024 * 3)
                .map(|i| (i * 17).to_le_bytes()[0])
                .collect();
            tf.write_encoded_strip(0, &big_rgb).unwrap();
            tf.write_directory().unwrap();
            tf.into_io().into_vec()
        };
        let mut tf_read = TiffFile::open_with_options(
            MemIo::from_vec(mem_tiff.clone()),
            "rm",
            OpenOptions {
                max_cumulated_mem_alloc: Some(8 * 1024 * 1024),
                ..OpenOptions::default()
            },
            crate::ifd::IfdReadOptions::default(),
        )
        .unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(tf_read.read_rgba_image(true));
        let mut tf_ok = TiffFile::open_with_options(
            MemIo::from_vec(mem_tiff),
            "rm",
            OpenOptions {
                max_cumulated_mem_alloc: Some(16 * 1024 * 1024),
                ..OpenOptions::default()
            },
            crate::ifd::IfdReadOptions::default(),
        )
        .unwrap();
        let rgba_img = tf_ok.read_rgba_image(true).unwrap();
        assert_eq!(rgba_img.width, 1024);
        assert_eq!(rgba_img.height, 1024);
    }

    #[test]
    fn jpeg_u16_raw_mcu_lossless_and_set_option_budget_paths() {
        use crate::codecs::test_asserts::assert_alloc_limit;
        use crate::common::{OpenOptions, OwnedAllocReservation};

        // 12-bit packed & raw MCU encode under 4 KiB cap hits AllocationLimitExceeded.
        let mut c = JpegCodec::new();
        c.jpeg_proc = JPEGPROC_LOSSLESS;
        let mut p12 = CodecParams::for_strip(compression::JPEG, 32, 32, 12, 1).unwrap();
        p12.photometric = Photometric::MinIsBlack;
        p12.open_options = OpenOptions {
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        };
        let packed_len = (32usize * 12).div_ceil(8) * 32;
        assert_alloc_limit(c.encode_strip_or_tile(&p12, &vec![0u8; packed_len], &mut Vec::new()));
        assert!(
            c.encode_strip_or_tile(&p12, &[0u8; 5], &mut Vec::new())
                .is_err()
        );

        // Raw YCbCr u8 encode & decode under tight remaining_cumulated().
        let mut raw_c = JpegCodec::new();
        raw_c.tables_mode = 0;
        raw_c
            .set_option(
                tag_ids::YCBCRSUBSAMPLING,
                &CodecOptionValue::U32((2 << 16) | 2),
            )
            .unwrap();
        let mut p_raw = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_raw.photometric = Photometric::YCbCr;
        let mcu_len = raw_mcu_buffer_len(16, 16, 2, 2).unwrap();
        let mut enc_raw = Vec::new();
        raw_c.setup_encode(&p_raw).unwrap();
        raw_c
            .encode_strip_or_tile(&p_raw, &vec![128u8; mcu_len], &mut enc_raw)
            .unwrap();

        let tight_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        let mut hold = OwnedAllocReservation::zero(Arc::clone(&tight_tracker));
        hold.resize(3072).unwrap();
        p_raw.alloc_tracker = Some(Arc::clone(&tight_tracker));
        assert_alloc_limit(raw_c.encode_strip_or_tile(
            &p_raw,
            &vec![128u8; mcu_len],
            &mut Vec::new(),
        ));
        let mut raw_out = vec![0u8; mcu_len];
        assert_alloc_limit(raw_c.decode_strip_or_tile(&p_raw, &enc_raw, &mut raw_out));

        // Ensure setup_encode checks JPEGTables allocation against tiny caps (200 B).
        let mut p_tiny_tables = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_tiny_tables.photometric = Photometric::Rgb;
        p_tiny_tables.open_options = OpenOptions {
            max_cumulated_mem_alloc: Some(200),
            ..OpenOptions::default()
        };
        assert_alloc_limit(JpegCodec::new().setup_encode(&p_tiny_tables));

        // Capped (512 KiB) raw YCbCr u8 and 16-bit Lossless encode succeed cleanly via finish_guarded_output.
        let ok_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(512 * 1024),
            ..OpenOptions::default()
        }));
        let mut p_raw_ok = p_raw.clone();
        p_raw_ok.alloc_tracker = Some(Arc::clone(&ok_tracker));
        let mut raw_ok_out = Vec::new();
        raw_c
            .encode_strip_or_tile(&p_raw_ok, &vec![128u8; mcu_len], &mut raw_ok_out)
            .unwrap();
        assert!(!raw_ok_out.is_empty());

        let mut p16_ok = CodecParams::for_strip(compression::JPEG, 16, 16, 16, 1).unwrap();
        p16_ok.photometric = Photometric::MinIsBlack;
        p16_ok.alloc_tracker = Some(Arc::clone(&ok_tracker));
        let mut c16 = JpegCodec::new();
        c16.jpeg_proc = JPEGPROC_LOSSLESS;
        let mut out16 = Vec::new();
        c16.encode_strip_or_tile(&p16_ok, &vec![0u8; 16 * 16 * 2], &mut out16)
            .unwrap();
        assert!(!out16.is_empty());
        assert!(
            c16.encode_strip_or_tile(&p16_ok, &[0u8; 3], &mut Vec::new())
                .is_err()
        );

        // set_option releases cached tables_res & encode_ws_tables_res cleanly.
        assert_eq!(
            raw_c.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(80)),
            Ok(true)
        );
        assert_eq!(
            raw_c.set_option(
                tag_ids::JPEGTABLESMODE,
                &CodecOptionValue::U32(JPEGTABLESMODE_QUANT)
            ),
            Ok(true)
        );
        assert_eq!(
            raw_c.set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(Vec::new())),
            Ok(true)
        );
        raw_c.cleanup();
        assert_eq!(tight_tracker.used_bytes(), 3072);
        drop(hold);
    }

    #[test]
    fn jpeg_clone_debug_trait_sof_edges_and_stage2b_remaining_branches() {
        use crate::codecs::test_asserts::{
            assert_alloc_limit, assert_codec_err, assert_invalid_param, assert_overflow,
        };
        use crate::common::OpenOptions;

        // 1. Default, Debug, Clone (with populated tables & atomics), name/scheme, pre/post hooks, take_post_encode_tags.
        let mut base = JpegCodec::default();
        assert_eq!(base.name(), "JPEG");
        assert_eq!(base.scheme(), compression::JPEG);
        assert!(!format!("{base:?}").is_empty());
        assert!(base.take_post_encode_tags().is_empty());

        base.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(91))
            .unwrap();
        base.set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![1, 1]),
        )
        .unwrap();
        let mut p_rgb = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_rgb.photometric = Photometric::Rgb;
        base.setup_encode(&p_rgb).unwrap();
        base.pre_encode(&p_rgb, 0).unwrap();
        base.observed_strip_shape.store(16, Ordering::Relaxed);
        base.observed_rps.store(16, Ordering::Relaxed);
        base.strip_counter = 2;

        let mut cloned = base.clone();
        assert!(!format!("{cloned:?}").is_empty());
        assert_eq!(
            cloned.get_option(tag_ids::JPEGQUALITY),
            Some(CodecOptionValue::I32(91))
        );
        assert_eq!(cloned.strip_counter, 2);
        assert_eq!(cloned.observed_strip_shape.load(Ordering::Relaxed), 16);
        assert_eq!(cloned.observed_rps.load(Ordering::Relaxed), 16);
        assert!(cloned.jpeg_tables.is_none());
        assert!(cloned.take_post_encode_tags().is_empty());
        assert_eq!(base.take_post_encode_tags().len(), 1);

        // pending_jpegtables_sync == true after set_option cleared jpeg_tables hits L1606.
        base.set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(85))
            .unwrap();
        assert!(base.take_post_encode_tags().is_empty());

        // Encode & decode via cloned codec, plus pre_decode/post_encode.
        let rgb_16 = vec![110u8; 16 * 16 * 3];
        let mut enc_rgb = Vec::new();
        cloned
            .encode_strip_or_tile(&p_rgb, &rgb_16, &mut enc_rgb)
            .unwrap();
        cloned.post_encode(&p_rgb, &mut enc_rgb).unwrap();
        cloned.setup_decode(&p_rgb).unwrap();
        cloned.pre_decode(&p_rgb, 0).unwrap();
        let mut dec_rgb = vec![0u8; rgb_16.len()];
        assert_eq!(
            cloned
                .decode_strip_or_tile(&p_rgb, &enc_rgb, &mut dec_rgb)
                .unwrap(),
            rgb_16.len()
        );

        // 2. inspect_sof_subsampling malformed marker edge cases (L194, 203, 208, 221, 225).
        assert_eq!(
            JpegCodec::inspect_sof_subsampling(&[0xFF, 0xD8, 0xFF, 0xFF]),
            None
        );
        assert_eq!(
            JpegCodec::inspect_sof_subsampling(&[0xFF, 0xC0, 0x00, 0x08]),
            None
        );
        assert_eq!(
            JpegCodec::inspect_sof_subsampling(&[0xFF, 0xC0, 0x00, 0x08, 8, 0, 1, 0, 1, 0]),
            None
        );
        assert_eq!(
            JpegCodec::inspect_sof_subsampling(&[0xFF, 0xE0, 0x00]),
            None
        );
        assert_eq!(
            JpegCodec::inspect_sof_subsampling(&[0xFF, 0xE0, 0x00, 0x01, 0x00]),
            None
        );

        // 3. map_jpeg_err direct coverage ("allocation failed", "memory", non-limit, uncapped).
        let uncapped = AllocTracker::new(&OpenOptions::default());
        let capped = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        });
        assert_alloc_limit(Err::<(), _>(JpegCodec::map_jpeg_err(
            JpegError::LimitExceeded("buffer allocation failed"),
            "jpeg-rs decode",
            &capped,
            128,
        )));
        assert_alloc_limit(Err::<(), _>(JpegCodec::map_jpeg_err(
            JpegError::LimitExceeded("memory cap"),
            "jpeg-rs encode",
            &capped,
            128,
        )));
        assert_codec_err(Err::<(), _>(JpegCodec::map_jpeg_err(
            JpegError::LimitExceeded("dimensions"),
            "jpeg-rs decode",
            &capped,
            128,
        )));
        assert_codec_err(Err::<(), _>(JpegCodec::map_jpeg_err(
            JpegError::LimitExceeded("buffer allocation failed"),
            "jpeg-rs decode",
            &uncapped,
            128,
        )));
        assert_codec_err(Err::<(), _>(JpegCodec::map_jpeg_err(
            JpegError::UnexpectedEof,
            "jpeg-rs decode",
            &capped,
            128,
        )));

        // 4. ensure_encode_tables error branches (L436 NaN OpenOptions, L442 reserve_bytes > est_tables=590).
        let mut tbl_c = JpegCodec::new();
        let mut p_nan = p_rgb.clone();
        p_nan.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(tbl_c.setup_encode(&p_nan));
        let mut p_600 = p_rgb.clone();
        p_600.open_options.max_cumulated_mem_alloc = Some(600);
        assert_alloc_limit(tbl_c.setup_encode(&p_600));

        // 5. copy_u16_samples_out 12-bit OutOfBounds (L655-658), read_u16_samples_into & expected_u16_input_len edges.
        assert!(
            JpegCodec::copy_u16_samples_out(&[0; 4], 12, 2, 2, ByteOrder::Little, &mut [0u8; 2])
                .is_err()
        );
        let mut u16_tmp = Vec::new();
        assert_overflow(JpegCodec::read_u16_samples_into(
            &[],
            usize::MAX / 16,
            16,
            12,
            ByteOrder::Little,
            &mut u16_tmp,
        ));
        assert_overflow(JpegCodec::read_u16_samples_into(
            &[],
            usize::MAX / 2 + 1,
            1,
            16,
            ByteOrder::Little,
            &mut u16_tmp,
        ));
        assert!(
            JpegCodec::read_u16_samples_into(&[0u8; 3], 2, 2, 16, ByteOrder::Little, &mut u16_tmp)
                .is_err()
        );
        // bps=12 with unpacked u16 input (8 bytes for 4 samples instead of 6 packed bytes, L728).
        let unpacked_12 = [0x01u8, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00];
        JpegCodec::read_u16_samples_into(&unpacked_12, 2, 2, 12, ByteOrder::Little, &mut u16_tmp)
            .unwrap();
        assert_eq!(u16_tmp, [1, 2, 3, 4]);
        assert_overflow(JpegCodec::expected_u16_input_len(
            0,
            (usize::MAX / 16) * 16,
            usize::MAX / 16,
            16,
            12,
        ));
        assert_overflow(JpegCodec::expected_u16_input_len(
            0,
            usize::MAX / 2 + 1,
            usize::MAX / 2 + 1,
            1,
            16,
        ));

        // 6. reserve_decode_ws tracker-switch failures (L921, L922, L923).
        let mut standalone = JpegCodec::new();
        standalone.tables_mode = 0;
        let mut enc_self_rgb = Vec::new();
        standalone
            .encode_strip_or_tile(&p_rgb, &rgb_16, &mut enc_self_rgb)
            .unwrap();
        for switch_cap in [100u64, 1024, 15 * 1024] {
            let mut ws_c = JpegCodec::new();
            let t1 = Arc::new(AllocTracker::new(&OpenOptions {
                max_cumulated_mem_alloc: Some(512 * 1024),
                ..OpenOptions::default()
            }));
            let mut p_d1 = p_rgb.clone();
            p_d1.alloc_tracker = Some(t1);
            ws_c.decode_strip_or_tile(&p_d1, &enc_self_rgb, &mut dec_rgb)
                .unwrap();
            let t2 = Arc::new(AllocTracker::new(&OpenOptions {
                max_cumulated_mem_alloc: Some(switch_cap),
                ..OpenOptions::default()
            }));
            let mut p_d2 = p_rgb.clone();
            p_d2.alloc_tracker = Some(t2);
            assert_alloc_limit(ws_c.decode_strip_or_tile(&p_d2, &enc_self_rgb, &mut dec_rgb));
        }

        // 7. encode_strip_or_tile branches: L1240, L1242, L1253, L1264, L1266, L1285-1287, L1297-1315, L1318, L1333, L1340, L1365, L1423, L1427, L962, L967.
        let mut c_nt = JpegCodec::new();
        c_nt.tables_mode = 0;
        let mut p_nt_nan = p_rgb.clone();
        p_nt_nan.open_options.max_compression_ratio = Some(f64::NAN);
        assert_invalid_param(c_nt.encode_strip_or_tile(&p_nt_nan, &rgb_16, &mut Vec::new()));

        let mut p_nt_pre = p_rgb.clone();
        p_nt_pre.open_options.max_single_mem_alloc = Some(64);
        let mut pre_out = Vec::with_capacity(128);
        assert_alloc_limit(c_nt.encode_strip_or_tile(&p_nt_pre, &rgb_16, &mut pre_out));

        let mut p_huge8 =
            CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 8, 3).unwrap();
        p_huge8.photometric = Photometric::Rgb;
        assert_overflow(c_nt.encode_strip_or_tile(&p_huge8, &[], &mut Vec::new()));

        let mut p_huge_y =
            CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 8, 3).unwrap();
        p_huge_y.photometric = Photometric::YCbCr;
        assert_overflow(c_nt.encode_strip_or_tile(&p_huge_y, &[], &mut Vec::new()));

        // Q >= 90 with spp=3, [1,1] (L1264) and spp=1 (L1266).
        let mut c_q95 = JpegCodec::new();
        c_q95
            .set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(95))
            .unwrap();
        c_q95
            .set_option(
                tag_ids::YCBCRSUBSAMPLING,
                &CodecOptionValue::Bytes(vec![1, 1]),
            )
            .unwrap();
        c_q95
            .encode_strip_or_tile(&p_rgb, &rgb_16, &mut Vec::new())
            .unwrap();
        let p_gray = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 1).unwrap();
        c_q95
            .encode_strip_or_tile(&p_gray, &[90u8; 16 * 16], &mut Vec::new())
            .unwrap();

        // 8-bit Lossless capped encode success (L1285-1287).
        let mut c_ll8 = JpegCodec::new();
        c_ll8
            .set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
            .unwrap();
        c_ll8
            .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap();
        let mut p_ll8 = p_rgb.clone();
        p_ll8.open_options.max_cumulated_mem_alloc = Some(512 * 1024);
        c_ll8
            .encode_strip_or_tile(&p_ll8, &rgb_16, &mut Vec::new())
            .unwrap();

        // non_streaming (Progressive & optimize_huffman) capped success + g0/g1 tight single-alloc errors (L1297-1315).
        let mut c_prog = JpegCodec::new();
        c_prog.tables_mode = 0;
        let mut prog_tpl = c_prog.build_encode_config(&p_rgb, 64, 256).unwrap();
        prog_tpl.mode = EncodingMode::Progressive;
        c_prog.cached_encode_cfg = Some((8, 3, Photometric::Rgb, PlanarConfig::Contig, prog_tpl));
        let mut p_64 = CodecParams::for_strip(compression::JPEG, 64, 256, 8, 3).unwrap();
        p_64.photometric = Photometric::Rgb;
        p_64.open_options.max_cumulated_mem_alloc = Some(2 * 1024 * 1024);
        c_prog
            .encode_strip_or_tile(&p_64, &vec![80u8; 64 * 256 * 3], &mut Vec::new())
            .unwrap();

        // Baseline + optimize_huffman = true (covers second arm of non_streaming `||`).
        let mut c_opt = JpegCodec::new();
        c_opt.tables_mode = 0;
        let mut opt_tpl = c_opt.build_encode_config(&p_rgb, 16, 16).unwrap();
        opt_tpl.optimize_huffman = true;
        c_opt.cached_encode_cfg = Some((8, 3, Photometric::Rgb, PlanarConfig::Contig, opt_tpl));
        let mut p_opt = p_rgb.clone();
        p_opt.open_options.max_cumulated_mem_alloc = Some(512 * 1024);
        c_opt
            .encode_strip_or_tile(&p_opt, &rgb_16, &mut Vec::new())
            .unwrap();

        // Fail g0.resize(sample_count) at L1311 (max_single=110 KiB > ENCODE_WS_TABLES_BYTES=100 KiB, sample_count=150 KiB).
        let mut p_g0_fail = CodecParams::for_strip(compression::JPEG, 128, 400, 8, 3).unwrap();
        p_g0_fail.photometric = Photometric::Rgb;
        p_g0_fail.open_options = OpenOptions {
            max_single_mem_alloc: Some(110 * 1024),
            max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
            ..OpenOptions::default()
        };
        assert_alloc_limit(c_prog.encode_strip_or_tile(
            &p_g0_fail,
            &vec![1u8; 128 * 400 * 3],
            &mut Vec::new(),
        ));

        // Fail g1.resize(sample_count*2) at L1313 (max_single=110 KiB, sample_count=60 KiB, 2*sample_count=120 KiB).
        let mut p_g1_fail = CodecParams::for_strip(compression::JPEG, 80, 256, 8, 3).unwrap();
        p_g1_fail.photometric = Photometric::Rgb;
        p_g1_fail.open_options = OpenOptions {
            max_single_mem_alloc: Some(110 * 1024),
            max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
            ..OpenOptions::default()
        };
        assert_alloc_limit(c_prog.encode_strip_or_tile(
            &p_g1_fail,
            &vec![1u8; 80 * 256 * 3],
            &mut Vec::new(),
        ));

        // L1318 out_guard.ensure_capacity failure (reserve_encode_ws passes with tables=100K + scratch=1280 + out_extra=4096 = 107712,
        // then out_guard.ensure_capacity(est_out=4096) exceeds 108 KiB cap? Wait: out_extra is 4096, and ensure_capacity needs 4096 ->
        // Actually reserve_encode_ws only checks check_tracker_delta (doesn't reserve out_extra), so remaining after reserve_encode_ws is
        // cap - 103680. If cap = 107_750: check_tracker_delta(107_776) -> no, cap >= 107_776. Wait: with external tracker & prealloc?
        // Easier: max_single_mem_alloc = Some(101 * 1024) while est_out > 101 * 1024 (e.g. Q=95, [1,1], 160x300 RGB -> sample_count=144K, est_out=288K)!).
        let mut p_out_single = CodecParams::for_strip(compression::JPEG, 160, 300, 8, 3).unwrap();
        p_out_single.photometric = Photometric::Rgb;
        p_out_single.open_options.max_single_mem_alloc = Some(105 * 1024);
        assert_alloc_limit(c_q95.encode_strip_or_tile(
            &p_out_single,
            &vec![77u8; 160 * 300 * 3],
            &mut Vec::new(),
        ));

        // Output growth past est_out = 9216 hits max_output_bytes cap: noisy 64x64 Q=89 RGB.
        let mut c_noisy = JpegCodec::new();
        c_noisy.tables_mode = 0;
        c_noisy
            .set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(89))
            .unwrap();
        let mut state = 0x1234_5678u32;
        let noisy_64: Vec<u8> = (0..(64usize * 64 * 3))
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state & 0xFF) as u8
            })
            .collect();
        let mut p_64_cap = CodecParams::for_strip(compression::JPEG, 64, 64, 8, 3).unwrap();
        p_64_cap.photometric = Photometric::Rgb;
        // tables=102400 + scratch=5120 + est_out=9216 = 116736 <= 116800; growth past 9280 hits cap.
        p_64_cap.open_options.max_cumulated_mem_alloc = Some(116_800);
        assert_alloc_limit(c_noisy.encode_strip_or_tile(&p_64_cap, &noisy_64, &mut Vec::new()));

        // L1365: 12-bit raw YCbCr scratch_u16_res failure.
        let mut c12_raw = JpegCodec::new();
        c12_raw.tables_mode = 0;
        let mut p12_raw = CodecParams::for_strip(compression::JPEG, 8, 8, 12, 3).unwrap();
        p12_raw.photometric = Photometric::YCbCr;
        p12_raw.open_options.max_cumulated_mem_alloc = Some(100);
        assert_alloc_limit(c12_raw.encode_strip_or_tile(&p12_raw, &[0u8; 144], &mut Vec::new()));

        // L1423 (g1.resize fail), L1427 (out_guard fail), L962 (finish_guarded_output g.resize fail), L967 (finish_guarded_output ensure_capacity fail).
        let mut p_g1_raw = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_g1_raw.photometric = Photometric::YCbCr;
        let mcu16 = raw_mcu_buffer_len(16, 16, 2, 2).unwrap();
        // need_tables=true => ws_bytes=102400, est_out=4096.
        p_g1_raw.open_options.max_cumulated_mem_alloc = Some(103_000);
        assert_alloc_limit(c_nt.encode_strip_or_tile(
            &p_g1_raw,
            &vec![128u8; mcu16],
            &mut Vec::new(),
        ));
        // ws_bytes(102400) + est_out(4096) = 106496 fits, then out_guard.ensure_capacity(4096) at L1427 fails under 107_000.
        p_g1_raw.open_options.max_cumulated_mem_alloc = Some(107_000);
        assert_alloc_limit(c_nt.encode_strip_or_tile(
            &p_g1_raw,
            &vec![128u8; mcu16],
            &mut Vec::new(),
        ));

        // finish_guarded_output direct coverage for L962 & L967.
        let t_fg = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        }));
        let mut fg_out = Vec::new();
        let mut out_guard = OutputBudgetGuard::new(Arc::clone(&t_fg), false, &fg_out).unwrap();
        assert_alloc_limit(JpegCodec::finish_guarded_output(
            &t_fg,
            &mut out_guard,
            &mut fg_out,
            vec![1u8; 256],
        ));
        let t_fg2 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(150),
            ..OpenOptions::default()
        }));
        let mut fg_out2 = Vec::new();
        let mut out_guard2 = OutputBudgetGuard::new(Arc::clone(&t_fg2), false, &fg_out2).unwrap();
        let mut exact_vec = Vec::new();
        exact_vec.reserve_exact(100);
        exact_vec.resize(100, 1u8);
        assert_alloc_limit(JpegCodec::finish_guarded_output(
            &t_fg2,
            &mut out_guard2,
            &mut fg_out2,
            exact_vec,
        ));

        // ensure_encode_tables error branches (L435, L438) + encode_strip_or_tile L1217, L1220, L1225, L1249, L1274.
        let mut c_tbl = JpegCodec::new();
        let mut p_pal = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 1).unwrap();
        p_pal.photometric = Photometric::Palette;
        assert_codec_err(c_tbl.setup_encode(&p_pal));
        let mut p_tbl_cap = p_rgb.clone();
        p_tbl_cap.open_options.max_cumulated_mem_alloc = Some(100);
        assert_alloc_limit(c_tbl.encode_strip_or_tile(&p_tbl_cap, &rgb_16, &mut Vec::new()));

        c_tbl.tables_mode = 0;
        assert_codec_err(c_tbl.encode_strip_or_tile(&p_pal, &[0u8; 64], &mut Vec::new()));

        let mut p_bad_bps = CodecParams::for_strip(compression::JPEG, 8, 8, 1, 1).unwrap();
        p_bad_bps.photometric = Photometric::MinIsBlack;
        assert_codec_err(c_tbl.encode_strip_or_tile(&p_bad_bps, &[0u8; 16], &mut Vec::new()));
        assert!(
            c_tbl
                .encode_strip_or_tile(&p_rgb, &[0u8; 5], &mut Vec::new())
                .is_err()
        );

        let mut c_raw_err = JpegCodec::new();
        c_raw_err.tables_mode = 0;
        let mut p_ycbcr_err = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_ycbcr_err.photometric = Photometric::YCbCr;
        assert!(
            c_raw_err
                .encode_strip_or_tile(&p_ycbcr_err, &[], &mut Vec::new())
                .is_err()
        );

        // 8-bit encode_with_tables_workspace_u8_into Err (width > 65_535 -> L1346-1351).
        let p_too_wide8 = CodecParams::for_strip(compression::JPEG, 65_536, 1, 8, 1).unwrap();
        assert_codec_err(c_tbl.encode_strip_or_tile(
            &p_too_wide8,
            &vec![0u8; 65_536],
            &mut Vec::new(),
        ));

        // copy_u16_samples_out (L697, L705), read_u16_samples_into (L757), check_tracker_delta single fail (L885-886),
        // expected_u16_input_len (L1007, L1011), and reserve_encode_ws tracker-switch fails (L957, L962).
        assert!(
            JpegCodec::copy_u16_samples_out(&[1, 2], 16, 2, 1, ByteOrder::Big, &mut [0u8; 2])
                .is_err()
        );
        let mut out_be16 = [0u8; 4];
        assert_eq!(
            JpegCodec::copy_u16_samples_out(
                &[0x1234, 0x5678],
                16,
                2,
                1,
                ByteOrder::Big,
                &mut out_be16
            )
            .unwrap(),
            4
        );
        assert_eq!(out_be16, [0x12, 0x34, 0x56, 0x78]);
        let mut u16_be = Vec::new();
        JpegCodec::read_u16_samples_into(&out_be16, 2, 1, 16, ByteOrder::Big, &mut u16_be).unwrap();
        assert_eq!(u16_be, [0x1234, 0x5678]);

        let t_single = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(50),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(JpegCodec::check_tracker_delta(&t_single, &[100], 0));

        JpegCodec::expected_u16_input_len(6, 4, 2, 2, 12).unwrap();
        assert!(JpegCodec::expected_u16_input_len(5, 4, 2, 2, 16).is_err());

        let mut c_ws_sw = JpegCodec::new();
        let t_ws1 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        c_ws_sw.reserve_encode_ws(&t_ws1, 500, 500, 0).unwrap();
        let t_ws2 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(800),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(c_ws_sw.reserve_encode_ws(&t_ws2, 1000, 500, 0));
        assert_alloc_limit(c_ws_sw.reserve_encode_ws(&t_ws2, 500, 1000, 0));

        // --lib coverage of raw YCbCr 8/12/16-bit and 12/16-bit pixel encode paths (L1364..1474).
        let mut c_raw8 = JpegCodec::new();
        c_raw8.tables_mode = 0;
        let mut p_y8 = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
        p_y8.photometric = Photometric::YCbCr;
        let raw8 = vec![128u8; mcu16];
        assert!(
            c_raw8
                .encode_strip_or_tile(&p_y8, &[0u8; 10], &mut Vec::new())
                .is_err()
        );
        let mut out_raw8 = Vec::new();
        c_raw8
            .encode_strip_or_tile(&p_y8, &raw8, &mut out_raw8)
            .unwrap();
        let mut dec_raw8 = vec![0u8; mcu16];
        assert_eq!(
            c_raw8
                .decode_strip_or_tile(&p_y8, &out_raw8, &mut dec_raw8)
                .unwrap(),
            mcu16
        );

        let mut c_raw12 = JpegCodec::new();
        c_raw12.tables_mode = 0;
        let mut p_y12 = CodecParams::for_strip(compression::JPEG, 16, 16, 12, 3).unwrap();
        p_y12.photometric = Photometric::YCbCr;
        p_y12.open_options.max_cumulated_mem_alloc = Some(4 * 1024 * 1024);
        let raw12_len = (mcu16 * 12).div_ceil(8);
        let raw12_packed = vec![0x10u8; raw12_len];
        let mut out_raw12 = Vec::new();
        c_raw12
            .encode_strip_or_tile(&p_y12, &raw12_packed, &mut out_raw12)
            .unwrap();
        let mut dec_raw12 = vec![0u8; raw12_len];
        c_raw12
            .decode_strip_or_tile(&p_y12, &out_raw12, &mut dec_raw12)
            .unwrap();
        assert!(
            c_raw12
                .encode_strip_or_tile(&p_y12, &[0u8; 7], &mut Vec::new())
                .is_err()
        );

        // Raw YCbCr 8-bit & 12-bit errors via width > 65_535 -> encode_raw_mcu_u8/u16 Err.
        let mut p_y12_wide = CodecParams::for_strip(compression::JPEG, 65_536, 1, 12, 3).unwrap();
        p_y12_wide.photometric = Photometric::YCbCr;
        let mcu_wide = raw_mcu_buffer_len(65_536, 1, 2, 2).unwrap();
        let mut p_y8_wide = CodecParams::for_strip(compression::JPEG, 65_536, 1, 8, 3).unwrap();
        p_y8_wide.photometric = Photometric::YCbCr;
        assert_codec_err(c_raw8.encode_strip_or_tile(
            &p_y8_wide,
            &vec![128u8; mcu_wide],
            &mut Vec::new(),
        ));
        assert_codec_err(c_raw12.encode_strip_or_tile(
            &p_y12_wide,
            &vec![0x10u8; (mcu_wide * 12).div_ceil(8)],
            &mut Vec::new(),
        ));

        // 12-bit baseline & 16-bit lossless pixel encode (both packed & unpacked, capped & err -> L1399..1474).
        let mut c_pix12 = JpegCodec::new();
        c_pix12.tables_mode = 0;
        let mut p_12_pix = CodecParams::for_strip(compression::JPEG, 8, 8, 12, 1).unwrap();
        p_12_pix.photometric = Photometric::MinIsBlack;
        p_12_pix.open_options.max_cumulated_mem_alloc = Some(4 * 1024 * 1024);
        assert!(
            c_pix12
                .encode_strip_or_tile(&p_12_pix, &[0u8; 5], &mut Vec::new())
                .is_err()
        );
        let packed12_8x8 = vec![0x12u8; 8 * (8usize * 12).div_ceil(8)];
        let mut out_p12 = Vec::new();
        c_pix12
            .encode_strip_or_tile(&p_12_pix, &packed12_8x8, &mut out_p12)
            .unwrap();
        let mut dec_p12 = vec![0u8; packed12_8x8.len()];
        c_pix12
            .decode_strip_or_tile(&p_12_pix, &out_p12, &mut dec_p12)
            .unwrap();

        let mut c_pix16 = JpegCodec::new();
        c_pix16.tables_mode = 0;
        let mut p_16_pix = CodecParams::for_strip(compression::JPEG, 8, 8, 16, 1).unwrap();
        p_16_pix.photometric = Photometric::MinIsBlack;
        p_16_pix.open_options.max_cumulated_mem_alloc = Some(4 * 1024 * 1024);
        let mut out_p16 = Vec::new();
        c_pix16
            .encode_strip_or_tile(&p_16_pix, &[0x20u8; 128], &mut out_p16)
            .unwrap();
        let mut dec_p16 = vec![0u8; 128];
        c_pix16
            .decode_strip_or_tile(&p_16_pix, &out_p16, &mut dec_p16)
            .unwrap();

        let p_too_wide16 = CodecParams::for_strip(compression::JPEG, 65_536, 1, 16, 1).unwrap();
        assert_codec_err(c_pix16.encode_strip_or_tile(
            &p_too_wide16,
            &vec![0u8; 65_536 * 2],
            &mut Vec::new(),
        ));
    }
}
