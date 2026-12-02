// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! JPEG encoder supporting 8-bit/12-bit Baseline (`SOF0`), Extended Sequential (`SOF1`),
//! Progressive (`SOF2`), Lossless (`SOF3`), streaming MCU-row sequential encoding, raw planar/MCU
//! YCbCr, and abbreviated `JPEGTables`.
//!
//! All 8-bit lossy DCT paths uniformly use the 8-block integer AAN forward DCT (`AanQuantTable`,
//! automatically scaling reciprocals across Q=1..=100) for every block of an image including row
//! tails, edge blocks, and restart intervals, falling back uniformly to integer ISLOW DCT only
//! when custom quantization steps exceed `1024`.

use std::borrow::Cow;

use tiff_simd::jpeg_simd::{
    downsample_h2v1_box_row_with_level, downsample_h2v2_box_rows_with_level,
    jpeg_rgb_to_ycbcr_planar_with_level,
};
use tiff_simd::{SimdLevel, dispatch_fast_ctx_with_level};

use crate::color::{
    ColorSpace, Subsampling, cmyk_to_ycck_planes_8_unchecked, cmyk_to_ycck_planes_12_unchecked,
    downsample_plane_u16, rgb_to_ycbcr_planes_12_unchecked, unpack_raw_mcu_to_planes,
};
use crate::dct::{
    AanQuantTable, FastQuantTable, FastQuantZz, fdct_quantize_8bit_batch8,
    fdct_quantize_8bit_batch8_row, fdct_quantize_8bit_strided_with_level,
    fdct_quantize_12bit_with_level, fdct_quantize_islow_8bit_batch8,
    fdct_quantize_islow_8bit_batch8_row,
};
use crate::error::{JpegError, Result};
use crate::huffman::{
    BitWriteCache, BitWriter, HuffEncodeTable, nz_mask_64, nz_mask_thresh_64,
    optimize_huffman_table, push_bytes_bounded, refine_masks_64, reserve_out_bounded,
};
use crate::lossless::{
    count_lossless_freqs_u8_interleaved, encode_lossless_scan, write_lossless_u8_interleaved,
};
use crate::markers::{
    ComponentSpec, FrameHeader, MARKER_APP0, MARKER_APP14, MARKER_DRI, MARKER_EOI, MARKER_SOI,
    MARKER_SOS, QuantTable, ScanComponentSpec, ScanHeader, SofKind, Tables, TablesMode,
    write_dht_marker, write_dht_markers, write_dqt_markers, write_tables_stream,
};

/// JPEG compression mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingMode {
    /// `SOF0`: Baseline sequential DCT (8-bit only).
    Baseline,
    /// `SOF1`: Extended sequential DCT (8-bit or 12-bit).
    ExtendedSequential,
    /// `SOF2`: Progressive DCT with spectral selection and successive approximation (8-bit or 12-bit).
    Progressive,
    /// `SOF3`: Lossless sequential predictive coding (`2..=16`-bit).
    Lossless {
        /// Predictor selection value (`1..=7`).
        predictor: u8,
        /// Point transform right-shift (`0..precision`).
        point_transform: u8,
    },
}

impl EncodingMode {
    #[must_use]
    const fn sof_kind(self) -> SofKind {
        match self {
            Self::Baseline => SofKind::Baseline,
            Self::ExtendedSequential => SofKind::ExtendedSequential,
            Self::Progressive => SofKind::Progressive,
            Self::Lossless { .. } => SofKind::Lossless,
        }
    }
}

/// Configuration parameters for JPEG encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct EncodeConfig {
    /// Image width in pixels (`1..=65535`).
    pub width: u32,
    /// Image height in pixels (`1..=65535`).
    pub height: u32,
    /// Sample precision in bits (`8` or `12` for DCT; `2..=16` for Lossless).
    pub precision: u8,
    /// Input/output color space.
    pub color_space: ColorSpace,
    /// Chroma subsampling layout.
    pub subsampling: Subsampling,
    /// Coding mode (`Baseline`, `ExtendedSequential`, `Progressive`, or `Lossless`).
    pub mode: EncodingMode,
    /// Quality level (`1..=100`, default `75`, ignored in `Lossless` mode).
    pub quality: u8,
    /// Optimize Huffman tables via two-pass frequency counting when permitted.
    pub optimize_huffman: bool,
    /// Clamp 8-bit quantization table entries to `1..=255` (`true`, default).
    ///
    /// When `false`, allows 16-bit quantization steps (`> 255`) at low quality and automatically
    /// promotes `Baseline` frames to `ExtendedSequential` (`SOF1`) matching `libjpeg` `force_baseline = FALSE`.
    pub force_baseline: bool,
    /// Restart interval in MCUs (`0` disables `DRI`/`RSTn` markers).
    pub restart_interval: u16,
    /// Emit a JFIF `APP0` marker when appropriate (`Grayscale` or `YCbCr`).
    pub write_jfif: bool,
    /// Emit an Adobe `APP14` marker when encoding `Rgb`, `Cmyk`, or `Ycck`.
    pub write_adobe_app14: bool,
    /// Optional custom quantization tables (`0..=3`), overriding `quality` defaults.
    pub custom_quant_tables: Option<[Option<[u16; 64]>; 4]>,
    /// Optional hard cap (in bytes) on output buffer length/growth.
    pub max_output_bytes: Option<usize>,
}

impl EncodeConfig {
    /// Create a default 8-bit Baseline configuration for the given dimensions and color space.
    #[must_use]
    pub const fn new(width: u32, height: u32, color_space: ColorSpace) -> Self {
        let subsampling = match color_space {
            ColorSpace::YCbCr => Subsampling::S420,
            _ => Subsampling::S444,
        };
        Self {
            width,
            height,
            precision: 8,
            color_space,
            subsampling,
            mode: EncodingMode::Baseline,
            quality: 75,
            optimize_huffman: true,
            force_baseline: true,
            restart_interval: 0,
            write_jfif: true,
            write_adobe_app14: true,
            custom_quant_tables: None,
            max_output_bytes: None,
        }
    }

    /// Set encoding quality (`1..=100`).
    #[must_use]
    pub const fn with_quality(mut self, quality: u8) -> Self {
        self.quality = quality;
        self
    }

    /// Set sample precision in bits (`8`/`12` for DCT, `2..=16` for Lossless).
    #[must_use]
    pub const fn with_precision(mut self, precision: u8) -> Self {
        self.precision = precision;
        self
    }

    /// Set coding mode (`Baseline`, `ExtendedSequential`, `Progressive`, or `Lossless`).
    #[must_use]
    pub const fn with_mode(mut self, mode: EncodingMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set chroma subsampling layout.
    #[must_use]
    pub const fn with_subsampling(mut self, subsampling: Subsampling) -> Self {
        self.subsampling = subsampling;
        self
    }

    /// Set restart interval in MCUs (`0` disables `DRI`/`RSTn`).
    #[must_use]
    pub const fn with_restart_interval(mut self, restart_interval: u16) -> Self {
        self.restart_interval = restart_interval;
        self
    }

    /// Enable or disable two-pass Huffman optimization.
    #[must_use]
    pub const fn with_optimize_huffman(mut self, optimize: bool) -> Self {
        self.optimize_huffman = optimize;
        self
    }

    /// Configure `force_baseline` clamping on 8-bit quantization tables (`true` clamps to `<= 255`).
    #[must_use]
    pub const fn with_force_baseline(mut self, force_baseline: bool) -> Self {
        self.force_baseline = force_baseline;
        self
    }

    /// Set optional hard cap (in bytes) on compressed output buffer length/growth.
    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_output_bytes: Option<usize>) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    fn validate_and_build_frame(&self) -> Result<(FrameHeader, u8, u8)> {
        if self.width == 0 || self.width > 65535 || self.height == 0 || self.height > 65535 {
            return Err(JpegError::InvalidParameter(
                "JPEG dimensions must be in 1..=65535",
            ));
        }
        let num_comp = self.color_space.num_components();
        if num_comp == 0 || num_comp > 4 {
            return Err(JpegError::InvalidParameter("component count must be 1..=4"));
        }
        let is_lossless = matches!(self.mode, EncodingMode::Lossless { .. });
        match self.mode {
            EncodingMode::Baseline => {
                if self.precision != 8 {
                    return Err(JpegError::InvalidParameter(
                        "Baseline SOF0 only supports 8-bit precision",
                    ));
                }
            }
            EncodingMode::ExtendedSequential | EncodingMode::Progressive => {
                if self.precision != 8 && self.precision != 12 {
                    return Err(JpegError::InvalidParameter(
                        "DCT encoding only supports 8-bit or 12-bit precision",
                    ));
                }
            }
            EncodingMode::Lossless {
                predictor,
                point_transform,
            } => {
                if !(2..=16).contains(&self.precision) {
                    return Err(JpegError::InvalidParameter(
                        "Lossless SOF3 precision must be 2..=16 bits",
                    ));
                }
                if !(1..=7).contains(&predictor) {
                    return Err(JpegError::InvalidParameter(
                        "Lossless predictor must be 1..=7",
                    ));
                }
                if point_transform >= self.precision {
                    return Err(JpegError::InvalidParameter(
                        "Lossless point transform must be < precision",
                    ));
                }
                if matches!(self.color_space, ColorSpace::YCbCr | ColorSpace::Ycck) {
                    return Err(JpegError::InvalidParameter(
                        "Lossless SOF3 cannot apply lossy YCbCr/YCCK color conversion",
                    ));
                }
            }
        }

        let factors = self
            .subsampling
            .resolve_factors(self.color_space, num_comp, is_lossless)?;
        let max_h = factors.iter().map(|&(h, _)| h).max().unwrap_or(1);
        let max_v = factors.iter().map(|&(_, v)| v).max().unwrap_or(1);

        if is_lossless && self.restart_interval != 0 {
            let mcu_cols = if num_comp == 1 {
                self.width as usize
            } else {
                (self.width as usize).div_ceil(usize::from(max_h))
            };
            if !usize::from(self.restart_interval).is_multiple_of(mcu_cols) {
                return Err(JpegError::InvalidParameter(
                    "Lossless SOF3 restart interval must be 0 or a multiple of MCUs per row",
                ));
            }
        }

        let mut components = Vec::with_capacity(num_comp);
        for (i, &(h, v)) in factors.iter().enumerate() {
            let id = match self.color_space {
                ColorSpace::Rgb => [b'R', b'G', b'B'][i],
                _ => (i + 1) as u8,
            };
            let q_no = match (self.color_space, i) {
                (ColorSpace::YCbCr | ColorSpace::Ycck, 1 | 2) => 1,
                _ => 0,
            };
            components.push(ComponentSpec {
                id,
                h_samp: h,
                v_samp: v,
                quant_tbl_no: if is_lossless { 0 } else { q_no },
            });
        }

        Ok((
            FrameHeader {
                kind: self.mode.sof_kind(),
                precision: self.precision,
                height: self.height as u16,
                width: self.width as u16,
                components,
            },
            max_h,
            max_v,
        ))
    }

    fn build_base_tables(&self, override_tables: Option<&Tables>) -> Result<Tables> {
        let mut tables = if matches!(self.mode, EncodingMode::Lossless { .. }) {
            Tables::standard_lossless()
        } else if self.precision <= 8 {
            Tables::standard_8bit_with_baseline(self.quality, self.force_baseline)
        } else {
            Tables::standard_12bit(self.quality)
        };
        if let Some(custom_q) = &self.custom_quant_tables {
            for (slot, maybe_vals) in custom_q.iter().enumerate() {
                if let Some(vals) = maybe_vals {
                    if vals.contains(&0) {
                        return Err(JpegError::InvalidDqt("quantization table cannot contain 0"));
                    }
                    tables.quant[slot] = Some(QuantTable { values: *vals });
                }
            }
        }
        if matches!(
            self.color_space,
            ColorSpace::Grayscale | ColorSpace::Rgb | ColorSpace::Cmyk
        ) && self.color_space == ColorSpace::Grayscale
        {
            tables.quant[1] = None;
            tables.dc_huff[1] = None;
            tables.ac_huff[1] = None;
        }
        if self.restart_interval > 0 {
            tables.restart_interval = Some(self.restart_interval);
        }
        if let Some(ext) = override_tables {
            tables.merge_from(ext);
        }
        for q in tables.quant.iter().flatten() {
            if q.values.contains(&0) {
                return Err(JpegError::InvalidDqt("quantization table cannot contain 0"));
            }
        }
        for spec in tables.dc_huff.iter().chain(tables.ac_huff.iter()).flatten() {
            spec.validate()?;
        }
        Ok(tables)
    }
}

/// Promote `Baseline` (`SOF0`) to `ExtendedSequential` (`SOF1`) if `!force_baseline` yields
/// 16-bit quantization steps (`Pq = 1`, invalid in `SOF0`).
fn finalize_frame_kind(frame: &mut FrameHeader, tables: &Tables, force_baseline: bool) {
    if matches!(frame.kind, SofKind::Baseline) && !force_baseline {
        let needs_16 = frame.components.iter().any(|c| {
            tables.quant[usize::from(c.quant_tbl_no)]
                .as_ref()
                .is_some_and(QuantTable::needs_16bit)
        });
        if needs_16 {
            frame.kind = SofKind::ExtendedSequential;
        }
    }
}

fn validate_u8_sample_range(samples: &[u8], precision: u8) -> Result<()> {
    if precision < 8 {
        let max_val = (1u8 << precision) - 1;
        if samples.iter().any(|&s| s > max_val) {
            return Err(JpegError::InvalidParameter(
                "input sample exceeds configured bit precision",
            ));
        }
    }
    Ok(())
}

fn validate_u16_sample_range(samples: &[u16], precision: u8) -> Result<()> {
    if precision < 16 {
        let max_val = (1u16 << precision) - 1;
        if samples.iter().any(|&s| s > max_val) {
            return Err(JpegError::InvalidParameter(
                "input sample exceeds configured bit precision",
            ));
        }
    }
    Ok(())
}

/// Emit an abbreviated tables-only stream (`SOI` + selected `DQT`/`DHT` + `EOI`)
/// suitable for `TIFFTAG_JPEGTABLES`.
pub fn encode_tables_only(config: &EncodeConfig, mode: TablesMode) -> Result<Vec<u8>> {
    let _ = config.validate_and_build_frame()?;
    let tables = config.build_base_tables(None)?;
    write_tables_stream(&tables, mode)
}

struct PreparedEncodeTables {
    quality: u8,
    precision: u8,
    force_baseline: bool,
    color_space: ColorSpace,
    restart_interval: u16,
    custom_quant_tables: Option<[Option<[u16; 64]>; 4]>,
    ext_tables: Option<Tables>,
    tables: Tables,
    fast_quants: [Option<FastQuantTable>; 4],
    fast_zz_quants: [Option<FastQuantZz>; 4],
    aan_quants: [Option<AanQuantTable>; 4],
    dc_enc: [Option<HuffEncodeTable>; 4],
    ac_enc: [Option<HuffEncodeTable>; 4],
}

#[inline]
fn tables_opt_eq(a: Option<&Tables>, b: Option<&Tables>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ta), Some(tb)) => {
            ta.restart_interval == tb.restart_interval
                && (0..4).all(|i| {
                    ta.quant[i].as_ref().map(|q| &q.values)
                        == tb.quant[i].as_ref().map(|q| &q.values)
                        && ta.dc_huff[i]
                            .as_ref()
                            .map(|h| (h.bits, h.values.as_slice()))
                            == tb.dc_huff[i]
                                .as_ref()
                                .map(|h| (h.bits, h.values.as_slice()))
                        && ta.ac_huff[i]
                            .as_ref()
                            .map(|h| (h.bits, h.values.as_slice()))
                            == tb.ac_huff[i]
                                .as_ref()
                                .map(|h| (h.bits, h.values.as_slice()))
                })
        }
        _ => false,
    }
}

impl PreparedEncodeTables {
    fn matches(&self, config: &EncodeConfig, external_tables: Option<&Tables>) -> bool {
        self.quality == config.quality
            && self.precision == config.precision
            && self.force_baseline == config.force_baseline
            && self.color_space == config.color_space
            && self.restart_interval == config.restart_interval
            && self.custom_quant_tables == config.custom_quant_tables
            && tables_opt_eq(external_tables, self.ext_tables.as_ref())
    }

    #[allow(clippy::large_stack_arrays)]
    fn build(config: &EncodeConfig, external_tables: Option<&Tables>) -> Result<Box<Self>> {
        let tables = config.build_base_tables(external_tables)?;
        let fast_quants = build_fast_quants(&tables);
        let fast_zz_quants = build_fast_zz_quants(&tables);
        let aan_quants = build_aan_quants(&tables);
        let mut dc_enc: [Option<HuffEncodeTable>; 4] = [None, None, None, None];
        let mut ac_enc: [Option<HuffEncodeTable>; 4] = [None, None, None, None];
        for i in 0..4 {
            if let Some(ref spec) = tables.dc_huff[i] {
                dc_enc[i] = Some(HuffEncodeTable::from_spec(spec)?);
            }
            if let Some(ref spec) = tables.ac_huff[i] {
                ac_enc[i] = Some(HuffEncodeTable::from_spec(spec)?);
            }
        }
        Ok(Box::new(Self {
            quality: config.quality,
            precision: config.precision,
            force_baseline: config.force_baseline,
            color_space: config.color_space,
            restart_interval: config.restart_interval,
            custom_quant_tables: config.custom_quant_tables,
            ext_tables: external_tables.cloned(),
            tables,
            fast_quants,
            fast_zz_quants,
            aan_quants,
            dc_enc,
            ac_enc,
        }))
    }
}

/// Reusable scratch buffers and cached DCT/Huffman tables across multi-strip JPEG encodes.
#[derive(Default)]
pub struct EncodeWorkspace {
    strips: [Vec<u8>; 4],
    tmp_a: Vec<u8>,
    tmp_b: Vec<u8>,
    tmp_c: Vec<u8>,
    tmp_d: Vec<u8>,
    tmp_rgb: Vec<u8>,
    prepared: Option<Box<PreparedEncodeTables>>,
}

impl EncodeWorkspace {
    /// Creates an empty reusable encode workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strips: [const { Vec::new() }; 4],
            tmp_a: Vec::new(),
            tmp_b: Vec::new(),
            tmp_c: Vec::new(),
            tmp_d: Vec::new(),
            tmp_rgb: Vec::new(),
            prepared: None,
        }
    }

    /// Drops cached tables (called when encode quality or `JPEGTables` changes).
    pub fn reset_tables(&mut self) {
        self.prepared = None;
    }

    /// Clears scratch buffers and drops cached tables while releasing memory.
    pub fn clear(&mut self) {
        self.reset_tables();
        for s in &mut self.strips {
            s.clear();
            s.shrink_to_fit();
        }
        for b in [
            &mut self.tmp_a,
            &mut self.tmp_b,
            &mut self.tmp_c,
            &mut self.tmp_d,
            &mut self.tmp_rgb,
        ] {
            b.clear();
            b.shrink_to_fit();
        }
    }

    fn ensure_prepared(
        &mut self,
        config: &EncodeConfig,
        external_tables: Option<&Tables>,
    ) -> Result<&PreparedEncodeTables> {
        if self
            .prepared
            .as_ref()
            .is_none_or(|p| !p.matches(config, external_tables))
        {
            self.prepared = Some(PreparedEncodeTables::build(config, external_tables)?);
        }
        Ok(self.prepared.as_ref().expect("prepared tables populated"))
    }
}

#[inline]
fn resize_zero(buf: &mut Vec<u8>, len: usize) {
    buf.clear();
    buf.resize(len, 0);
}

/// Encode 8-bit interleaved pixel data (`Grayscale`, `RGB`, `YCbCr`, `CMYK`, `YCCK`, or `Unknown`).
pub fn encode_u8(pixels: &[u8], config: &EncodeConfig) -> Result<Vec<u8>> {
    encode_with_tables_u8(pixels, config, None, TablesMode::BOTH)
}

/// Encode 8-bit interleaved pixel data with optional external [`Tables`] and explicit
/// `emit_tables` mask controlling whether `DQT`/`DHT` are written into the stream.
pub fn encode_with_tables_u8(
    pixels: &[u8],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    let mut ws = EncodeWorkspace::new();
    let mut out = Vec::new();
    encode_with_tables_workspace_u8_into(
        pixels,
        config,
        external_tables,
        emit_tables,
        &mut ws,
        &mut out,
    )?;
    Ok(out)
}

/// Encode 8-bit interleaved pixel data using reusable [`EncodeWorkspace`] state,
/// appending the resulting JPEG bitstream directly into `out`.
pub fn encode_with_tables_workspace_u8_into(
    pixels: &[u8],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
    ws: &mut EncodeWorkspace,
    out: &mut Vec<u8>,
) -> Result<()> {
    if config.precision > 8 {
        return Err(JpegError::InvalidParameter(
            "encode_u8 requires precision <= 8",
        ));
    }
    let (mut frame, max_h, max_v) = config.validate_and_build_frame()?;
    let w = config.width as usize;
    let h = config.height as usize;
    let nc = frame.components.len();
    let expected = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(nc))
        .ok_or(JpegError::LimitExceeded("pixel count overflow"))?;
    if pixels.len() != expected {
        return Err(JpegError::BufferSizeMismatch {
            expected,
            actual: pixels.len(),
        });
    }
    validate_u8_sample_range(pixels, config.precision)?;

    // Fast path for sequential 8-bit DCT encoding (streams RGB->YCbCr + downsample + FDCT in L1 strips!).
    let EncodingMode::Lossless {
        predictor,
        point_transform,
    } = config.mode
    else {
        let _ = ws.ensure_prepared(config, external_tables)?;
        let tables_ref = &ws.prepared.as_ref().unwrap().tables;
        finalize_frame_kind(&mut frame, tables_ref, config.force_baseline);
        return encode_interleaved_dct_u8_streaming_ws(
            pixels,
            w,
            h,
            max_h,
            max_v,
            config,
            &frame,
            emit_tables,
            ws,
            out,
        );
    };

    let max_out_len = config.max_output_bytes.unwrap_or(usize::MAX);
    if config.precision == 8
        && point_transform == 0
        && config.restart_interval == 0
        && max_h == 1
        && max_v == 1
        && (nc == 1 || nc == 3)
    {
        encode_lossless_u8_interleaved_stream(
            pixels,
            w,
            h,
            nc,
            config,
            &frame,
            external_tables,
            emit_tables,
            predictor,
            false,
            out,
            max_out_len,
        )
    } else {
        let u16_planes: Vec<Vec<u16>> = if nc == 1 {
            vec![pixels.iter().map(|&b| u16::from(b)).collect()]
        } else {
            let mut planes = vec![vec![0u16; w * h]; nc];
            for (px_idx, chunk) in pixels.chunks_exact(nc).enumerate() {
                for c in 0..nc {
                    planes[c][px_idx] = u16::from(chunk[c]);
                }
            }
            planes
        };
        let mut downsampled = Vec::with_capacity(nc);
        let mut dims = Vec::with_capacity(nc);
        for (idx, comp) in frame.components.iter().enumerate() {
            let (p, cw, ch) = downsample_plane_u16(
                &u16_planes[idx],
                w,
                h,
                comp.h_samp,
                comp.v_samp,
                max_h,
                max_v,
            )?;
            downsampled.push(p);
            dims.push((cw, ch));
        }
        encode_lossless_internal(
            &downsampled,
            &dims,
            config,
            &frame,
            external_tables,
            emit_tables,
            predictor,
            point_transform,
            false,
            out,
            max_out_len,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_lossless_u8_interleaved_stream(
    pixels: &[u8],
    w: usize,
    h: usize,
    nc: usize,
    config: &EncodeConfig,
    frame: &FrameHeader,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
    predictor: u8,
    is_raw: bool,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let mut tables = config.build_base_tables(external_tables)?;
    let scan_comps: Vec<ScanComponentSpec> = (0..frame.components.len())
        .map(|i| ScanComponentSpec {
            comp_idx: i,
            dc_tbl_no: if i == 0 { 0 } else { 1.min(i as u8) },
            ac_tbl_no: 0,
        })
        .collect();
    let scan = ScanHeader {
        components: scan_comps,
        ss: predictor,
        se: 0,
        ah: 0,
        al: 0,
    };

    if emit_tables.huff && config.optimize_huffman {
        let mut freqs = [[0u64; 257]; 2];
        count_lossless_freqs_u8_interleaved(pixels, w, h, nc, predictor, &mut freqs);
        tables.dc_huff[0] = Some(optimize_huffman_table(&freqs[0]));
        if nc > 1 {
            tables.dc_huff[1] = Some(optimize_huffman_table(&freqs[1]));
        } else {
            tables.dc_huff[1] = None;
        }
        tables.ac_huff = [None, None, None, None];
    } else {
        tables.ac_huff = [None, None, None, None];
    }

    let dc0 = HuffEncodeTable::from_spec(
        tables.dc_huff[0]
            .as_ref()
            .expect("base lossless Huffman table"),
    )?;
    let dc1 = if nc > 1 {
        HuffEncodeTable::from_spec(
            tables.dc_huff[1]
                .as_ref()
                .expect("base lossless chroma Huffman table"),
        )?
    } else {
        dc0.clone()
    };

    let init_est = (w * h * nc / 2 + 1024).min(max_out_len.saturating_sub(out.len()));
    reserve_out_bounded(out, init_est, max_out_len)?;
    let hdr_len = header_preamble_len(
        config,
        frame,
        &tables,
        TablesMode {
            quant: false,
            huff: emit_tables.huff,
        },
        is_raw,
        scan.components.len(),
    );
    reserve_out_bounded(out, hdr_len, max_out_len)?;
    write_header_preamble(out, config, frame, is_raw);
    if emit_tables.huff {
        write_dht_markers(out, &tables);
    }
    write_sof_marker(out, frame);
    write_sos_marker(out, frame, &scan);

    write_lossless_u8_interleaved(pixels, w, h, nc, predictor, &dc0, &dc1, out, max_out_len)?;
    push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len)
}

/// Encode 12-bit DCT or `2..=16`-bit Lossless (or <=8-bit) interleaved pixel data.
pub fn encode_u16(pixels: &[u16], config: &EncodeConfig) -> Result<Vec<u8>> {
    encode_with_tables_u16(pixels, config, None, TablesMode::BOTH)
}

/// Encode 12-bit DCT or `2..=16`-bit Lossless (or <=8-bit) interleaved pixel data with external [`Tables`].
pub fn encode_with_tables_u16(
    pixels: &[u16],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    let (mut frame, max_h, max_v) = config.validate_and_build_frame()?;
    let w = config.width as usize;
    let h = config.height as usize;
    let nc = frame.components.len();
    let expected = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(nc))
        .ok_or(JpegError::LimitExceeded("pixel count overflow"))?;
    if pixels.len() != expected {
        return Err(JpegError::BufferSizeMismatch {
            expected,
            actual: pixels.len(),
        });
    }
    validate_u16_sample_range(pixels, config.precision)?;

    if config.precision <= 8 && !matches!(config.mode, EncodingMode::Lossless { .. }) {
        let u8_pixels: Vec<u8> = pixels.iter().map(|&s| s as u8).collect();
        return encode_with_tables_u8(&u8_pixels, config, external_tables, emit_tables);
    }

    let full_planes =
        interleaved_to_full_planes_u16(pixels, w, h, config.color_space, nc, config.precision);
    let mut downsampled = Vec::with_capacity(nc);
    let mut dims = Vec::with_capacity(nc);
    for (idx, comp) in frame.components.iter().enumerate() {
        let (p, cw, ch) = downsample_plane_u16(
            &full_planes[idx],
            w,
            h,
            comp.h_samp,
            comp.v_samp,
            max_h,
            max_v,
        )?;
        downsampled.push(p);
        dims.push((cw, ch));
    }

    encode_planes_internal_u16(
        &downsampled,
        &dims,
        config,
        &mut frame,
        external_tables,
        emit_tables,
        false,
    )
}

/// Encode raw downsampled 8-bit component planes (e.g., `Y`, `Cb`, `Cr` planes).
pub fn encode_raw_planar_u8(
    planes: &[&[u8]],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    if config.precision > 8 {
        return Err(JpegError::InvalidParameter(
            "encode_raw_planar_u8 requires precision <= 8",
        ));
    }
    let (mut frame, max_h, max_v) = config.validate_and_build_frame()?;
    if planes.len() != frame.components.len() {
        return Err(JpegError::InvalidParameter("plane count mismatch"));
    }
    let w = config.width as usize;
    let h = config.height as usize;
    let mut borrowed = Vec::with_capacity(planes.len());
    let mut dims = Vec::with_capacity(planes.len());
    for (plane, comp) in planes.iter().zip(frame.components.iter()) {
        let cw = (w * usize::from(comp.h_samp)).div_ceil(usize::from(max_h));
        let ch = (h * usize::from(comp.v_samp)).div_ceil(usize::from(max_v));
        if plane.len() != cw * ch {
            return Err(JpegError::BufferSizeMismatch {
                expected: cw * ch,
                actual: plane.len(),
            });
        }
        validate_u8_sample_range(plane, config.precision)?;
        borrowed.push(Cow::Borrowed(*plane));
        dims.push((cw, ch));
    }
    encode_planes_internal_u8(
        &borrowed,
        &dims,
        config,
        &mut frame,
        external_tables,
        emit_tables,
        true,
    )
}

/// Encode raw downsampled `<= 8`, `12`, or `2..=16`-bit component planes.
pub fn encode_raw_planar_u16(
    planes: &[&[u16]],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    let (mut frame, max_h, max_v) = config.validate_and_build_frame()?;
    if planes.len() != frame.components.len() {
        return Err(JpegError::InvalidParameter("plane count mismatch"));
    }
    let w = config.width as usize;
    let h = config.height as usize;
    let mut borrowed = Vec::with_capacity(planes.len());
    let mut dims = Vec::with_capacity(planes.len());
    for (plane, comp) in planes.iter().zip(frame.components.iter()) {
        let cw = (w * usize::from(comp.h_samp)).div_ceil(usize::from(max_h));
        let ch = (h * usize::from(comp.v_samp)).div_ceil(usize::from(max_v));
        if plane.len() != cw * ch {
            return Err(JpegError::BufferSizeMismatch {
                expected: cw * ch,
                actual: plane.len(),
            });
        }
        validate_u16_sample_range(plane, config.precision)?;
        borrowed.push(Cow::Borrowed(*plane));
        dims.push((cw, ch));
    }
    if config.precision <= 8 && !matches!(config.mode, EncodingMode::Lossless { .. }) {
        let u8_planes: Vec<Vec<u8>> = borrowed
            .iter()
            .map(|p| p.iter().map(|&s| s as u8).collect())
            .collect();
        let u8_refs: Vec<&[u8]> = u8_planes.iter().map(Vec::as_slice).collect();
        return encode_raw_planar_u8(&u8_refs, config, external_tables, emit_tables);
    }
    encode_planes_internal_u16(
        &borrowed,
        &dims,
        config,
        &mut frame,
        external_tables,
        emit_tables,
        true,
    )
}

/// Encode TIFF 6.0 §21 interleaved 8-bit YCbCr MCU buffer (`[H*V Y, Cb, Cr]`).
pub fn encode_raw_mcu_u8(
    mcu_data: &[u8],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    if config.color_space != ColorSpace::YCbCr {
        return Err(JpegError::InvalidParameter(
            "encode_raw_mcu_u8 requires ColorSpace::YCbCr",
        ));
    }
    let (frame, _, _) = config.validate_and_build_frame()?;
    validate_u8_sample_range(mcu_data, config.precision)?;
    let h_s = frame.components[0].h_samp;
    let v_s = frame.components[0].v_samp;
    let [y, cb, cr] = unpack_raw_mcu_to_planes(
        mcu_data,
        config.width as usize,
        config.height as usize,
        h_s,
        v_s,
    )?;
    encode_raw_planar_u8(&[&y, &cb, &cr], config, external_tables, emit_tables)
}

/// Encode TIFF 6.0 §21 interleaved `<= 8` or 12/16-bit YCbCr MCU buffer (`[H*V Y, Cb, Cr]`).
pub fn encode_raw_mcu_u16(
    mcu_data: &[u16],
    config: &EncodeConfig,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
) -> Result<Vec<u8>> {
    if config.color_space != ColorSpace::YCbCr {
        return Err(JpegError::InvalidParameter(
            "encode_raw_mcu_u16 requires ColorSpace::YCbCr",
        ));
    }
    let (frame, _, _) = config.validate_and_build_frame()?;
    validate_u16_sample_range(mcu_data, config.precision)?;
    let h_s = frame.components[0].h_samp;
    let v_s = frame.components[0].v_samp;
    if config.precision <= 8 {
        let u8_mcu: Vec<u8> = mcu_data.iter().map(|&s| s as u8).collect();
        return encode_raw_mcu_u8(&u8_mcu, config, external_tables, emit_tables);
    }
    let [y, cb, cr] = unpack_raw_mcu_to_planes(
        mcu_data,
        config.width as usize,
        config.height as usize,
        h_s,
        v_s,
    )?;
    encode_raw_planar_u16(&[&y, &cb, &cr], config, external_tables, emit_tables)
}

fn interleaved_to_full_planes_u16(
    pixels: &[u16],
    w: usize,
    h: usize,
    cs: ColorSpace,
    nc: usize,
    precision: u8,
) -> Vec<Vec<u16>> {
    let n_px = w * h;
    match cs {
        ColorSpace::Grayscale => vec![pixels.to_vec()],
        ColorSpace::YCbCr if precision == 12 => {
            let mut y = vec![0u16; n_px];
            let mut cb = vec![0u16; n_px];
            let mut cr = vec![0u16; n_px];
            rgb_to_ycbcr_planes_12_unchecked(pixels, &mut y, &mut cb, &mut cr);
            vec![y, cb, cr]
        }
        ColorSpace::Ycck if precision == 12 => {
            let mut y = vec![0u16; n_px];
            let mut cb = vec![0u16; n_px];
            let mut cr = vec![0u16; n_px];
            let mut k = vec![0u16; n_px];
            cmyk_to_ycck_planes_12_unchecked(pixels, &mut y, &mut cb, &mut cr, &mut k);
            vec![y, cb, cr, k]
        }
        _ => {
            let mut planes = vec![vec![0u16; n_px]; nc];
            for (px_idx, chunk) in pixels.chunks_exact(nc).enumerate() {
                for c in 0..nc {
                    planes[c][px_idx] = chunk[c];
                }
            }
            planes
        }
    }
}

#[inline]
fn build_fast_quants(tables: &Tables) -> [Option<FastQuantTable>; 4] {
    core::array::from_fn(|i| {
        tables.quant[i]
            .as_ref()
            .map(|q| FastQuantTable::new(&q.values))
    })
}

#[inline]
fn build_fast_zz_quants(tables: &Tables) -> [Option<FastQuantZz>; 4] {
    core::array::from_fn(|i| {
        tables.quant[i]
            .as_ref()
            .map(|q| FastQuantZz::from_fast(&FastQuantTable::new(&q.values)))
    })
}

#[inline]
fn build_aan_quants(tables: &Tables) -> [Option<AanQuantTable>; 4] {
    core::array::from_fn(|i| {
        tables.quant[i]
            .as_ref()
            .and_then(|q| AanQuantTable::new(&q.values))
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn batch8_row_quant(
    samples: &[u8],
    stride: usize,
    aan: Option<&AanQuantTable>,
    fqt_simd: &FastQuantTable,
    fqt: &FastQuantZz,
    out_row: &mut [[i16; 8]; 64],
    nz_masks: &mut [u64; 8],
    level: SimdLevel,
) {
    if let Some(a) = aan {
        fdct_quantize_8bit_batch8_row(samples, stride, a, out_row, nz_masks);
    } else {
        fdct_quantize_islow_8bit_batch8_row(
            samples, stride, fqt_simd, fqt, out_row, nz_masks, level,
        );
    }
}

#[inline]
fn batch8_zz_quant(
    samples: &[u8],
    stride: usize,
    aan: Option<&AanQuantTable>,
    fqt: &FastQuantZz,
    out_zz: &mut [[i16; 64]],
) {
    if let Some(a) = aan {
        fdct_quantize_8bit_batch8(samples, stride, a, out_zz);
    } else {
        fdct_quantize_islow_8bit_batch8(samples, stride, fqt, out_zz);
    }
}

#[inline]
fn load_plane_batch_u8<'a>(
    plane: &'a [u8],
    cw: usize,
    ch: usize,
    by: usize,
    bx: usize,
    blocks: usize,
    edge: &'a mut [u8; 8 * 64],
) -> (&'a [u8], usize) {
    if (by + 1) * 8 <= ch && (bx + 8) * 8 <= cw {
        (&plane[by * 8 * cw + bx * 8..], cw)
    } else {
        let py_base = by * 8;
        let px_base = bx * 8;
        let n_cols = (blocks * 8).min(cw.saturating_sub(px_base));
        for py in 0..8 {
            let sy = (py_base + py).min(ch - 1);
            let dst = &mut edge[py * 64..py * 64 + 64];
            if n_cols == 0 {
                debug_assert!(cw > 0);
                let fill = plane[sy * cw + cw - 1];
                dst.fill(fill);
            } else {
                dst[..n_cols]
                    .copy_from_slice(&plane[sy * cw + px_base..sy * cw + px_base + n_cols]);
                let last = dst[n_cols - 1];
                dst[n_cols..].fill(last);
            }
        }
        (edge.as_slice(), 64)
    }
}

#[inline]
fn write_dct_block_cached(
    writer: &mut BitWriter<'_>,
    c: &mut BitWriteCache,
    block: &[i16; 64],
    prev_dc: &mut i32,
    dc_tbl: &HuffEncodeTable,
    ac_tbl: &HuffEncodeTable,
) -> Result<()> {
    writer.write_dct_block_cached(c, block, prev_dc, dc_tbl, ac_tbl)
}

#[inline]
fn count_dct_block_freqs(
    block: &[i16; 64],
    prev_dc: &mut i32,
    dc_f: &mut [u64; 257],
    ac_f: &mut [u64; 257],
) {
    let dc = i32::from(block[0]);
    let diff = dc - *prev_dc;
    *prev_dc = dc;
    let (cat, _) = BitWriter::cat_extra_dct_fast(diff);
    dc_f[usize::from(cat)] += 1;

    let mut mask = nz_mask_64(block) & !1u64;
    if mask == 0 {
        ac_f[0x00] += 1;
        return;
    }

    let mut prev_k = 1u32;
    let has_eob = (mask & (1u64 << 63)) == 0;
    while mask != 0 {
        let k = mask.trailing_zeros();
        let mut r = k - prev_k;
        prev_k = k + 1;
        mask &= mask - 1;
        while r >= 16 {
            ac_f[0xF0] += 1;
            r -= 16;
        }
        let (ac_cat, _) = BitWriter::cat_extra_dct_fast(i32::from(block[k as usize]));
        ac_f[((r as usize) << 4) | usize::from(ac_cat)] += 1;
    }
    if has_eob {
        ac_f[0x00] += 1;
    }
}

/// Fill padded component strip buffers for one MCU row `my` directly from interleaved 8-bit `pixels`.
#[allow(clippy::too_many_arguments)]
fn fill_interleaved_mcu_strips_u8(
    pixels: &[u8],
    w: usize,
    h: usize,
    my: usize,
    max_h: usize,
    max_v: usize,
    frame: &FrameHeader,
    strips: &mut [Vec<u8>],
    strip_w: &[usize],
    strip_h: &[usize],
    color_space: ColorSpace,
    tmp_a: &mut [u8],
    tmp_b: &mut [u8],
    tmp_c: &mut [u8],
    tmp_d: &mut [u8],
    tmp_rgb: &mut Vec<u8>,
    level: SimdLevel,
) {
    let nc = frame.components.len();
    let y_start = my * max_v * 8;
    let valid_rows = (h - y_start).min(max_v * 8);

    match color_space {
        ColorSpace::YCbCr
            if nc == 3
                && frame.components[1].h_samp == 1
                && frame.components[1].v_samp == 1
                && frame.components[2].h_samp == 1
                && frame.components[2].v_samp == 1
                && (frame.components[0].h_samp, frame.components[0].v_samp) == (2, 2) =>
        {
            // Fast 4:2:0 YCbCr: pair rows directly in L1 scratch and box-downsample!
            let y_sw = strip_w[0];
            let cb_sw = strip_w[1];
            let cr_sw = strip_w[2];
            let cw = w.div_ceil(2);
            let c_valid_rows = valid_rows.div_ceil(2);
            let pairs = valid_rows.div_ceil(2);

            let (y_s_sl, rest) = strips.split_at_mut(1);
            let (cb_s_sl, cr_s_sl) = rest.split_at_mut(1);
            let y_strip = &mut y_s_sl[0];
            let cb_strip = &mut cb_s_sl[0];
            let cr_strip = &mut cr_s_sl[0];

            for p in 0..pairs {
                let r0 = p * 2;
                let r1 = (p * 2 + 1).min(valid_rows - 1);
                let y0 = y_start + r0;
                let y1 = y_start + r1;

                jpeg_rgb_to_ycbcr_planar_with_level(
                    &pixels[y0 * w * 3..(y0 + 1) * w * 3],
                    &mut y_strip[r0 * y_sw..r0 * y_sw + w],
                    &mut tmp_a[..w],
                    &mut tmp_b[..w],
                    level,
                );
                if y_sw > w {
                    let edge = y_strip[r0 * y_sw + w - 1];
                    y_strip[r0 * y_sw + w..(r0 + 1) * y_sw].fill(edge);
                }
                if r1 == r0 {
                    downsample_h2v2_box_rows_with_level(
                        &tmp_a[..w],
                        &tmp_a[..w],
                        &mut cb_strip[p * cb_sw..p * cb_sw + cw],
                        level,
                    );
                    downsample_h2v2_box_rows_with_level(
                        &tmp_b[..w],
                        &tmp_b[..w],
                        &mut cr_strip[p * cr_sw..p * cr_sw + cw],
                        level,
                    );
                } else {
                    jpeg_rgb_to_ycbcr_planar_with_level(
                        &pixels[y1 * w * 3..(y1 + 1) * w * 3],
                        &mut y_strip[r1 * y_sw..r1 * y_sw + w],
                        &mut tmp_c[..w],
                        &mut tmp_d[..w],
                        level,
                    );
                    if y_sw > w {
                        let edge = y_strip[r1 * y_sw + w - 1];
                        y_strip[r1 * y_sw + w..(r1 + 1) * y_sw].fill(edge);
                    }
                    downsample_h2v2_box_rows_with_level(
                        &tmp_a[..w],
                        &tmp_c[..w],
                        &mut cb_strip[p * cb_sw..p * cb_sw + cw],
                        level,
                    );
                    downsample_h2v2_box_rows_with_level(
                        &tmp_b[..w],
                        &tmp_d[..w],
                        &mut cr_strip[p * cr_sw..p * cr_sw + cw],
                        level,
                    );
                }
                if cb_sw > cw {
                    let cb_edge = cb_strip[p * cb_sw + cw - 1];
                    cb_strip[p * cb_sw + cw..(p + 1) * cb_sw].fill(cb_edge);
                    let cr_edge = cr_strip[p * cr_sw + cw - 1];
                    cr_strip[p * cr_sw + cw..(p + 1) * cr_sw].fill(cr_edge);
                }
            }
            if valid_rows < strip_h[0] {
                let last_off = (valid_rows - 1) * y_sw;
                for r in valid_rows..strip_h[0] {
                    y_strip.copy_within(last_off..last_off + y_sw, r * y_sw);
                }
            }
            if c_valid_rows < strip_h[1] {
                let last_off = (c_valid_rows - 1) * cb_sw;
                for r in c_valid_rows..strip_h[1] {
                    cb_strip.copy_within(last_off..last_off + cb_sw, r * cb_sw);
                    cr_strip.copy_within(last_off..last_off + cr_sw, r * cr_sw);
                }
            }
        }
        ColorSpace::YCbCr if nc == 3 && max_h == 1 && max_v == 1 => {
            // Fast 4:4:4 YCbCr: write directly into all three strips!
            let y_sw = strip_w[0];
            let (y_s_sl, rest) = strips.split_at_mut(1);
            let (cb_s_sl, cr_s_sl) = rest.split_at_mut(1);
            let (y_strip, cb_strip, cr_strip) = (&mut y_s_sl[0], &mut cb_s_sl[0], &mut cr_s_sl[0]);

            for r in 0..valid_rows {
                let y = y_start + r;
                jpeg_rgb_to_ycbcr_planar_with_level(
                    &pixels[y * w * 3..(y + 1) * w * 3],
                    &mut y_strip[r * y_sw..r * y_sw + w],
                    &mut cb_strip[r * y_sw..r * y_sw + w],
                    &mut cr_strip[r * y_sw..r * y_sw + w],
                    level,
                );
                if y_sw > w {
                    let ye = y_strip[r * y_sw + w - 1];
                    let cbe = cb_strip[r * y_sw + w - 1];
                    let cre = cr_strip[r * y_sw + w - 1];
                    y_strip[r * y_sw + w..(r + 1) * y_sw].fill(ye);
                    cb_strip[r * y_sw + w..(r + 1) * y_sw].fill(cbe);
                    cr_strip[r * y_sw + w..(r + 1) * y_sw].fill(cre);
                }
            }
            for s in [&mut *y_strip, &mut *cb_strip, &mut *cr_strip] {
                if valid_rows < strip_h[0] {
                    let last = (valid_rows - 1) * y_sw;
                    for r in valid_rows..strip_h[0] {
                        s.copy_within(last..last + y_sw, r * y_sw);
                    }
                }
            }
        }
        ColorSpace::YCbCr
            if nc == 3
                && frame.components[0].h_samp == 2
                && frame.components[0].v_samp == 1
                && frame.components[1].h_samp == 1
                && frame.components[1].v_samp == 1
                && frame.components[2].h_samp == 1
                && frame.components[2].v_samp == 1 =>
        {
            // Fast 4:2:2 YCbCr.
            let y_sw = strip_w[0];
            let cw = w.div_ceil(2);
            let c_sw = strip_w[1];
            let (y_s_sl, rest) = strips.split_at_mut(1);
            let (cb_s_sl, cr_s_sl) = rest.split_at_mut(1);
            let (y_strip, cb_strip, cr_strip) = (&mut y_s_sl[0], &mut cb_s_sl[0], &mut cr_s_sl[0]);

            for r in 0..valid_rows {
                let y = y_start + r;
                jpeg_rgb_to_ycbcr_planar_with_level(
                    &pixels[y * w * 3..(y + 1) * w * 3],
                    &mut y_strip[r * y_sw..r * y_sw + w],
                    &mut tmp_a[..w],
                    &mut tmp_b[..w],
                    level,
                );
                if y_sw > w {
                    let ye = y_strip[r * y_sw + w - 1];
                    y_strip[r * y_sw + w..(r + 1) * y_sw].fill(ye);
                }
                downsample_h2v1_box_row_with_level(
                    &tmp_a[..w],
                    &mut cb_strip[r * c_sw..r * c_sw + cw],
                    level,
                );
                downsample_h2v1_box_row_with_level(
                    &tmp_b[..w],
                    &mut cr_strip[r * c_sw..r * c_sw + cw],
                    level,
                );
                if c_sw > cw {
                    let cbe = cb_strip[r * c_sw + cw - 1];
                    let cre = cr_strip[r * c_sw + cw - 1];
                    cb_strip[r * c_sw + cw..(r + 1) * c_sw].fill(cbe);
                    cr_strip[r * c_sw + cw..(r + 1) * c_sw].fill(cre);
                }
            }
            if valid_rows < strip_h[0] {
                let y_last = (valid_rows - 1) * y_sw;
                let c_last = (valid_rows - 1) * c_sw;
                for r in valid_rows..strip_h[0] {
                    y_strip.copy_within(y_last..y_last + y_sw, r * y_sw);
                    cb_strip.copy_within(c_last..c_last + c_sw, r * c_sw);
                    cr_strip.copy_within(c_last..c_last + c_sw, r * c_sw);
                }
            }
        }
        ColorSpace::YCbCr
            if nc == 3
                && frame.components[0].h_samp == 1
                && frame.components[0].v_samp == 2
                && frame.components[1].h_samp == 1
                && frame.components[1].v_samp == 1
                && frame.components[2].h_samp == 1
                && frame.components[2].v_samp == 1 =>
        {
            // Fast 4:4:0 YCbCr: pair rows directly in L1 scratch and box-average vertically!
            let y_sw = strip_w[0];
            let c_sw = strip_w[1];
            let c_valid_rows = valid_rows.div_ceil(2);
            let (y_s_sl, rest) = strips.split_at_mut(1);
            let (cb_s_sl, cr_s_sl) = rest.split_at_mut(1);
            let (y_strip, cb_strip, cr_strip) = (&mut y_s_sl[0], &mut cb_s_sl[0], &mut cr_s_sl[0]);

            for p in 0..c_valid_rows {
                let r0 = p * 2;
                let r1 = (p * 2 + 1).min(valid_rows - 1);
                let y0 = y_start + r0;
                let y1 = y_start + r1;

                jpeg_rgb_to_ycbcr_planar_with_level(
                    &pixels[y0 * w * 3..(y0 + 1) * w * 3],
                    &mut y_strip[r0 * y_sw..r0 * y_sw + w],
                    &mut tmp_a[..w],
                    &mut tmp_b[..w],
                    level,
                );
                if y_sw > w {
                    let edge = y_strip[r0 * y_sw + w - 1];
                    y_strip[r0 * y_sw + w..(r0 + 1) * y_sw].fill(edge);
                }
                if r1 == r0 {
                    cb_strip[p * c_sw..p * c_sw + w].copy_from_slice(&tmp_a[..w]);
                    cr_strip[p * c_sw..p * c_sw + w].copy_from_slice(&tmp_b[..w]);
                } else {
                    jpeg_rgb_to_ycbcr_planar_with_level(
                        &pixels[y1 * w * 3..(y1 + 1) * w * 3],
                        &mut y_strip[r1 * y_sw..r1 * y_sw + w],
                        &mut tmp_c[..w],
                        &mut tmp_d[..w],
                        level,
                    );
                    if y_sw > w {
                        let edge = y_strip[r1 * y_sw + w - 1];
                        y_strip[r1 * y_sw + w..(r1 + 1) * y_sw].fill(edge);
                    }
                    let cb_dst = &mut cb_strip[p * c_sw..p * c_sw + w];
                    for ((&a, &b), dst) in tmp_a[..w].iter().zip(&tmp_c[..w]).zip(cb_dst.iter_mut())
                    {
                        *dst = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
                    }
                    let cr_dst = &mut cr_strip[p * c_sw..p * c_sw + w];
                    for ((&a, &b), dst) in tmp_b[..w].iter().zip(&tmp_d[..w]).zip(cr_dst.iter_mut())
                    {
                        *dst = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
                    }
                }
                if c_sw > w {
                    let cbe = cb_strip[p * c_sw + w - 1];
                    let cre = cr_strip[p * c_sw + w - 1];
                    cb_strip[p * c_sw + w..(p + 1) * c_sw].fill(cbe);
                    cr_strip[p * c_sw + w..(p + 1) * c_sw].fill(cre);
                }
            }
            if valid_rows < strip_h[0] {
                let last_off = (valid_rows - 1) * y_sw;
                for r in valid_rows..strip_h[0] {
                    y_strip.copy_within(last_off..last_off + y_sw, r * y_sw);
                }
            }
            if c_valid_rows < strip_h[1] {
                let last_off = (c_valid_rows - 1) * c_sw;
                for r in c_valid_rows..strip_h[1] {
                    cb_strip.copy_within(last_off..last_off + c_sw, r * c_sw);
                    cr_strip.copy_within(last_off..last_off + c_sw, r * c_sw);
                }
            }
        }
        ColorSpace::Rgb if nc == 3 && max_h == 1 && max_v == 1 => {
            let y_sw = strip_w[0];
            let (y_s_sl, rest) = strips.split_at_mut(1);
            let (cb_s_sl, cr_s_sl) = rest.split_at_mut(1);
            let (s0, s1, s2) = (&mut y_s_sl[0], &mut cb_s_sl[0], &mut cr_s_sl[0]);

            for r in 0..valid_rows {
                let y = y_start + r;
                let row_off = r * y_sw;
                let src_row = &pixels[y * w * 3..(y + 1) * w * 3];
                let d0 = &mut s0[row_off..row_off + w];
                let d1 = &mut s1[row_off..row_off + w];
                let d2 = &mut s2[row_off..row_off + w];
                let chunks = w / 8;
                let mut px_off = 0usize;
                for ch in src_row[..chunks * 24].chunks_exact(24) {
                    let w0 = u64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]);
                    let w1 = u64::from_le_bytes([
                        ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15],
                    ]);
                    let w2 = u64::from_le_bytes([
                        ch[16], ch[17], ch[18], ch[19], ch[20], ch[21], ch[22], ch[23],
                    ]);
                    let r_word = (w0 & 0xFF)
                        | (((w0 >> 24) & 0xFF) << 8)
                        | (((w0 >> 48) & 0xFF) << 16)
                        | (((w1 >> 8) & 0xFF) << 24)
                        | (((w1 >> 32) & 0xFF) << 32)
                        | (((w1 >> 56) & 0xFF) << 40)
                        | (((w2 >> 16) & 0xFF) << 48)
                        | (((w2 >> 40) & 0xFF) << 56);
                    let g_word = ((w0 >> 8) & 0xFF)
                        | (((w0 >> 32) & 0xFF) << 8)
                        | (((w0 >> 56) & 0xFF) << 16)
                        | (((w1 >> 16) & 0xFF) << 24)
                        | (((w1 >> 40) & 0xFF) << 32)
                        | ((w2 & 0xFF) << 40)
                        | (((w2 >> 24) & 0xFF) << 48)
                        | (((w2 >> 48) & 0xFF) << 56);
                    let b_word = ((w0 >> 16) & 0xFF)
                        | (((w0 >> 40) & 0xFF) << 8)
                        | ((w1 & 0xFF) << 16)
                        | (((w1 >> 24) & 0xFF) << 24)
                        | (((w1 >> 48) & 0xFF) << 32)
                        | (((w2 >> 8) & 0xFF) << 40)
                        | (((w2 >> 32) & 0xFF) << 48)
                        | (((w2 >> 56) & 0xFF) << 56);
                    d0[px_off..px_off + 8].copy_from_slice(&r_word.to_le_bytes());
                    d1[px_off..px_off + 8].copy_from_slice(&g_word.to_le_bytes());
                    d2[px_off..px_off + 8].copy_from_slice(&b_word.to_le_bytes());
                    px_off += 8;
                }
                for col in chunks * 8..w {
                    let src_off = col * 3;
                    d0[col] = src_row[src_off];
                    d1[col] = src_row[src_off + 1];
                    d2[col] = src_row[src_off + 2];
                }
                if y_sw > w {
                    let e0 = d0[w - 1];
                    let e1 = d1[w - 1];
                    let e2 = d2[w - 1];
                    s0[row_off + w..(r + 1) * y_sw].fill(e0);
                    s1[row_off + w..(r + 1) * y_sw].fill(e1);
                    s2[row_off + w..(r + 1) * y_sw].fill(e2);
                }
            }
            for s in [&mut *s0, &mut *s1, &mut *s2] {
                if valid_rows < strip_h[0] {
                    let last = (valid_rows - 1) * y_sw;
                    for r in valid_rows..strip_h[0] {
                        s.copy_within(last..last + y_sw, r * y_sw);
                    }
                }
            }
        }
        _ => {
            // General fallback for strip fill (YCCK, 4:4:0, 4:1:1, Custom YCbCr, RGB, CMYK, Gray, Unknown).
            let strip_px_h = max_v * 8;
            if tmp_rgb.len() < w * strip_px_h * nc {
                tmp_rgb.resize(w * strip_px_h * nc, 0);
            }
            let full_buf = &mut tmp_rgb[..w * strip_px_h * nc];
            // Convert `valid_rows` of `pixels` into per-component full-res strip rows inside `full_buf`.
            match color_space {
                ColorSpace::Grayscale => {
                    for r in 0..valid_rows {
                        let y = y_start + r;
                        full_buf[r * w..(r + 1) * w].copy_from_slice(&pixels[y * w..(y + 1) * w]);
                    }
                }
                ColorSpace::YCbCr => {
                    let p_stride = w * strip_px_h;
                    let (y_p, rest) = full_buf.split_at_mut(p_stride);
                    let (cb_p, cr_p) = rest.split_at_mut(p_stride);
                    for r in 0..valid_rows {
                        let y = y_start + r;
                        jpeg_rgb_to_ycbcr_planar_with_level(
                            &pixels[y * w * 3..(y + 1) * w * 3],
                            &mut y_p[r * w..(r + 1) * w],
                            &mut cb_p[r * w..(r + 1) * w],
                            &mut cr_p[r * w..(r + 1) * w],
                            level,
                        );
                    }
                }
                ColorSpace::Ycck => {
                    let p_stride = w * strip_px_h;
                    let (y_p, rest) = full_buf.split_at_mut(p_stride);
                    let (cb_p, rest2) = rest.split_at_mut(p_stride);
                    let (cr_p, k_p) = rest2.split_at_mut(p_stride);
                    cmyk_to_ycck_planes_8_unchecked(
                        &pixels[y_start * w * 4..(y_start + valid_rows) * w * 4],
                        &mut y_p[..valid_rows * w],
                        &mut cb_p[..valid_rows * w],
                        &mut cr_p[..valid_rows * w],
                        &mut k_p[..valid_rows * w],
                    );
                }
                _ => {
                    let p_stride = w * strip_px_h;
                    for r in 0..valid_rows {
                        let y = y_start + r;
                        for (x, px) in pixels[y * w * nc..(y + 1) * w * nc]
                            .chunks_exact(nc)
                            .enumerate()
                        {
                            for (c, &val) in px.iter().enumerate() {
                                full_buf[c * p_stride + r * w + x] = val;
                            }
                        }
                    }
                }
            }

            let p_stride = w * strip_px_h;
            for (c_idx, comp) in frame.components.iter().enumerate() {
                let c_vh = usize::from(comp.h_samp);
                let c_vv = usize::from(comp.v_samp);
                let cw = (w * c_vh).div_ceil(max_h);
                let ch_total = (h * c_vv).div_ceil(max_v);
                let comp_y_start = my * c_vv * 8;
                let dst = &mut strips[c_idx];
                let d_sw = strip_w[c_idx];
                let d_sh = strip_h[c_idx];
                let src = &full_buf[c_idx * p_stride..(c_idx + 1) * p_stride];

                if c_vh == max_h && c_vv == max_v {
                    for r in 0..d_sh {
                        let sy = r.min(valid_rows - 1);
                        dst[r * d_sw..r * d_sw + w].copy_from_slice(&src[sy * w..(sy + 1) * w]);
                        if d_sw > w {
                            let edge = dst[r * d_sw + w - 1];
                            dst[r * d_sw + w..(r + 1) * d_sw].fill(edge);
                        }
                    }
                } else if max_h.is_multiple_of(c_vh) && max_v.is_multiple_of(c_vv) {
                    let hr = max_h / c_vh;
                    let vr = max_v / c_vv;
                    let area = (hr * vr) as u32;
                    let bias = area / 2;
                    for r in 0..d_sh {
                        let cy_local = if comp_y_start + r < ch_total {
                            r
                        } else {
                            (ch_total - comp_y_start).saturating_sub(1)
                        };
                        for cx in 0..d_sw {
                            let sx_base = cx.min(cw - 1) * hr;
                            let mut sum = 0u32;
                            for dy in 0..vr {
                                let sy = (cy_local * vr + dy).min(valid_rows - 1);
                                for dx in 0..hr {
                                    let sx = (sx_base + dx).min(w - 1);
                                    sum += u32::from(src[sy * w + sx]);
                                }
                            }
                            dst[r * d_sw + cx] = ((sum + bias) / area) as u8;
                        }
                    }
                } else {
                    for r in 0..d_sh {
                        let cy_abs = (comp_y_start + r).min(ch_total - 1);
                        let sy = ((cy_abs * max_v) / c_vv)
                            .saturating_sub(y_start)
                            .min(valid_rows - 1);
                        for cx in 0..d_sw {
                            let sx = ((cx.min(cw - 1) * max_h) / c_vh).min(w - 1);
                            dst[r * d_sw + cx] = src[sy * w + sx];
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_interleaved_dct_u8_streaming_ws(
    pixels: &[u8],
    w: usize,
    h: usize,
    max_h: u8,
    max_v: u8,
    config: &EncodeConfig,
    frame: &FrameHeader,
    emit_tables: TablesMode,
    ws: &mut EncodeWorkspace,
    out: &mut Vec<u8>,
) -> Result<()> {
    let nc = frame.components.len();
    let max_h_u = usize::from(max_h);
    let max_v_u = usize::from(max_v);
    let mcus_x = w.div_ceil(max_h_u * 8);
    let mcus_y = h.div_ceil(max_v_u * 8);
    let total_mcus = mcus_x * mcus_y;
    let level = SimdLevel::detect();

    let prep = ws.prepared.as_ref().expect("prepared tables populated");
    let tables = &prep.tables;
    let fast_quants = &prep.fast_quants;
    let fast_zz_quants = &prep.fast_zz_quants;
    let aan_quants = &prep.aan_quants;
    let strips_bufs = &mut ws.strips;
    let tmp_a = &mut ws.tmp_a;
    let tmp_b = &mut ws.tmp_b;
    let tmp_c = &mut ws.tmp_c;
    let tmp_d = &mut ws.tmp_d;
    let tmp_rgb = &mut ws.tmp_rgb;

    // True zero-copy single-pass streaming sequential encode when optimize_huffman == false (or !emit_tables.huff)!
    let max_out_len = config.max_output_bytes.unwrap_or(usize::MAX);
    if !matches!(config.mode, EncodingMode::Progressive)
        && (!config.optimize_huffman || !emit_tables.huff)
    {
        let scan_comps: [ScanComponentSpec; 4] = core::array::from_fn(|i| {
            let tbl = match (config.color_space, i) {
                (ColorSpace::YCbCr | ColorSpace::Ycck, 1 | 2) => 1,
                _ => 0,
            };
            ScanComponentSpec {
                comp_idx: i.min(nc.saturating_sub(1)),
                dc_tbl_no: tbl,
                ac_tbl_no: tbl,
            }
        });
        let dc0_fallback = prep.dc_enc[0].as_ref().expect("base DC Huffman table");
        let ac0_fallback = prep.ac_enc[0].as_ref().expect("base AC Huffman table");
        let mut scan_tbls = [(dc0_fallback, ac0_fallback); 4];
        for (i, sc) in scan_comps[..nc].iter().enumerate() {
            scan_tbls[i] = (
                prep.dc_enc[usize::from(sc.dc_tbl_no)]
                    .as_ref()
                    .expect("base DC Huffman table"),
                prep.ac_enc[usize::from(sc.ac_tbl_no)]
                    .as_ref()
                    .expect("base AC Huffman table"),
            );
        }

        let est = if nc >= 3 && max_h_u == 1 && max_v_u == 1 && config.quality >= 90 {
            w * h * 2
        } else if nc == 1 && config.quality >= 90 {
            w * h
        } else {
            w * h * 3 / 4
        };
        let avail = max_out_len.saturating_sub(out.len());
        reserve_out_bounded(out, est.max(4096).min(avail), max_out_len)?;
        let hdr_len = header_preamble_len(config, frame, tables, emit_tables, false, nc);
        reserve_out_bounded(out, hdr_len, max_out_len)?;
        write_header_preamble(out, config, frame, false);
        if emit_tables.quant {
            write_dqt_markers(out, tables);
        }
        if emit_tables.huff {
            write_dht_markers(out, tables);
        }
        write_sof_marker(out, frame);
        write_sos_components(out, frame, &scan_comps[..nc], 0, 63, 0, 0);

        let ri = usize::from(config.restart_interval);
        let mut prev_dc = [0i32; 4];
        let mut mcu_idx = 0usize;
        let mut rst_num = 0u8;
        let mut coeffs_zz = [0i16; 64];

        // Ultra-fast single-component zero-copy batched AAN (or ISLOW custom fallback) encode (T.81 §A.2.2).
        if nc == 1 {
            let blocks_x = w.div_ceil(8);
            let blocks_y = h.div_ceil(8);
            let total_blocks = blocks_x * blocks_y;
            let q_idx = usize::from(frame.components[0].quant_tbl_no);
            let fq_simd = fast_quants[q_idx]
                .as_ref()
                .expect("validated quantization table");
            let fqt_zz = fast_zz_quants[q_idx]
                .as_ref()
                .expect("validated quantization table");
            let aan = aan_quants[q_idx].as_ref();
            let (dc_tbl, ac_tbl) = scan_tbls[0];
            let mut edge = [0u8; 8 * 64];
            let mut batch_row = [[0i16; 8]; 64];
            let mut nz_masks = [0u64; 8];
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            let mut bc = writer.write_cache();

            for my in 0..blocks_y {
                let mut mx = 0usize;
                while mx < blocks_x {
                    let rem_ri = if ri > 0 {
                        ri - (mcu_idx % ri)
                    } else {
                        usize::MAX
                    };
                    let chunk = (blocks_x - mx).min(8).min(rem_ri);
                    let (src, stride) = load_plane_batch_u8(pixels, w, h, my, mx, chunk, &mut edge);
                    batch8_row_quant(
                        src,
                        stride,
                        aan,
                        fq_simd,
                        fqt_zz,
                        &mut batch_row,
                        &mut nz_masks,
                        level,
                    );
                    writer.write_dct_blocks_1c_row(
                        &mut bc,
                        &batch_row,
                        &nz_masks,
                        chunk,
                        &mut prev_dc[0],
                        dc_tbl,
                        ac_tbl,
                    )?;
                    mx += chunk;
                    mcu_idx += chunk;
                    if ri > 0 && mcu_idx < total_blocks && mcu_idx.is_multiple_of(ri) {
                        prev_dc[0] = 0;
                        writer.commit_cache(bc);
                        writer.emit_restart(rst_num)?;
                        bc = writer.write_cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
            writer.commit_cache(bc);
            writer.flush_ones()?;
            return push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len);
        }

        // Streaming MCU-row encode for YCbCr / YCCK / RGB / CMYK.
        let mcus_x_pad = if ri == 0 || (ri.is_multiple_of(8) && mcus_x.is_multiple_of(8)) {
            mcus_x.next_multiple_of(8)
        } else {
            (mcus_x + 7).next_multiple_of(8)
        };
        let mut strip_w = [0usize; 4];
        let mut strip_h = [0usize; 4];
        let mut vh = [1usize; 4];
        let mut vv = [1usize; 4];
        for (i, comp) in frame.components.iter().enumerate() {
            vh[i] = usize::from(comp.h_samp);
            vv[i] = usize::from(comp.v_samp);
            strip_w[i] = mcus_x_pad * vh[i] * 8;
            strip_h[i] = vv[i] * 8;
            resize_zero(&mut strips_bufs[i], strip_w[i] * strip_h[i]);
        }
        let strips = &mut strips_bufs[..nc];
        resize_zero(tmp_a, w);
        resize_zero(tmp_b, w);
        resize_zero(tmp_c, w);
        resize_zero(tmp_d, w);
        let mut comp_fqt: [&FastQuantTable; 4] =
            [fast_quants[usize::from(frame.components[0].quant_tbl_no)]
                .as_ref()
                .expect("validated quantization table"); 4];
        let mut comp_fqt_zz: [&FastQuantZz; 4] =
            [fast_zz_quants[usize::from(frame.components[0].quant_tbl_no)]
                .as_ref()
                .expect("validated quantization table"); 4];
        let mut comp_aan: [Option<&AanQuantTable>; 4] = [None; 4];
        for (i, comp) in frame.components.iter().enumerate() {
            let qi = usize::from(comp.quant_tbl_no);
            comp_fqt[i] = fast_quants[qi]
                .as_ref()
                .expect("validated quantization table");
            comp_fqt_zz[i] = fast_zz_quants[qi]
                .as_ref()
                .expect("validated quantization table");
            comp_aan[i] = aan_quants[qi].as_ref();
        }

        let order_ok = nc == 3
            && scan_comps[..3]
                .iter()
                .enumerate()
                .all(|(i, sc)| sc.comp_idx == i);
        let is_fast_420 = order_ok && vh[..3] == [2, 1, 1] && vv[..3] == [2, 1, 1];
        let is_fast_422 = order_ok && vh[..3] == [2, 1, 1] && vv[..3] == [1, 1, 1];
        let is_fast_440 = order_ok && vh[..3] == [1, 1, 1] && vv[..3] == [2, 1, 1];
        let is_fast_444 = order_ok && max_h_u == 1 && max_v_u == 1;

        let mut y_top0 = [[0i16; 8]; 64];
        let mut y_top1 = [[0i16; 8]; 64];
        let mut y_bot0 = [[0i16; 8]; 64];
        let mut y_bot1 = [[0i16; 8]; 64];
        let mut cb_row = [[0i16; 8]; 64];
        let mut cr_row = [[0i16; 8]; 64];
        let mut m_yt0 = [0u64; 8];
        let mut m_yt1 = [0u64; 8];
        let mut m_yb0 = [0u64; 8];
        let mut m_yb1 = [0u64; 8];
        let mut m_cb = [0u64; 8];
        let mut m_cr = [0u64; 8];

        let mut bit_writer = BitWriter::new_bounded(out, max_out_len);
        let mut bc = bit_writer.write_cache();
        for my in 0..mcus_y {
            fill_interleaved_mcu_strips_u8(
                pixels,
                w,
                h,
                my,
                max_h_u,
                max_v_u,
                frame,
                strips,
                &strip_w,
                &strip_h,
                config.color_space,
                tmp_a,
                tmp_b,
                tmp_c,
                tmp_d,
                tmp_rgb,
                level,
            );

            if is_fast_420 || is_fast_422 || is_fast_440 || is_fast_444 {
                let (y_sw, c_sw) = (strip_w[0], strip_w[1]);
                let (fs0, fs1, fs2) = (comp_fqt[0], comp_fqt[1], comp_fqt[2]);
                let (fq0, fq1, fq2) = (comp_fqt_zz[0], comp_fqt_zz[1], comp_fqt_zz[2]);
                let (an0, an1, an2) = (comp_aan[0], comp_aan[1], comp_aan[2]);
                let (dc0, ac0) = scan_tbls[0];
                let (dc1, ac1) = scan_tbls[1];
                let (dc2, ac2) = scan_tbls[2];
                let mut mx = 0usize;
                while mx < mcus_x {
                    let rem_ri = if ri > 0 {
                        ri - (mcu_idx % ri)
                    } else {
                        usize::MAX
                    };
                    let chunk = (mcus_x - mx).min(8).min(rem_ri);
                    if is_fast_420 {
                        batch8_row_quant(
                            &strips[0][mx * 16..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        batch8_row_quant(
                            &strips[0][8 * y_sw + mx * 16..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_bot0,
                            &mut m_yb0,
                            level,
                        );
                        if chunk > 4 {
                            batch8_row_quant(
                                &strips[0][mx * 16 + 64..],
                                y_sw,
                                an0,
                                fs0,
                                fq0,
                                &mut y_top1,
                                &mut m_yt1,
                                level,
                            );
                            batch8_row_quant(
                                &strips[0][8 * y_sw + mx * 16 + 64..],
                                y_sw,
                                an0,
                                fs0,
                                fq0,
                                &mut y_bot1,
                                &mut m_yb1,
                                level,
                            );
                        }
                        batch8_row_quant(
                            &strips[1][mx * 8..],
                            c_sw,
                            an1,
                            fs1,
                            fq1,
                            &mut cb_row,
                            &mut m_cb,
                            level,
                        );
                        batch8_row_quant(
                            &strips[2][mx * 8..],
                            c_sw,
                            an2,
                            fs2,
                            fq2,
                            &mut cr_row,
                            &mut m_cr,
                            level,
                        );
                        bit_writer.write_dct_blocks_420_mcu8_row(
                            &mut bc,
                            (&y_top0, &y_top1),
                            (&y_bot0, &y_bot1),
                            &cb_row,
                            &cr_row,
                            (&m_yt0, &m_yt1),
                            (&m_yb0, &m_yb1),
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else if is_fast_422 {
                        batch8_row_quant(
                            &strips[0][mx * 16..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        if chunk > 4 {
                            batch8_row_quant(
                                &strips[0][mx * 16 + 64..],
                                y_sw,
                                an0,
                                fs0,
                                fq0,
                                &mut y_top1,
                                &mut m_yt1,
                                level,
                            );
                        }
                        batch8_row_quant(
                            &strips[1][mx * 8..],
                            c_sw,
                            an1,
                            fs1,
                            fq1,
                            &mut cb_row,
                            &mut m_cb,
                            level,
                        );
                        batch8_row_quant(
                            &strips[2][mx * 8..],
                            c_sw,
                            an2,
                            fs2,
                            fq2,
                            &mut cr_row,
                            &mut m_cr,
                            level,
                        );
                        bit_writer.write_dct_blocks_422_mcu_row(
                            &mut bc,
                            &y_top0,
                            &y_top1,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_yt1,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else if is_fast_440 {
                        batch8_row_quant(
                            &strips[0][mx * 8..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        batch8_row_quant(
                            &strips[0][8 * y_sw + mx * 8..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_bot0,
                            &mut m_yb0,
                            level,
                        );
                        batch8_row_quant(
                            &strips[1][mx * 8..],
                            c_sw,
                            an1,
                            fs1,
                            fq1,
                            &mut cb_row,
                            &mut m_cb,
                            level,
                        );
                        batch8_row_quant(
                            &strips[2][mx * 8..],
                            c_sw,
                            an2,
                            fs2,
                            fq2,
                            &mut cr_row,
                            &mut m_cr,
                            level,
                        );
                        bit_writer.write_dct_blocks_440_mcu_row(
                            &mut bc,
                            &y_top0,
                            &y_bot0,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_yb0,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else {
                        batch8_row_quant(
                            &strips[0][mx * 8..],
                            y_sw,
                            an0,
                            fs0,
                            fq0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        batch8_row_quant(
                            &strips[1][mx * 8..],
                            c_sw,
                            an1,
                            fs1,
                            fq1,
                            &mut cb_row,
                            &mut m_cb,
                            level,
                        );
                        batch8_row_quant(
                            &strips[2][mx * 8..],
                            c_sw,
                            an2,
                            fs2,
                            fq2,
                            &mut cr_row,
                            &mut m_cr,
                            level,
                        );
                        bit_writer.write_dct_blocks_444_mcu8_row(
                            &mut bc,
                            &y_top0,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    }
                    mx += chunk;
                    mcu_idx += chunk;
                    if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                        prev_dc = [0i32; 4];
                        bit_writer.commit_cache(bc);
                        bit_writer.emit_restart(rst_num)?;
                        bc = bit_writer.write_cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
                continue;
            }

            for mx in 0..mcus_x {
                for (sc_pos, sc) in scan_comps[..nc].iter().enumerate() {
                    let c = sc.comp_idx;
                    let sw = strip_w[c];
                    let fqt = comp_fqt[c];
                    let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                    let plane = &strips[c];
                    for dy in 0..vv[c] {
                        for dx in 0..vh[c] {
                            let bx = mx * vh[c] + dx;
                            fdct_quantize_8bit_strided_with_level(
                                &plane[(dy * 8) * sw + bx * 8..],
                                sw,
                                fqt,
                                &mut coeffs_zz,
                                level,
                            );
                            write_dct_block_cached(
                                &mut bit_writer,
                                &mut bc,
                                &coeffs_zz,
                                &mut prev_dc[sc_pos],
                                dc_tbl,
                                ac_tbl,
                            )?;
                        }
                    }
                }
                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                    prev_dc = [0i32; 4];
                    bit_writer.commit_cache(bc);
                    bit_writer.emit_restart(rst_num)?;
                    bc = bit_writer.write_cache();
                    rst_num = (rst_num + 1) & 7;
                }
            }
        }
        bit_writer.commit_cache(bc);
        bit_writer.flush_ones()?;
        return push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len);
    }

    // Two-pass (optimize_huffman == true) or Progressive: extract `comp_blocks` using L1 strips!
    let mut comp_blocks = Vec::with_capacity(nc);
    let mut comp_block_dims = Vec::with_capacity(nc);
    let mut strip_w = [0usize; 4];
    let mut strip_h = [0usize; 4];

    for (idx, comp) in frame.components.iter().enumerate() {
        let bw = mcus_x * usize::from(comp.h_samp);
        let bh = mcus_y * usize::from(comp.v_samp);
        let sw = bw.next_multiple_of(8) * 8;
        comp_blocks.push(vec![[0i16; 64]; bw * bh]);
        comp_block_dims.push((bw, bh));
        strip_w[idx] = sw;
        strip_h[idx] = usize::from(comp.v_samp) * 8;
        resize_zero(&mut strips_bufs[idx], sw * usize::from(comp.v_samp) * 8);
    }
    let strips = &mut strips_bufs[..nc];
    resize_zero(tmp_a, w);
    resize_zero(tmp_b, w);
    resize_zero(tmp_c, w);
    resize_zero(tmp_d, w);
    let mut comp_fqt_zz: [&FastQuantZz; 4] =
        [fast_zz_quants[usize::from(frame.components[0].quant_tbl_no)]
            .as_ref()
            .ok_or(JpegError::MissingTables("missing quantization table"))?; 4];
    let mut comp_aan: [Option<&AanQuantTable>; 4] = [None; 4];
    for (i, comp) in frame.components.iter().enumerate() {
        let qi = usize::from(comp.quant_tbl_no);
        comp_fqt_zz[i] = fast_zz_quants[qi]
            .as_ref()
            .ok_or(JpegError::MissingTables("missing quantization table"))?;
        comp_aan[i] = aan_quants[qi].as_ref();
    }

    let mut tail_blks = [[0i16; 64]; 8];
    for my in 0..mcus_y {
        fill_interleaved_mcu_strips_u8(
            pixels,
            w,
            h,
            my,
            max_h_u,
            max_v_u,
            frame,
            strips,
            &strip_w,
            &strip_h,
            config.color_space,
            tmp_a,
            tmp_b,
            tmp_c,
            tmp_d,
            tmp_rgb,
            level,
        );
        for (c, comp) in frame.components.iter().enumerate() {
            let bw = comp_block_dims[c].0;
            let sw = strip_w[c];
            let fqt_zz = comp_fqt_zz[c];
            let aan = comp_aan[c];
            let vv_c = usize::from(comp.v_samp);
            let plane = &strips[c];
            let blocks_c = &mut comp_blocks[c];
            for dy in 0..vv_c {
                let by = my * vv_c + dy;
                let mut bx = 0usize;
                while bx + 8 <= bw {
                    batch8_zz_quant(
                        &plane[(dy * 8) * sw + bx * 8..],
                        sw,
                        aan,
                        fqt_zz,
                        &mut blocks_c[by * bw + bx..by * bw + bx + 8],
                    );
                    bx += 8;
                }
                if bx < bw {
                    let rem = bw - bx;
                    batch8_zz_quant(
                        &plane[(dy * 8) * sw + bx * 8..],
                        sw,
                        aan,
                        fqt_zz,
                        &mut tail_blks,
                    );
                    blocks_c[by * bw + bx..by * bw + bw].copy_from_slice(&tail_blks[..rem]);
                }
            }
        }
    }

    finalize_dct_stream_into(
        &comp_blocks,
        &comp_block_dims,
        config,
        frame,
        tables.clone(),
        emit_tables,
        mcus_x,
        mcus_y,
        false,
        out,
        max_out_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_planes_internal_u8(
    planes: &[Cow<'_, [u8]>],
    dims: &[(usize, usize)],
    config: &EncodeConfig,
    frame: &mut FrameHeader,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
    is_raw: bool,
) -> Result<Vec<u8>> {
    if let EncodingMode::Lossless {
        predictor,
        point_transform,
    } = config.mode
    {
        let u16_planes: Vec<Vec<u16>> = planes
            .iter()
            .map(|p| p.iter().map(|&b| u16::from(b)).collect())
            .collect();
        let u16_cows: Vec<Cow<'_, [u16]>> = u16_planes
            .iter()
            .map(|v| Cow::Borrowed(v.as_slice()))
            .collect();
        let mut out = Vec::new();
        encode_lossless_internal(
            &u16_cows,
            dims,
            config,
            frame,
            external_tables,
            emit_tables,
            predictor,
            point_transform,
            is_raw,
            &mut out,
            config.max_output_bytes.unwrap_or(usize::MAX),
        )?;
        return Ok(out);
    }

    let tables = config.build_base_tables(external_tables)?;
    finalize_frame_kind(frame, &tables, config.force_baseline);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcus_x = (config.width as usize).div_ceil(usize::from(max_h) * 8);
    let mcus_y = (config.height as usize).div_ceil(usize::from(max_v) * 8);
    let fast_quants = build_fast_quants(&tables);
    let fast_zz_quants = build_fast_zz_quants(&tables);
    let aan_quants = build_aan_quants(&tables);
    let level = SimdLevel::detect();

    // Direct streaming batched encode from caller's raw planes without allocating `comp_blocks`!
    if !matches!(config.mode, EncodingMode::Progressive)
        && (!config.optimize_huffman || !emit_tables.huff)
    {
        let scan_comps: Vec<ScanComponentSpec> = (0..nc)
            .map(|i| {
                let tbl = match (config.color_space, i) {
                    (ColorSpace::YCbCr | ColorSpace::Ycck, 1 | 2) => 1,
                    _ => 0,
                };
                ScanComponentSpec {
                    comp_idx: i,
                    dc_tbl_no: tbl,
                    ac_tbl_no: tbl,
                }
            })
            .collect();
        let scan = ScanHeader {
            components: scan_comps,
            ss: 0,
            se: 63,
            ah: 0,
            al: 0,
        };
        let (dc_enc, ac_enc) = build_scan_huff_tables(&tables, &scan)?;
        let scan_tbls: Vec<(&HuffEncodeTable, &HuffEncodeTable)> = scan
            .components
            .iter()
            .map(|sc| {
                (
                    dc_enc[usize::from(sc.dc_tbl_no)].as_ref().unwrap(),
                    ac_enc[usize::from(sc.ac_tbl_no)].as_ref().unwrap(),
                )
            })
            .collect();

        let max_out_len = config.max_output_bytes.unwrap_or(usize::MAX);
        let est = if nc >= 3 && max_h == 1 && max_v == 1 && config.quality >= 90 {
            (config.width as usize) * (config.height as usize) * 3 / 2
        } else {
            (config.width as usize) * (config.height as usize) * 3 / 4
        };
        let mut out = Vec::new();
        reserve_out_bounded(&mut out, est.max(4096).min(max_out_len), max_out_len)?;
        let hdr_len = header_preamble_len(
            config,
            frame,
            &tables,
            emit_tables,
            is_raw,
            scan.components.len(),
        );
        reserve_out_bounded(&mut out, hdr_len, max_out_len)?;
        write_header_preamble(&mut out, config, frame, is_raw);
        if emit_tables.quant {
            write_dqt_markers(&mut out, &tables);
        }
        if emit_tables.huff {
            write_dht_markers(&mut out, &tables);
        }
        write_sof_marker(&mut out, frame);
        write_sos_marker(&mut out, frame, &scan);

        let total_mcus = mcus_x * mcus_y;
        let ri = usize::from(config.restart_interval);
        let mut prev_dc = [0i32; 4];
        let mut mcu_idx = 0usize;
        let mut rst_num = 0u8;
        let mut coeffs_zz = [0i16; 64];
        let mut block_u8 = [0u8; 64];
        let mut writer = BitWriter::new_bounded(&mut out, max_out_len);
        let mut bc = writer.write_cache();

        let vh0 = usize::from(frame.components[0].h_samp);
        let vv0 = usize::from(frame.components[0].v_samp);
        let is_batched_420 = nc == 3
            && (vh0, vv0) == (2, 2)
            && frame.components[1..3]
                .iter()
                .all(|c| c.h_samp == 1 && c.v_samp == 1);
        let is_batched_422 = nc == 3
            && (vh0, vv0) == (2, 1)
            && frame.components[1..3]
                .iter()
                .all(|c| c.h_samp == 1 && c.v_samp == 1);
        let is_batched_440 = nc == 3
            && (vh0, vv0) == (1, 2)
            && frame.components[1..3]
                .iter()
                .all(|c| c.h_samp == 1 && c.v_samp == 1);
        let is_batched_444 = nc == 3 && max_h == 1 && max_v == 1;

        if nc == 1 {
            let mut edge = [0u8; 8 * 64];
            let mut batch_row = [[0i16; 8]; 64];
            let mut m_yt0 = [0u64; 8];
            let q0 = usize::from(frame.components[0].quant_tbl_no);
            let fs0 = fast_quants[q0].as_ref().expect("base quantization table");
            let fqt0 = fast_zz_quants[q0]
                .as_ref()
                .expect("base quantization table");
            let an0 = aan_quants[q0].as_ref();
            let (dc0, ac0) = scan_tbls[0];
            let (cw, ch) = dims[0];
            let blocks_x = cw.div_ceil(8);
            let blocks_y = ch.div_ceil(8);
            let total_blocks = blocks_x * blocks_y;
            let plane0 = planes[0].as_ref();
            for my in 0..blocks_y {
                let mut mx = 0usize;
                while mx < blocks_x {
                    let rem_ri = if ri > 0 {
                        ri - (mcu_idx % ri)
                    } else {
                        usize::MAX
                    };
                    let chunk = (blocks_x - mx).min(8).min(rem_ri);
                    let (src, stride) =
                        load_plane_batch_u8(plane0, cw, ch, my, mx, chunk, &mut edge);
                    batch8_row_quant(
                        src,
                        stride,
                        an0,
                        fs0,
                        fqt0,
                        &mut batch_row,
                        &mut m_yt0,
                        level,
                    );
                    writer.write_dct_blocks_1c_row(
                        &mut bc,
                        &batch_row,
                        &m_yt0,
                        chunk,
                        &mut prev_dc[0],
                        dc0,
                        ac0,
                    )?;
                    mx += chunk;
                    mcu_idx += chunk;
                    if ri > 0 && mcu_idx < total_blocks && mcu_idx.is_multiple_of(ri) {
                        prev_dc[0] = 0;
                        writer.commit_cache(bc);
                        writer.emit_restart(rst_num)?;
                        bc = writer.write_cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
            writer.commit_cache(bc);
            writer.flush_ones()?;
            push_bytes_bounded(&mut out, &[0xFF, MARKER_EOI], max_out_len)?;
            return Ok(out);
        }

        if is_batched_420 || is_batched_422 || is_batched_440 || is_batched_444 {
            let mut edge = [0u8; 8 * 64];
            let mut y_top0 = [[0i16; 8]; 64];
            let mut y_top1 = [[0i16; 8]; 64];
            let mut y_bot0 = [[0i16; 8]; 64];
            let mut y_bot1 = [[0i16; 8]; 64];
            let mut cb_row = [[0i16; 8]; 64];
            let mut cr_row = [[0i16; 8]; 64];
            let mut m_yt0 = [0u64; 8];
            let mut m_yt1 = [0u64; 8];
            let mut m_yb0 = [0u64; 8];
            let mut m_yb1 = [0u64; 8];
            let mut m_cb = [0u64; 8];
            let mut m_cr = [0u64; 8];

            let q0 = usize::from(frame.components[0].quant_tbl_no);
            let fs0 = fast_quants[q0].as_ref().expect("base quantization table");
            let fqt0 = fast_zz_quants[q0]
                .as_ref()
                .expect("base quantization table");
            let an0 = aan_quants[q0].as_ref();

            for my in 0..mcus_y {
                let mut mx = 0usize;
                while mx < mcus_x {
                    let rem_ri = if ri > 0 {
                        ri - (mcu_idx % ri)
                    } else {
                        usize::MAX
                    };
                    let chunk = (mcus_x - mx).min(8).min(rem_ri);
                    let q1 = usize::from(frame.components[1].quant_tbl_no);
                    let q2 = usize::from(frame.components[2].quant_tbl_no);
                    let fs1 = fast_quants[q1].as_ref().expect("base quantization table");
                    let fs2 = fast_quants[q2].as_ref().expect("base quantization table");
                    let fq1 = fast_zz_quants[q1]
                        .as_ref()
                        .expect("base quantization table");
                    let fq2 = fast_zz_quants[q2]
                        .as_ref()
                        .expect("base quantization table");
                    let an1 = aan_quants[q1].as_ref();
                    let an2 = aan_quants[q2].as_ref();
                    let (dc0, ac0) = scan_tbls[0];
                    let (dc1, ac1) = scan_tbls[1];
                    let (dc2, ac2) = scan_tbls[2];
                    let (cw0, ch0) = dims[0];
                    let (cw1, ch1) = dims[1];
                    let (cw2, ch2) = dims[2];
                    let p0 = planes[0].as_ref();
                    let p1 = planes[1].as_ref();
                    let p2 = planes[2].as_ref();

                    if is_batched_420 {
                        let c0 = (chunk * 2).min(8);
                        let (s_yt0, st_yt0) =
                            load_plane_batch_u8(p0, cw0, ch0, my * 2, mx * 2, c0, &mut edge);
                        batch8_row_quant(
                            s_yt0,
                            st_yt0,
                            an0,
                            fs0,
                            fqt0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        let (s_yb0, st_yb0) =
                            load_plane_batch_u8(p0, cw0, ch0, my * 2 + 1, mx * 2, c0, &mut edge);
                        batch8_row_quant(
                            s_yb0,
                            st_yb0,
                            an0,
                            fs0,
                            fqt0,
                            &mut y_bot0,
                            &mut m_yb0,
                            level,
                        );
                        if chunk > 4 {
                            let c1 = chunk * 2 - 8;
                            let (s_yt1, st_yt1) = load_plane_batch_u8(
                                p0,
                                cw0,
                                ch0,
                                my * 2,
                                mx * 2 + 8,
                                c1,
                                &mut edge,
                            );
                            batch8_row_quant(
                                s_yt1,
                                st_yt1,
                                an0,
                                fs0,
                                fqt0,
                                &mut y_top1,
                                &mut m_yt1,
                                level,
                            );
                            let (s_yb1, st_yb1) = load_plane_batch_u8(
                                p0,
                                cw0,
                                ch0,
                                my * 2 + 1,
                                mx * 2 + 8,
                                c1,
                                &mut edge,
                            );
                            batch8_row_quant(
                                s_yb1,
                                st_yb1,
                                an0,
                                fs0,
                                fqt0,
                                &mut y_bot1,
                                &mut m_yb1,
                                level,
                            );
                        }
                        let (s_cb, st_cb) =
                            load_plane_batch_u8(p1, cw1, ch1, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cb, st_cb, an1, fs1, fq1, &mut cb_row, &mut m_cb, level);
                        let (s_cr, st_cr) =
                            load_plane_batch_u8(p2, cw2, ch2, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cr, st_cr, an2, fs2, fq2, &mut cr_row, &mut m_cr, level);
                        writer.write_dct_blocks_420_mcu8_row(
                            &mut bc,
                            (&y_top0, &y_top1),
                            (&y_bot0, &y_bot1),
                            &cb_row,
                            &cr_row,
                            (&m_yt0, &m_yt1),
                            (&m_yb0, &m_yb1),
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else if is_batched_422 {
                        let c0 = (chunk * 2).min(8);
                        let (s_y0, st_y0) =
                            load_plane_batch_u8(p0, cw0, ch0, my, mx * 2, c0, &mut edge);
                        batch8_row_quant(
                            s_y0,
                            st_y0,
                            an0,
                            fs0,
                            fqt0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        if chunk > 4 {
                            let c1 = chunk * 2 - 8;
                            let (s_y1, st_y1) =
                                load_plane_batch_u8(p0, cw0, ch0, my, mx * 2 + 8, c1, &mut edge);
                            batch8_row_quant(
                                s_y1,
                                st_y1,
                                an0,
                                fs0,
                                fqt0,
                                &mut y_top1,
                                &mut m_yt1,
                                level,
                            );
                        }
                        let (s_cb, st_cb) =
                            load_plane_batch_u8(p1, cw1, ch1, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cb, st_cb, an1, fs1, fq1, &mut cb_row, &mut m_cb, level);
                        let (s_cr, st_cr) =
                            load_plane_batch_u8(p2, cw2, ch2, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cr, st_cr, an2, fs2, fq2, &mut cr_row, &mut m_cr, level);
                        writer.write_dct_blocks_422_mcu_row(
                            &mut bc,
                            &y_top0,
                            &y_top1,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_yt1,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else if is_batched_440 {
                        let (s_yt, st_yt) =
                            load_plane_batch_u8(p0, cw0, ch0, my * 2, mx, chunk, &mut edge);
                        batch8_row_quant(
                            s_yt,
                            st_yt,
                            an0,
                            fs0,
                            fqt0,
                            &mut y_top0,
                            &mut m_yt0,
                            level,
                        );
                        let (s_yb, st_yb) =
                            load_plane_batch_u8(p0, cw0, ch0, my * 2 + 1, mx, chunk, &mut edge);
                        batch8_row_quant(
                            s_yb,
                            st_yb,
                            an0,
                            fs0,
                            fqt0,
                            &mut y_bot0,
                            &mut m_yb0,
                            level,
                        );
                        let (s_cb, st_cb) =
                            load_plane_batch_u8(p1, cw1, ch1, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cb, st_cb, an1, fs1, fq1, &mut cb_row, &mut m_cb, level);
                        let (s_cr, st_cr) =
                            load_plane_batch_u8(p2, cw2, ch2, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cr, st_cr, an2, fs2, fq2, &mut cr_row, &mut m_cr, level);
                        writer.write_dct_blocks_440_mcu_row(
                            &mut bc,
                            &y_top0,
                            &y_bot0,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_yb0,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    } else {
                        let (s_y, st_y) =
                            load_plane_batch_u8(p0, cw0, ch0, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_y, st_y, an0, fs0, fqt0, &mut y_top0, &mut m_yt0, level);
                        let (s_cb, st_cb) =
                            load_plane_batch_u8(p1, cw1, ch1, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cb, st_cb, an1, fs1, fq1, &mut cb_row, &mut m_cb, level);
                        let (s_cr, st_cr) =
                            load_plane_batch_u8(p2, cw2, ch2, my, mx, chunk, &mut edge);
                        batch8_row_quant(s_cr, st_cr, an2, fs2, fq2, &mut cr_row, &mut m_cr, level);
                        writer.write_dct_blocks_444_mcu8_row(
                            &mut bc,
                            &y_top0,
                            &cb_row,
                            &cr_row,
                            &m_yt0,
                            &m_cb,
                            &m_cr,
                            chunk,
                            &mut prev_dc,
                            [dc0, dc1, dc2],
                            [ac0, ac1, ac2],
                        )?;
                    }
                    mx += chunk;
                    mcu_idx += chunk;
                    if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                        prev_dc = [0i32; 4];
                        writer.commit_cache(bc);
                        writer.emit_restart(rst_num)?;
                        bc = writer.write_cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
            writer.commit_cache(bc);
            writer.flush_ones()?;
            push_bytes_bounded(&mut out, &[0xFF, MARKER_EOI], max_out_len)?;
            return Ok(out);
        }

        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                for (sc_pos, sc) in scan.components.iter().enumerate() {
                    let c = sc.comp_idx;
                    let comp = &frame.components[c];
                    let fqt = fast_quants[usize::from(comp.quant_tbl_no)]
                        .as_ref()
                        .expect("base quantization table");
                    let (cw, ch) = dims[c];
                    let plane = planes[c].as_ref();
                    let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                    let vh = usize::from(comp.h_samp);
                    let vv = usize::from(comp.v_samp);

                    for dy in 0..vv {
                        let by = my * vv + dy;
                        let full_y = (by + 1) * 8 <= ch;
                        for dx in 0..vh {
                            let bx = mx * vh + dx;
                            if full_y && (bx + 1) * 8 <= cw {
                                fdct_quantize_8bit_strided_with_level(
                                    &plane[by * 8 * cw + bx * 8..],
                                    cw,
                                    fqt,
                                    &mut coeffs_zz,
                                    level,
                                );
                            } else {
                                for py in 0..8 {
                                    let sy = (by * 8 + py).min(ch - 1);
                                    for px in 0..8 {
                                        let sx = (bx * 8 + px).min(cw - 1);
                                        block_u8[py * 8 + px] = plane[sy * cw + sx];
                                    }
                                }
                                fdct_quantize_8bit_strided_with_level(
                                    &block_u8,
                                    8,
                                    fqt,
                                    &mut coeffs_zz,
                                    level,
                                );
                            }
                            write_dct_block_cached(
                                &mut writer,
                                &mut bc,
                                &coeffs_zz,
                                &mut prev_dc[sc_pos],
                                dc_tbl,
                                ac_tbl,
                            )?;
                        }
                    }
                }
                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                    prev_dc = [0i32; 4];
                    writer.commit_cache(bc);
                    writer.emit_restart(rst_num)?;
                    bc = writer.write_cache();
                    rst_num = (rst_num + 1) & 7;
                }
            }
        }
        writer.commit_cache(bc);
        writer.flush_ones()?;
        push_bytes_bounded(&mut out, &[0xFF, MARKER_EOI], max_out_len)?;
        return Ok(out);
    }

    let mut comp_blocks = Vec::with_capacity(nc);
    let mut comp_block_dims = Vec::with_capacity(nc);
    let mut edge = [0u8; 8 * 64];
    let mut tail_blks = [[0i16; 64]; 8];

    for (c_idx, comp) in frame.components.iter().enumerate() {
        let qi = usize::from(comp.quant_tbl_no);
        let fqt_zz = fast_zz_quants[qi]
            .as_ref()
            .expect("base quantization table");
        let aan = aan_quants[qi].as_ref();
        let bw = mcus_x * usize::from(comp.h_samp);
        let bh = mcus_y * usize::from(comp.v_samp);
        let (cw, ch) = dims[c_idx];
        let plane = planes[c_idx].as_ref();
        let mut blocks = vec![[0i16; 64]; bw * bh];
        for by in 0..bh {
            let mut bx = 0usize;
            while bx + 8 <= bw {
                let (src, stride) = load_plane_batch_u8(plane, cw, ch, by, bx, 8, &mut edge);
                batch8_zz_quant(
                    src,
                    stride,
                    aan,
                    fqt_zz,
                    &mut blocks[by * bw + bx..by * bw + bx + 8],
                );
                bx += 8;
            }
            if bx < bw {
                let rem = bw - bx;
                let (src, stride) = load_plane_batch_u8(plane, cw, ch, by, bx, rem, &mut edge);
                batch8_zz_quant(src, stride, aan, fqt_zz, &mut tail_blks);
                blocks[by * bw + bx..by * bw + bw].copy_from_slice(&tail_blks[..rem]);
            }
        }
        comp_blocks.push(blocks);
        comp_block_dims.push((bw, bh));
    }

    finalize_dct_stream(
        &comp_blocks,
        &comp_block_dims,
        config,
        frame,
        tables,
        emit_tables,
        mcus_x,
        mcus_y,
        is_raw,
    )
}

fn encode_planes_internal_u16(
    planes: &[Cow<'_, [u16]>],
    dims: &[(usize, usize)],
    config: &EncodeConfig,
    frame: &mut FrameHeader,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
    is_raw: bool,
) -> Result<Vec<u8>> {
    if let EncodingMode::Lossless {
        predictor,
        point_transform,
    } = config.mode
    {
        let mut out = Vec::new();
        encode_lossless_internal(
            planes,
            dims,
            config,
            frame,
            external_tables,
            emit_tables,
            predictor,
            point_transform,
            is_raw,
            &mut out,
            config.max_output_bytes.unwrap_or(usize::MAX),
        )?;
        return Ok(out);
    }

    let tables = config.build_base_tables(external_tables)?;
    finalize_frame_kind(frame, &tables, config.force_baseline);
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcus_x = (config.width as usize).div_ceil(usize::from(max_h) * 8);
    let mcus_y = (config.height as usize).div_ceil(usize::from(max_v) * 8);
    let fast_quants = build_fast_quants(&tables);
    let level = SimdLevel::detect();

    let mut comp_blocks = Vec::with_capacity(frame.components.len());
    let mut comp_block_dims = Vec::with_capacity(frame.components.len());

    for (c_idx, comp) in frame.components.iter().enumerate() {
        let fqt = fast_quants[usize::from(comp.quant_tbl_no)]
            .as_ref()
            .expect("base quantization table");
        let bw = mcus_x * usize::from(comp.h_samp);
        let bh = mcus_y * usize::from(comp.v_samp);
        let (cw, ch) = dims[c_idx];
        let plane = planes[c_idx].as_ref();
        let mut blocks = vec![[0i16; 64]; bw * bh];
        for by in 0..bh {
            for bx in 0..bw {
                let mut block_u16 = [0u16; 64];
                for py in 0..8 {
                    let sy = (by * 8 + py).min(ch - 1);
                    for px in 0..8 {
                        let sx = (bx * 8 + px).min(cw - 1);
                        block_u16[py * 8 + px] = plane[sy * cw + sx];
                    }
                }
                fdct_quantize_12bit_with_level(&block_u16, fqt, &mut blocks[by * bw + bx], level);
            }
        }
        comp_blocks.push(blocks);
        comp_block_dims.push((bw, bh));
    }

    finalize_dct_stream(
        &comp_blocks,
        &comp_block_dims,
        config,
        frame,
        tables,
        emit_tables,
        mcus_x,
        mcus_y,
        is_raw,
    )
}

fn header_preamble_len(
    config: &EncodeConfig,
    frame: &FrameHeader,
    tables: &Tables,
    emit_tables: TablesMode,
    is_raw: bool,
    sos_comps: usize,
) -> usize {
    let mut len = 2usize + 10 + frame.components.len() * 3; // SOI + SOF
    if !is_raw
        && config.write_jfif
        && matches!(
            config.color_space,
            ColorSpace::Grayscale | ColorSpace::YCbCr
        )
    {
        len += 18;
    }
    if config.write_adobe_app14
        && matches!(
            config.color_space,
            ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Ycck
        )
    {
        len += 16;
    }
    if config.restart_interval > 0 {
        len += 6;
    }
    if emit_tables.quant {
        for q in tables.quant.iter().flatten() {
            len += if q.needs_16bit() { 133 } else { 69 };
        }
    }
    if emit_tables.huff {
        for spec in tables.dc_huff.iter().chain(&tables.ac_huff).flatten() {
            len += 21 + spec.values.len();
        }
    }
    if sos_comps > 0 {
        len += 8 + 2 * sos_comps;
    }
    len
}

fn write_header_preamble(
    out: &mut Vec<u8>,
    config: &EncodeConfig,
    frame: &FrameHeader,
    is_raw: bool,
) {
    out.push(0xFF);
    out.push(MARKER_SOI);

    if !is_raw
        && config.write_jfif
        && matches!(
            config.color_space,
            ColorSpace::Grayscale | ColorSpace::YCbCr
        )
    {
        out.extend_from_slice(&[
            0xFF,
            MARKER_APP0,
            0x00,
            16,
            b'J',
            b'F',
            b'I',
            b'F',
            0,
            1,
            1,
            0,
            0,
            1,
            0,
            1,
            0,
            0,
        ]);
    }
    if config.write_adobe_app14 {
        let transform = match config.color_space {
            ColorSpace::Rgb | ColorSpace::Cmyk => Some(0u8),
            ColorSpace::Ycck => Some(2u8),
            _ => None,
        };
        if let Some(t) = transform {
            out.extend_from_slice(&[
                0xFF,
                MARKER_APP14,
                0x00,
                14,
                b'A',
                b'd',
                b'o',
                b'b',
                b'e',
                0x00,
                100,
                0x00,
                0x00,
                0x00,
                0x00,
                t,
            ]);
        }
    }
    if config.restart_interval > 0 {
        out.push(0xFF);
        out.push(MARKER_DRI);
        out.extend_from_slice(&4u16.to_be_bytes());
        out.extend_from_slice(&config.restart_interval.to_be_bytes());
    }
    let _ = frame;
}

fn write_sof_marker(out: &mut Vec<u8>, frame: &FrameHeader) {
    let seg_len = 2 + 6 + frame.components.len() * 3;
    out.push(0xFF);
    out.push(frame.kind.to_marker());
    out.extend_from_slice(&(seg_len as u16).to_be_bytes());
    out.push(frame.precision);
    out.extend_from_slice(&frame.height.to_be_bytes());
    out.extend_from_slice(&frame.width.to_be_bytes());
    out.push(frame.components.len() as u8);
    for c in &frame.components {
        out.push(c.id);
        out.push((c.h_samp << 4) | c.v_samp);
        out.push(c.quant_tbl_no);
    }
}

fn write_sos_components(
    out: &mut Vec<u8>,
    frame: &FrameHeader,
    components: &[ScanComponentSpec],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) {
    let seg_len = 2 + 1 + components.len() * 2 + 3;
    out.push(0xFF);
    out.push(MARKER_SOS);
    out.extend_from_slice(&(seg_len as u16).to_be_bytes());
    out.push(components.len() as u8);
    for sc in components {
        out.push(frame.components[sc.comp_idx].id);
        out.push((sc.dc_tbl_no << 4) | sc.ac_tbl_no);
    }
    out.push(ss);
    out.push(se);
    out.push((ah << 4) | al);
}

fn write_sos_marker(out: &mut Vec<u8>, frame: &FrameHeader, scan: &ScanHeader) {
    write_sos_components(
        out,
        frame,
        &scan.components,
        scan.ss,
        scan.se,
        scan.ah,
        scan.al,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_lossless_internal(
    planes: &[Cow<'_, [u16]>],
    dims: &[(usize, usize)],
    config: &EncodeConfig,
    frame: &FrameHeader,
    external_tables: Option<&Tables>,
    emit_tables: TablesMode,
    predictor: u8,
    point_transform: u8,
    is_raw: bool,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let mut tables = config.build_base_tables(external_tables)?;
    let scan_comps: Vec<ScanComponentSpec> = (0..frame.components.len())
        .map(|i| ScanComponentSpec {
            comp_idx: i,
            dc_tbl_no: if i == 0 { 0 } else { 1.min(i as u8) },
            ac_tbl_no: 0,
        })
        .collect();
    let scan = ScanHeader {
        components: scan_comps,
        ss: predictor,
        se: 0,
        ah: 0,
        al: point_transform,
    };

    if emit_tables.huff && config.optimize_huffman {
        let mut freqs = [[0u64; 257]; 2];
        let mut dummy_out = Vec::new();
        encode_lossless_scan(
            planes,
            dims,
            frame,
            &scan,
            config.restart_interval,
            None,
            Some(&mut freqs),
            &mut dummy_out,
            usize::MAX,
        )?;
        tables.dc_huff[0] = Some(optimize_huffman_table(&freqs[0]));
        if frame.components.len() > 1 {
            tables.dc_huff[1] = Some(optimize_huffman_table(&freqs[1]));
        } else {
            tables.dc_huff[1] = None;
        }
        tables.ac_huff = [None, None, None, None];
    } else {
        tables.ac_huff = [None, None, None, None];
    }

    let dc0 = HuffEncodeTable::from_spec(
        tables.dc_huff[0]
            .as_ref()
            .expect("base lossless Huffman table"),
    )?;
    let dc1 = if frame.components.len() > 1 {
        HuffEncodeTable::from_spec(
            tables.dc_huff[1]
                .as_ref()
                .expect("base lossless chroma Huffman table"),
        )?
    } else {
        dc0.clone()
    };

    let init_est = (planes[0].len() + 256).min(max_out_len.saturating_sub(out.len()));
    reserve_out_bounded(out, init_est, max_out_len)?;
    let hdr_len = header_preamble_len(
        config,
        frame,
        &tables,
        TablesMode {
            quant: false,
            huff: emit_tables.huff,
        },
        is_raw,
        scan.components.len(),
    );
    reserve_out_bounded(out, hdr_len, max_out_len)?;
    write_header_preamble(out, config, frame, is_raw);
    if emit_tables.huff {
        write_dht_markers(out, &tables);
    }
    write_sof_marker(out, frame);
    write_sos_marker(out, frame, &scan);

    let enc_tbls = [&dc0, &dc1, &dc0, &dc0];
    encode_lossless_scan(
        planes,
        dims,
        frame,
        &scan,
        config.restart_interval,
        Some(&enc_tbls),
        None,
        out,
        max_out_len,
    )?;

    push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len)
}

type ScanHuffEncoders = (Vec<Option<HuffEncodeTable>>, Vec<Option<HuffEncodeTable>>);

fn build_scan_huff_tables(tables: &Tables, scan: &ScanHeader) -> Result<ScanHuffEncoders> {
    let mut dc_enc: Vec<Option<HuffEncodeTable>> = vec![None; 4];
    let mut ac_enc: Vec<Option<HuffEncodeTable>> = vec![None; 4];
    for sc in &scan.components {
        let d_idx = usize::from(sc.dc_tbl_no);
        if dc_enc[d_idx].is_none() {
            let spec = tables.dc_huff[d_idx]
                .as_ref()
                .expect("base DC Huffman table");
            dc_enc[d_idx] = Some(HuffEncodeTable::from_spec(spec)?);
        }
        let a_idx = usize::from(sc.ac_tbl_no);
        if ac_enc[a_idx].is_none() {
            let spec = tables.ac_huff[a_idx]
                .as_ref()
                .expect("base AC Huffman table");
            ac_enc[a_idx] = Some(HuffEncodeTable::from_spec(spec)?);
        }
    }
    Ok((dc_enc, ac_enc))
}

#[allow(clippy::too_many_arguments)]
fn finalize_dct_stream(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    config: &EncodeConfig,
    frame: &FrameHeader,
    tables: Tables,
    emit_tables: TablesMode,
    mcus_x: usize,
    mcus_y: usize,
    is_raw: bool,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    finalize_dct_stream_into(
        comp_blocks,
        comp_block_dims,
        config,
        frame,
        tables,
        emit_tables,
        mcus_x,
        mcus_y,
        is_raw,
        &mut out,
        config.max_output_bytes.unwrap_or(usize::MAX),
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn finalize_dct_stream_into(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    config: &EncodeConfig,
    frame: &FrameHeader,
    mut tables: Tables,
    emit_tables: TablesMode,
    mcus_x: usize,
    mcus_y: usize,
    is_raw: bool,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let init_est = (mcus_x * mcus_y * 64 + 512).min(max_out_len.saturating_sub(out.len()));
    reserve_out_bounded(out, init_est, max_out_len)?;

    if matches!(config.mode, EncodingMode::Progressive) {
        let hdr_len = header_preamble_len(
            config,
            frame,
            &tables,
            TablesMode {
                quant: emit_tables.quant,
                huff: false,
            },
            is_raw,
            0,
        );
        reserve_out_bounded(out, hdr_len, max_out_len)?;
        write_header_preamble(out, config, frame, is_raw);
        if emit_tables.quant {
            write_dqt_markers(out, &tables);
        }
        write_sof_marker(out, frame);
        encode_progressive_scans(
            comp_blocks,
            comp_block_dims,
            config.color_space == ColorSpace::YCbCr && config.precision <= 8,
            frame,
            &tables,
            emit_tables,
            config.restart_interval,
            mcus_x,
            mcus_y,
            out,
            max_out_len,
        )?;
        return push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len);
    }

    // Sequential SOF0 / SOF1.
    let scan_comps: Vec<ScanComponentSpec> = frame
        .components
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let tbl = match (config.color_space, i) {
                (ColorSpace::YCbCr | ColorSpace::Ycck, 1 | 2) => 1,
                _ => 0,
            };
            ScanComponentSpec {
                comp_idx: i,
                dc_tbl_no: tbl,
                ac_tbl_no: tbl,
            }
        })
        .collect();
    let scan = ScanHeader {
        components: scan_comps,
        ss: 0,
        se: 63,
        ah: 0,
        al: 0,
    };

    if emit_tables.huff && (config.optimize_huffman || config.precision == 12) {
        let mut dc_freqs = [[0u64; 257]; 2];
        let mut ac_freqs = [[0u64; 257]; 2];
        count_sequential_freqs(
            comp_blocks,
            comp_block_dims,
            frame,
            &scan,
            config.restart_interval,
            mcus_x,
            mcus_y,
            &mut dc_freqs,
            &mut ac_freqs,
        );
        tables.dc_huff[0] = Some(optimize_huffman_table(&dc_freqs[0]));
        tables.ac_huff[0] = Some(optimize_huffman_table(&ac_freqs[0]));
        if scan.components.iter().any(|sc| sc.dc_tbl_no == 1) {
            tables.dc_huff[1] = Some(optimize_huffman_table(&dc_freqs[1]));
            tables.ac_huff[1] = Some(optimize_huffman_table(&ac_freqs[1]));
        } else {
            tables.dc_huff[1] = None;
            tables.ac_huff[1] = None;
        }
    }

    let (dc_enc, ac_enc) = build_scan_huff_tables(&tables, &scan)?;
    let scan_tbls: Vec<(&HuffEncodeTable, &HuffEncodeTable)> = scan
        .components
        .iter()
        .map(|sc| {
            (
                dc_enc[usize::from(sc.dc_tbl_no)].as_ref().unwrap(),
                ac_enc[usize::from(sc.ac_tbl_no)].as_ref().unwrap(),
            )
        })
        .collect();

    let hdr_len = header_preamble_len(
        config,
        frame,
        &tables,
        emit_tables,
        is_raw,
        scan.components.len(),
    );
    reserve_out_bounded(out, hdr_len, max_out_len)?;
    write_header_preamble(out, config, frame, is_raw);
    if emit_tables.quant {
        write_dqt_markers(out, &tables);
    }
    if emit_tables.huff {
        write_dht_markers(out, &tables);
    }
    write_sof_marker(out, frame);
    write_sos_marker(out, frame, &scan);

    write_sequential_scan(
        comp_blocks,
        comp_block_dims,
        frame,
        &scan,
        config.restart_interval,
        mcus_x,
        mcus_y,
        &scan_tbls,
        out,
        max_out_len,
    )?;

    push_bytes_bounded(out, &[0xFF, MARKER_EOI], max_out_len)
}

#[inline]
fn scan_mcu_dims(
    frame: &FrameHeader,
    scan: &ScanHeader,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
) -> (usize, usize) {
    if scan.components.len() == 1 {
        let comp = &frame.components[scan.components[0].comp_idx];
        let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
        let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
        let cw = (usize::from(frame.width) * usize::from(comp.h_samp)).div_ceil(usize::from(max_h));
        let ch =
            (usize::from(frame.height) * usize::from(comp.v_samp)).div_ceil(usize::from(max_v));
        (cw.div_ceil(8), ch.div_ceil(8))
    } else {
        (interleaved_mcus_x, interleaved_mcus_y)
    }
}

#[allow(clippy::too_many_arguments)]
fn count_sequential_freqs(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    dc_freqs: &mut [[u64; 257]; 2],
    ac_freqs: &mut [[u64; 257]; 2],
) {
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = scan_mcu_dims(frame, scan, interleaved_mcus_x, interleaved_mcus_y);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);
    let mut prev_dc = [0i32; 4];
    let mut mcu_idx = 0usize;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let comp = &frame.components[sc.comp_idx];
                let (bw, _) = comp_block_dims[sc.comp_idx];
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };
                let d_slot = usize::from(sc.dc_tbl_no).min(1);
                let a_slot = usize::from(sc.ac_tbl_no).min(1);
                let comp_blk = &comp_blocks[sc.comp_idx];

                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        count_dct_block_freqs(
                            &comp_blk[by * bw + bx],
                            &mut prev_dc[sc_pos],
                            &mut dc_freqs[d_slot],
                            &mut ac_freqs[a_slot],
                        );
                    }
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i32; 4];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_sequential_scan(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    scan_tbls: &[(&HuffEncodeTable, &HuffEncodeTable)],
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = scan_mcu_dims(frame, scan, interleaved_mcus_x, interleaved_mcus_y);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);

    let mut writer = BitWriter::new_bounded(out, max_out_len);
    let mut bc = writer.write_cache();
    let mut prev_dc = [0i32; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let comp = &frame.components[sc.comp_idx];
                let (bw, _) = comp_block_dims[sc.comp_idx];
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };
                let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                let comp_blk = &comp_blocks[sc.comp_idx];

                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        write_dct_block_cached(
                            &mut writer,
                            &mut bc,
                            &comp_blk[by * bw + bx],
                            &mut prev_dc[sc_pos],
                            dc_tbl,
                            ac_tbl,
                        )?;
                    }
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i32; 4];
                writer.commit_cache(bc);
                writer.emit_restart(rst_num)?;
                bc = writer.write_cache();
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    writer.commit_cache(bc);
    writer.flush_ones()
}

#[allow(clippy::too_many_arguments)]
fn encode_progressive_scans(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    is_ycbcr_8bit: bool,
    frame: &FrameHeader,
    tables: &Tables,
    emit_tables: TablesMode,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let level = SimdLevel::detect();

    let mut scans = Vec::new();
    let dc_comps: Vec<ScanComponentSpec> = (0..nc)
        .map(|i| ScanComponentSpec {
            comp_idx: i,
            dc_tbl_no: u8::from(i != 0),
            ac_tbl_no: 0,
        })
        .collect();
    if nc == 3 && is_ycbcr_8bit {
        let single_ac = |comp_idx: usize, ss: u8, se: u8, ah: u8, al: u8| ScanHeader {
            components: vec![ScanComponentSpec {
                comp_idx,
                dc_tbl_no: 0,
                ac_tbl_no: u8::from(comp_idx != 0),
            }],
            ss,
            se,
            ah,
            al,
        };
        // Standard 10-scan `YCbCr` progression (matches `libjpeg` `jpeg_simple_progression`).
        scans.push(ScanHeader {
            components: dc_comps.clone(),
            ss: 0,
            se: 0,
            ah: 0,
            al: 1,
        });
        scans.push(single_ac(0, 1, 5, 0, 2));
        scans.push(single_ac(0, 6, 63, 0, 2));
        scans.push(single_ac(0, 1, 63, 2, 1));
        scans.push(single_ac(1, 1, 63, 0, 1));
        scans.push(single_ac(2, 1, 63, 0, 1));
        scans.push(ScanHeader {
            components: dc_comps,
            ss: 0,
            se: 0,
            ah: 1,
            al: 0,
        });
        scans.push(single_ac(1, 1, 63, 1, 0));
        scans.push(single_ac(2, 1, 63, 1, 0));
        scans.push(single_ac(0, 1, 63, 1, 0));
    } else {
        // Initial DC scan with point transform Al = 1.
        scans.push(ScanHeader {
            components: dc_comps.clone(),
            ss: 0,
            se: 0,
            ah: 0,
            al: 1,
        });
        // First-pass spectral selection AC scans (Al = 2) per component.
        for c in 0..nc {
            let tbl_no = u8::from(c != 0);
            scans.push(ScanHeader {
                components: vec![ScanComponentSpec {
                    comp_idx: c,
                    dc_tbl_no: 0,
                    ac_tbl_no: tbl_no,
                }],
                ss: 1,
                se: 5,
                ah: 0,
                al: 2,
            });
            scans.push(ScanHeader {
                components: vec![ScanComponentSpec {
                    comp_idx: c,
                    dc_tbl_no: 0,
                    ac_tbl_no: tbl_no,
                }],
                ss: 6,
                se: 63,
                ah: 0,
                al: 2,
            });
        }
        // AC refinement bit 1 (Ah=2 -> Al=1).
        for c in 0..nc {
            let tbl_no = u8::from(c != 0);
            scans.push(ScanHeader {
                components: vec![ScanComponentSpec {
                    comp_idx: c,
                    dc_tbl_no: 0,
                    ac_tbl_no: tbl_no,
                }],
                ss: 1,
                se: 63,
                ah: 2,
                al: 1,
            });
        }
        // DC refinement (Ah=1 -> Al=0).
        scans.push(ScanHeader {
            components: dc_comps,
            ss: 0,
            se: 0,
            ah: 1,
            al: 0,
        });
        // Final AC refinement bit 0 (Ah=1 -> Al=0).
        for c in 0..nc {
            let tbl_no = u8::from(c != 0);
            scans.push(ScanHeader {
                components: vec![ScanComponentSpec {
                    comp_idx: c,
                    dc_tbl_no: 0,
                    ac_tbl_no: tbl_no,
                }],
                ss: 1,
                se: 63,
                ah: 1,
                al: 0,
            });
        }
    }

    // Prebuild external Huffman tables if `!emit_tables.huff`.
    let fixed_dc: Vec<Option<HuffEncodeTable>> = if emit_tables.huff {
        vec![None; 4]
    } else {
        tables
            .dc_huff
            .iter()
            .map(|opt| opt.as_ref().map(HuffEncodeTable::from_spec).transpose())
            .collect::<Result<Vec<_>>>()?
    };
    let fixed_ac: Vec<Option<HuffEncodeTable>> = if emit_tables.huff {
        vec![None; 4]
    } else {
        tables
            .ac_huff
            .iter()
            .map(|opt| opt.as_ref().map(HuffEncodeTable::from_spec).transpose())
            .collect::<Result<Vec<_>>>()?
    };

    let mut ac_first_masks: Vec<u64> = Vec::new();
    let mut cached_al2_comp: Option<usize> = None;
    let mut ac_refine_masks: Vec<(u64, u64)> = Vec::new();
    let mut eob_refine_bits: Vec<(u64, u8)> = Vec::with_capacity(256);

    for scan in &scans {
        let sos_len = 8 + 2 * scan.components.len();
        if scan.ss == 0 && scan.ah > 0 {
            // DC refinement uses no Huffman table.
            reserve_out_bounded(out, sos_len, max_out_len)?;
            write_sos_marker(out, frame, scan);
            encode_prog_dc_refine(
                comp_blocks,
                comp_block_dims,
                frame,
                scan,
                restart_interval,
                interleaved_mcus_x,
                interleaved_mcus_y,
                out,
                max_out_len,
            )?;
            continue;
        }

        if scan.ss == 0 {
            // DC first scan.
            let (t0, t1) = if emit_tables.huff {
                let mut freqs = [[0u64; 257]; 2];
                count_prog_dc_first_freqs(
                    comp_blocks,
                    comp_block_dims,
                    frame,
                    scan,
                    restart_interval,
                    interleaved_mcus_x,
                    interleaved_mcus_y,
                    &mut freqs,
                );
                let dc0 = optimize_huffman_table(&freqs[0]);
                reserve_out_bounded(out, 21 + dc0.values.len(), max_out_len)?;
                write_dht_marker(out, 0, 0, &dc0);
                let e0 = HuffEncodeTable::from_spec(&dc0).expect("valid optimized DC table");
                let e1 = if nc > 1 {
                    let dc1 = optimize_huffman_table(&freqs[1]);
                    reserve_out_bounded(out, 21 + dc1.values.len(), max_out_len)?;
                    write_dht_marker(out, 0, 1, &dc1);
                    HuffEncodeTable::from_spec(&dc1).expect("valid optimized DC table")
                } else {
                    e0.clone()
                };
                (e0, e1)
            } else {
                let e0 = fixed_dc[0].clone().expect("base progressive DC table 0");
                let e1 = if nc > 1 {
                    fixed_dc[1].as_ref().unwrap_or(&e0).clone()
                } else {
                    e0.clone()
                };
                (e0, e1)
            };
            let enc = [&t0, &t1];
            reserve_out_bounded(out, sos_len, max_out_len)?;
            write_sos_marker(out, frame, scan);
            encode_prog_dc_first(
                comp_blocks,
                comp_block_dims,
                frame,
                scan,
                restart_interval,
                interleaved_mcus_x,
                interleaved_mcus_y,
                &enc,
                out,
                max_out_len,
            )?;
        } else if scan.ah == 0 {
            // AC first scan (non-interleaved, 1 component).
            let comp_idx = scan.components[0].comp_idx;
            let comp = &frame.components[comp_idx];
            let cw =
                (usize::from(frame.width) * usize::from(comp.h_samp)).div_ceil(usize::from(max_h));
            let ch =
                (usize::from(frame.height) * usize::from(comp.v_samp)).div_ceil(usize::from(max_v));
            let active_bw = cw.div_ceil(8);
            let active_bh = ch.div_ceil(8);
            let stride_bw = comp_block_dims[comp_idx].0;
            let ac_tbl_no = scan.components[0].ac_tbl_no;

            let reuse_al2 = scan.al == 2 && scan.ss == 6 && cached_al2_comp == Some(comp_idx);
            let enc = if emit_tables.huff {
                let mut freqs = [0u64; 257];
                if reuse_al2 {
                    count_prog_ac_first_freqs_cached(
                        &comp_blocks[comp_idx],
                        stride_bw,
                        active_bw,
                        active_bh,
                        scan,
                        restart_interval,
                        &ac_first_masks,
                        &mut freqs,
                    );
                } else {
                    count_prog_ac_first_freqs(
                        &comp_blocks[comp_idx],
                        stride_bw,
                        active_bw,
                        active_bh,
                        scan,
                        restart_interval,
                        level,
                        &mut freqs,
                        &mut ac_first_masks,
                    );
                    if scan.al == 2 && scan.ss == 1 {
                        cached_al2_comp = Some(comp_idx);
                    }
                }
                let ac_spec = optimize_huffman_table(&freqs);
                reserve_out_bounded(out, 21 + ac_spec.values.len(), max_out_len)?;
                write_dht_marker(out, 1, ac_tbl_no, &ac_spec);
                HuffEncodeTable::from_spec(&ac_spec).expect("valid optimized AC table")
            } else {
                fixed_ac[usize::from(ac_tbl_no)]
                    .clone()
                    .expect("base progressive AC table")
            };
            reserve_out_bounded(out, sos_len, max_out_len)?;
            write_sos_marker(out, frame, scan);
            encode_prog_ac_first_write(
                &comp_blocks[comp_idx],
                stride_bw,
                active_bw,
                active_bh,
                scan,
                restart_interval,
                &enc,
                !emit_tables.huff,
                emit_tables.huff.then_some(ac_first_masks.as_slice()),
                level,
                out,
                max_out_len,
            )?;
        } else {
            // AC refinement scan (non-interleaved, 1 component).
            let comp_idx = scan.components[0].comp_idx;
            let comp = &frame.components[comp_idx];
            let cw =
                (usize::from(frame.width) * usize::from(comp.h_samp)).div_ceil(usize::from(max_h));
            let ch =
                (usize::from(frame.height) * usize::from(comp.v_samp)).div_ceil(usize::from(max_v));
            let active_bw = cw.div_ceil(8);
            let active_bh = ch.div_ceil(8);
            let stride_bw = comp_block_dims[comp_idx].0;
            let ac_tbl_no = scan.components[0].ac_tbl_no;

            let enc = if emit_tables.huff {
                let mut freqs = [0u64; 257];
                count_prog_ac_refine_freqs(
                    &comp_blocks[comp_idx],
                    stride_bw,
                    active_bw,
                    active_bh,
                    scan,
                    restart_interval,
                    level,
                    &mut freqs,
                    &mut ac_refine_masks,
                );
                let ac_spec = optimize_huffman_table(&freqs);
                reserve_out_bounded(out, 21 + ac_spec.values.len(), max_out_len)?;
                write_dht_marker(out, 1, ac_tbl_no, &ac_spec);
                HuffEncodeTable::from_spec(&ac_spec).expect("valid optimized AC table")
            } else {
                fixed_ac[usize::from(ac_tbl_no)]
                    .clone()
                    .expect("base progressive AC table")
            };
            reserve_out_bounded(out, sos_len, max_out_len)?;
            write_sos_marker(out, frame, scan);
            encode_prog_ac_refine(
                &comp_blocks[comp_idx],
                stride_bw,
                active_bw,
                active_bh,
                scan,
                restart_interval,
                Some(&enc),
                !emit_tables.huff,
                None,
                None,
                emit_tables.huff.then_some(ac_refine_masks.as_slice()),
                &mut eob_refine_bits,
                level,
                out,
                max_out_len,
            )?;
        }
    }

    Ok(())
}

/// Compute maximum representable EOB run length supported by an AC encode table.
fn max_supported_eobrun(enc: &HuffEncodeTable) -> usize {
    let mut max_n = 0u8;
    for n in 1..=14u8 {
        if enc.lookup(n << 4).1 > 0 {
            max_n = n;
        } else {
            break;
        }
    }
    ((2usize << max_n) - 1).min(0x7FFF)
}

#[allow(clippy::too_many_arguments)]
fn count_prog_dc_first_freqs(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    freqs: &mut [[u64; 257]; 2],
) {
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = scan_mcu_dims(frame, scan, interleaved_mcus_x, interleaved_mcus_y);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);
    let al = scan.al;
    let mut prev_dc = [0i32; 4];
    let mut mcu_idx = 0usize;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let comp = &frame.components[sc.comp_idx];
                let bw = comp_block_dims[sc.comp_idx].0;
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };
                let slot = usize::from(sc.dc_tbl_no).min(1);
                let comp_blk = &comp_blocks[sc.comp_idx];
                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        let dc_shifted = i32::from(comp_blk[by * bw + bx][0] >> al);
                        let diff = dc_shifted - prev_dc[sc_pos];
                        prev_dc[sc_pos] = dc_shifted;
                        let (cat, _) = BitWriter::cat_extra_dct_fast(diff);
                        freqs[slot][usize::from(cat)] += 1;
                    }
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i32; 4];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_prog_dc_first(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    enc: &[&HuffEncodeTable; 2],
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = scan_mcu_dims(frame, scan, interleaved_mcus_x, interleaved_mcus_y);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);
    let al = scan.al;

    let mut writer = BitWriter::new_bounded(out, max_out_len);
    let mut bc = writer.write_cache();
    let mut prev_dc = [0i32; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let comp = &frame.components[sc.comp_idx];
                let bw = comp_block_dims[sc.comp_idx].0;
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };
                let slot = usize::from(sc.dc_tbl_no).min(1);
                let comp_blk = &comp_blocks[sc.comp_idx];
                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        // Arithmetic right shift aligns two's-complement DC precision for later refinement.
                        let dc_shifted = i32::from(comp_blk[by * bw + bx][0] >> al);
                        let diff = dc_shifted - prev_dc[sc_pos];
                        prev_dc[sc_pos] = dc_shifted;
                        let (cat, extra) = BitWriter::cat_extra_dct_fast(diff);
                        writer.write_huff_and_bits_cached(&mut bc, enc[slot], cat, extra, cat)?;
                    }
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i32; 4];
                writer.commit_cache(bc);
                writer.emit_restart(rst_num)?;
                bc = writer.write_cache();
                rst_num = (rst_num + 1) & 7;
            }
        }
    }
    writer.commit_cache(bc);
    writer.flush_ones()
}

#[allow(clippy::too_many_arguments)]
fn encode_prog_dc_refine(
    comp_blocks: &[Vec<[i16; 64]>],
    comp_block_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = scan_mcu_dims(frame, scan, interleaved_mcus_x, interleaved_mcus_y);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);
    let al = scan.al;

    let mut writer = BitWriter::new_bounded(out, max_out_len);
    let mut bc = writer.write_cache();
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for sc in &scan.components {
                let comp = &frame.components[sc.comp_idx];
                let bw = comp_block_dims[sc.comp_idx].0;
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };
                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        let bit = ((comp_blocks[sc.comp_idx][by * bw + bx][0] >> al) & 1) as u16;
                        writer.write_bits_cached(&mut bc, bit, 1)?;
                    }
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                writer.commit_cache(bc);
                writer.emit_restart(rst_num)?;
                bc = writer.write_cache();
                rst_num = (rst_num + 1) & 7;
            }
        }
    }
    writer.commit_cache(bc);
    writer.flush_ones()
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn count_prog_ac_first_freqs_inner<const CACHED: bool>(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    ss: usize,
    se: usize,
    al: u8,
    ri: usize,
    freqs: &mut [u64; 257],
    cache_out: &mut [u64],
) {
    let total_mcus = active_bw * active_bh;
    let hi_mask = if se == 63 {
        !0u64
    } else {
        (1u64 << (se + 1)) - 1
    };
    let band_mask = hi_mask ^ ((1u64 << ss) - 1);
    let se_bit = 1u64 << se;
    let mut eobrun = 0usize;
    let mut mcu_idx = 0usize;
    let flush_eob_freq = |eobrun: &mut usize, f: &mut [u64; 257]| {
        if *eobrun > 0 {
            let n_bits = (usize::BITS - (*eobrun).leading_zeros() - 1) as usize;
            f[n_bits << 4] += 1;
            *eobrun = 0;
        }
    };
    for by in 0..active_bh {
        let blk_row = &blocks[by * stride_bw..by * stride_bw + active_bw];
        let mask_row = &mut cache_out[by * active_bw..(by + 1) * active_bw];
        for (bx, block) in blk_row.iter().enumerate() {
            let mut mask = if CACHED {
                mask_row[bx] & band_mask
            } else {
                let full_m = nz_mask_thresh_64(block, al);
                mask_row[bx] = full_m;
                full_m & band_mask
            };
            if mask == 0 {
                eobrun += 1;
                if eobrun >= 0x7FFF {
                    flush_eob_freq(&mut eobrun, freqs);
                }
            } else {
                flush_eob_freq(&mut eobrun, freqs);
                let mut prev_k = ss as u32;
                let trailing_zero = (mask & se_bit) == 0;
                while mask != 0 {
                    let k = mask.trailing_zeros();
                    let mut r = k - prev_k;
                    prev_k = k + 1;
                    mask &= mask - 1;
                    while r >= 16 {
                        freqs[0xF0] += 1;
                        r -= 16;
                    }
                    let mag = i32::from(block[k as usize].abs()) >> al;
                    let (cat, _) = BitWriter::cat_extra_dct_fast(mag);
                    freqs[((r as usize) << 4) | usize::from(cat)] += 1;
                }
                if trailing_zero {
                    eobrun += 1;
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                flush_eob_freq(&mut eobrun, freqs);
            }
        }
    }
    flush_eob_freq(&mut eobrun, freqs);
}

#[allow(clippy::too_many_arguments)]
fn count_prog_ac_first_freqs(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    scan: &ScanHeader,
    restart_interval: u16,
    level: SimdLevel,
    freqs: &mut [u64; 257],
    cache_out: &mut Vec<u64>,
) {
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;
    let total_mcus = active_bw * active_bh;
    let ri = usize::from(restart_interval);
    cache_out.clear();
    cache_out.resize(total_mcus, 0);
    dispatch_fast_ctx_with_level(
        level,
        (freqs, cache_out.as_mut_slice()),
        |(f, c)| {
            count_prog_ac_first_freqs_inner::<false>(
                blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, f, c,
            );
        },
        |(f, c)| {
            count_prog_ac_first_freqs_inner::<false>(
                blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, f, c,
            );
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn count_prog_ac_first_freqs_cached(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    scan: &ScanHeader,
    restart_interval: u16,
    cached_masks: &[u64],
    freqs: &mut [u64; 257],
) {
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;
    let ri = usize::from(restart_interval);
    let total_mcus = active_bw * active_bh;
    let hi_mask = if se == 63 {
        !0u64
    } else {
        (1u64 << (se + 1)) - 1
    };
    let band_mask = hi_mask ^ ((1u64 << ss) - 1);
    let se_bit = 1u64 << se;
    let mut eobrun = 0usize;
    let mut mcu_idx = 0usize;
    let flush_eob_freq = |eobrun: &mut usize, f: &mut [u64; 257]| {
        if *eobrun > 0 {
            let n_bits = (usize::BITS - (*eobrun).leading_zeros() - 1) as usize;
            f[n_bits << 4] += 1;
            *eobrun = 0;
        }
    };
    for by in 0..active_bh {
        let blk_row = &blocks[by * stride_bw..by * stride_bw + active_bw];
        let mask_row = &cached_masks[by * active_bw..(by + 1) * active_bw];
        for (bx, block) in blk_row.iter().enumerate() {
            let mut mask = mask_row[bx] & band_mask;
            if mask == 0 {
                eobrun += 1;
                if eobrun >= 0x7FFF {
                    flush_eob_freq(&mut eobrun, freqs);
                }
            } else {
                flush_eob_freq(&mut eobrun, freqs);
                let mut prev_k = ss as u32;
                let trailing_zero = (mask & se_bit) == 0;
                while mask != 0 {
                    let k = mask.trailing_zeros();
                    let mut r = k - prev_k;
                    prev_k = k + 1;
                    mask &= mask - 1;
                    while r >= 16 {
                        freqs[0xF0] += 1;
                        r -= 16;
                    }
                    let mag = i32::from(block[k as usize].abs()) >> al;
                    let (cat, _) = BitWriter::cat_extra_dct_fast(mag);
                    freqs[((r as usize) << 4) | usize::from(cat)] += 1;
                }
                if trailing_zero {
                    eobrun += 1;
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                flush_eob_freq(&mut eobrun, freqs);
            }
        }
    }
    flush_eob_freq(&mut eobrun, freqs);
}

#[allow(clippy::too_many_arguments)]
fn encode_prog_ac_first_write(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    scan: &ScanHeader,
    restart_interval: u16,
    enc: &HuffEncodeTable,
    fixed_table: bool,
    cached_in: Option<&[u64]>,
    level: SimdLevel,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;
    let max_eob = if fixed_table {
        max_supported_eobrun(enc)
    } else {
        0x7FFF
    };
    dispatch_fast_ctx_with_level(
        level,
        out,
        |out| {
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            writer.write_prog_ac_first_scan(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                enc,
                cached_in,
            )
        },
        |out| {
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            writer.write_prog_ac_first_scan(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                enc,
                cached_in,
            )
        },
    )
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn count_prog_ac_refine_freqs_inner(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    ss: usize,
    se: usize,
    al: u8,
    ri: usize,
    max_eob: usize,
    freqs: &mut [u64; 257],
    cache_out: Option<&mut [(u64, u64)]>,
) {
    let total_mcus = active_bw * active_bh;
    let hi_mask = if se == 63 {
        !0u64
    } else {
        (1u64 << (se + 1)) - 1
    };
    let band_mask = hi_mask ^ ((1u64 << ss) - 1);
    let mut eobrun = 0usize;
    let mut mcu_idx = 0usize;
    let flush_eob_freq = |eobrun: &mut usize, f: &mut [u64; 257]| {
        if *eobrun > 0 {
            let n_bits = (usize::BITS - (*eobrun).leading_zeros() - 1) as usize;
            f[n_bits << 4] += 1;
            *eobrun = 0;
        }
    };
    let mut cache_opt = cache_out;
    for by in 0..active_bh {
        let blk_row = &blocks[by * stride_bw..by * stride_bw + active_bw];
        let mut mask_row = cache_opt
            .as_deref_mut()
            .map(|c| &mut c[by * active_bw..(by + 1) * active_bw]);
        for (bx, block) in blk_row.iter().enumerate() {
            let (nm_all, rm_all) = refine_masks_64(block, al);
            let mut new_m = nm_all & band_mask;
            let ref_m = rm_all & band_mask;
            if let Some(ref mut mr) = mask_row {
                mr[bx] = (new_m, ref_m);
            }
            if new_m == 0 {
                eobrun += 1;
                if eobrun >= max_eob {
                    flush_eob_freq(&mut eobrun, freqs);
                }
            } else {
                flush_eob_freq(&mut eobrun, freqs);
                let eob_pos = new_m.ilog2() as usize;
                let mut rem_zeros = !(new_m | ref_m) & band_mask & ((1u64 << eob_pos) - 1);
                while new_m != 0 {
                    let k = new_m.trailing_zeros();
                    new_m &= new_m - 1;
                    let low_mask = (1u64 << k) - 1;
                    let zeros = (rem_zeros & low_mask).count_ones();
                    rem_zeros &= !low_mask;
                    freqs[0xF0] += u64::from(zeros >> 4);
                    freqs[(((zeros & 15) as usize) << 4) | 1] += 1;
                }
                if eob_pos < se {
                    eobrun += 1;
                }
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                flush_eob_freq(&mut eobrun, freqs);
            }
        }
    }
    flush_eob_freq(&mut eobrun, freqs);
}

#[allow(clippy::too_many_arguments)]
fn count_prog_ac_refine_freqs(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    scan: &ScanHeader,
    restart_interval: u16,
    level: SimdLevel,
    freqs: &mut [u64; 257],
    cache_out: &mut Vec<(u64, u64)>,
) {
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;
    let total_mcus = active_bw * active_bh;
    let ri = usize::from(restart_interval);
    cache_out.clear();
    cache_out.resize(total_mcus, (0, 0));
    dispatch_fast_ctx_with_level(
        level,
        (freqs, cache_out.as_mut_slice()),
        |(f, c)| {
            count_prog_ac_refine_freqs_inner(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                ri,
                0x7FFF,
                f,
                Some(c),
            );
        },
        |(f, c)| {
            count_prog_ac_refine_freqs_inner(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                ri,
                0x7FFF,
                f,
                Some(c),
            );
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_prog_ac_refine(
    blocks: &[[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    scan: &ScanHeader,
    restart_interval: u16,
    enc: Option<&HuffEncodeTable>,
    fixed_table: bool,
    freq_out: Option<&mut [u64; 257]>,
    mut cache_out: Option<&mut Vec<(u64, u64)>>,
    cached_in: Option<&[(u64, u64)]>,
    eob_refine_bits: &mut Vec<(u64, u8)>,
    level: SimdLevel,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;
    let total_mcus = active_bw * active_bh;
    let ri = usize::from(restart_interval);
    let max_eob = if fixed_table && let Some(tbl) = enc {
        max_supported_eobrun(tbl)
    } else {
        0x7FFF
    };

    if let Some(freqs) = freq_out {
        if let Some(ref mut cache) = cache_out {
            cache.clear();
            cache.resize(total_mcus, (0, 0));
        }
        let cache_slice = cache_out.map(Vec::as_mut_slice);
        dispatch_fast_ctx_with_level(
            level,
            (freqs, cache_slice),
            |(f, c)| {
                count_prog_ac_refine_freqs_inner(
                    blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, max_eob, f, c,
                );
            },
            |(f, c)| {
                count_prog_ac_refine_freqs_inner(
                    blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, max_eob, f, c,
                );
            },
        );
    }

    let Some(tbl) = enc else {
        return Ok(());
    };
    dispatch_fast_ctx_with_level(
        level,
        (out, eob_refine_bits),
        |(out, eob_scratch)| {
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            writer.write_prog_ac_refine_scan(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                cached_in,
                eob_scratch,
            )
        },
        |(out, eob_scratch)| {
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            writer.write_prog_ac_refine_scan(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                cached_in,
                eob_scratch,
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prog_ac_refine_partial_spectral_band_covered() {
        let mut blk0 = [0i16; 64];
        blk0[1] = 2; // newly nonzero at bit al=1
        blk0[2] = 6; // already nonzero in higher pass (bit 2 set)
        let mut blk1 = [0i16; 64];
        blk1[3] = -2;
        let blocks = vec![blk0, blk1];
        let scan = ScanHeader {
            components: vec![ScanComponentSpec {
                comp_idx: 0,
                dc_tbl_no: 0,
                ac_tbl_no: 0,
            }],
            ss: 1,
            se: 5,
            ah: 2,
            al: 1,
        };
        let mut freqs = [0u64; 257];
        let mut masks = Vec::new();
        let mut dummy = Vec::new();
        let mut eob_scratch = Vec::new();
        encode_prog_ac_refine(
            &blocks,
            2,
            2,
            1,
            &scan,
            1,
            None,
            false,
            Some(&mut freqs),
            Some(&mut masks),
            None,
            &mut eob_scratch,
            SimdLevel::detect(),
            &mut dummy,
            usize::MAX,
        )
        .unwrap();
        let spec = optimize_huffman_table(&freqs);
        let enc = HuffEncodeTable::from_spec(&spec).unwrap();
        let mut out = Vec::new();
        encode_prog_ac_refine(
            &blocks,
            2,
            2,
            1,
            &scan,
            1,
            Some(&enc),
            false,
            None,
            None,
            Some(&masks),
            &mut eob_scratch,
            SimdLevel::detect(),
            &mut out,
            usize::MAX,
        )
        .unwrap();
        assert!(!out.is_empty());

        // Exercise freq_out without cache_out in both count_prog_ac_first_freqs and encode_prog_ac_refine.
        let level = SimdLevel::detect();
        let mut dummy_freqs = [0u64; 257];
        encode_prog_ac_refine(
            &blocks,
            2,
            2,
            1,
            &scan,
            1,
            None,
            false,
            Some(&mut dummy_freqs),
            None,
            None,
            &mut eob_scratch,
            level,
            &mut dummy,
            usize::MAX,
        )
        .unwrap();
        let first_scan = ScanHeader {
            components: scan.components.clone(),
            ss: 1,
            se: 5,
            ah: 0,
            al: 2,
        };
        let mut first_freqs = [0u64; 257];
        let mut first_cache = Vec::new();
        count_prog_ac_first_freqs(
            &blocks,
            2,
            2,
            1,
            &first_scan,
            1,
            level,
            &mut first_freqs,
            &mut first_cache,
        );
        assert!(first_freqs[0] > 0);

        let mut out_uncached = Vec::new();
        encode_prog_ac_refine(
            &blocks,
            2,
            2,
            1,
            &scan,
            1,
            Some(&enc),
            false,
            None,
            None,
            None,
            &mut eob_scratch,
            level,
            &mut out_uncached,
            usize::MAX,
        )
        .unwrap();
        assert!(!out_uncached.is_empty());
        let first_spec = optimize_huffman_table(&first_freqs);
        let first_enc = HuffEncodeTable::from_spec(&first_spec).unwrap();
        let mut out_first = Vec::new();
        encode_prog_ac_first_write(
            &blocks,
            2,
            2,
            1,
            &first_scan,
            1,
            &first_enc,
            false,
            None,
            level,
            &mut out_first,
            usize::MAX,
        )
        .unwrap();
        assert!(!out_first.is_empty());
    }

    #[test]
    fn encode_workspace_reuses_tables_and_buffers_across_strips() {
        let mut cfg = EncodeConfig::new(16, 16, ColorSpace::YCbCr);
        cfg.optimize_huffman = false;
        let rgb = vec![120u8; 16 * 16 * 3];
        let ext = encode_tables_only(&cfg, TablesMode::BOTH)
            .and_then(|b| crate::markers::parse_tables_stream(&b))
            .unwrap();
        let mut ws = EncodeWorkspace::new();
        let mut out1 = Vec::new();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &cfg,
            Some(&ext),
            TablesMode::NONE,
            &mut ws,
            &mut out1,
        )
        .unwrap();
        // Second call with matching config + external tables reuses cached tables.
        let mut out2 = Vec::new();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &cfg,
            Some(&ext),
            TablesMode::NONE,
            &mut ws,
            &mut out2,
        )
        .unwrap();
        assert_eq!(out1, out2);

        // Changing quality or external tables vs None triggers rebuild cleanly; clear resets all buffers.
        cfg.quality = 80;
        let mut out3 = Vec::new();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut out3,
        )
        .unwrap();
        assert!(!out3.is_empty());
        ws.clear();
        assert!(ws.prepared.is_none());
    }

    fn parse_emitted_header_tables(jpeg: &[u8]) -> Tables {
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        let mut tables_only = vec![0xFF, 0xD8];
        let mut pos = 2usize;
        while pos < jpeg.len() {
            while pos < jpeg.len() && jpeg[pos] == 0xFF {
                pos += 1;
            }
            assert!(pos < jpeg.len(), "truncated marker in header");
            let marker = jpeg[pos];
            pos += 1;
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
                continue;
            }
            if marker == 0xDA || marker == 0xD9 {
                tables_only.extend_from_slice(&[0xFF, 0xD9]);
                return crate::markers::parse_tables_stream(&tables_only).unwrap();
            }
            let seg_len = usize::from(u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]));
            if matches!(marker, 0xDB | 0xC4 | 0xDD) {
                tables_only.push(0xFF);
                tables_only.push(marker);
                tables_only.extend_from_slice(&jpeg[pos..pos + seg_len]);
            }
            pos += seg_len;
        }
        panic!("missing SOS/EOI marker in encoded JPEG");
    }

    #[test]
    fn encode_workspace_rebuilds_prepared_tables_on_colorspace_and_restart_changes() {
        let w = 16usize;
        let h = 16usize;
        let gray: Vec<u8> = (0..w * h).map(|i| ((i * 13) & 0xFF) as u8).collect();
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 17) & 0xFF) as u8).collect();
        let ycck: Vec<u8> = (0..w * h * 4).map(|i| ((i * 23) & 0xFF) as u8).collect();

        // 1. Grayscale -> YCbCr / Ycck in Baseline and Progressive (with/without opt_huff).
        for mode in [EncodingMode::Baseline, EncodingMode::Progressive] {
            for optimize_huffman in [false, true] {
                let mut ws = EncodeWorkspace::new();
                let mut out = Vec::new();

                let mut g_cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::Grayscale);
                g_cfg.mode = mode;
                g_cfg.optimize_huffman = optimize_huffman;
                out.clear();
                encode_with_tables_workspace_u8_into(
                    &gray,
                    &g_cfg,
                    None,
                    TablesMode::BOTH,
                    &mut ws,
                    &mut out,
                )
                .unwrap();
                let dec_g = crate::decode::decode(&out).unwrap();
                assert_eq!(
                    (dec_g.width, dec_g.height, dec_g.color_space),
                    (16, 16, ColorSpace::Grayscale)
                );

                let mut ycbcr_cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr);
                ycbcr_cfg.mode = mode;
                ycbcr_cfg.optimize_huffman = optimize_huffman;
                out.clear();
                encode_with_tables_workspace_u8_into(
                    &rgb,
                    &ycbcr_cfg,
                    None,
                    TablesMode::BOTH,
                    &mut ws,
                    &mut out,
                )
                .unwrap();
                let dec_rgb = crate::decode::decode(&out).unwrap();
                assert_eq!(
                    (
                        dec_rgb.width,
                        dec_rgb.height,
                        dec_rgb.samples.as_u8().unwrap().len()
                    ),
                    (16, 16, w * h * 3)
                );

                // Reset back to Grayscale then switch to Ycck on the same workspace.
                out.clear();
                encode_with_tables_workspace_u8_into(
                    &gray,
                    &g_cfg,
                    None,
                    TablesMode::BOTH,
                    &mut ws,
                    &mut out,
                )
                .unwrap();
                let mut ycck_cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::Ycck);
                ycck_cfg.mode = mode;
                ycck_cfg.optimize_huffman = optimize_huffman;
                out.clear();
                encode_with_tables_workspace_u8_into(
                    &ycck,
                    &ycck_cfg,
                    None,
                    TablesMode::BOTH,
                    &mut ws,
                    &mut out,
                )
                .unwrap();
                let dec_ycck = crate::decode::decode(&out).unwrap();
                assert_eq!(
                    (
                        dec_ycck.width,
                        dec_ycck.height,
                        dec_ycck.samples.as_u8().unwrap().len()
                    ),
                    (16, 16, w * h * 4)
                );
            }
        }

        // 2. YCbCr -> Grayscale must NOT leak chroma DQT/DHT slot 1 into Grayscale output.
        let mut ws = EncodeWorkspace::new();
        let mut out = Vec::new();
        let mut ycbcr_cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::YCbCr);
        ycbcr_cfg.optimize_huffman = false;
        encode_with_tables_workspace_u8_into(
            &rgb,
            &ycbcr_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        let ycbcr_hdr = parse_emitted_header_tables(&out);
        assert!(ycbcr_hdr.quant[1].is_some());
        assert!(ycbcr_hdr.dc_huff[1].is_some());
        assert!(ycbcr_hdr.ac_huff[1].is_some());

        let mut gray_cfg = EncodeConfig::new(w as u32, h as u32, ColorSpace::Grayscale);
        gray_cfg.optimize_huffman = false;
        out.clear();
        encode_with_tables_workspace_u8_into(
            &gray,
            &gray_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        let gray_hdr = parse_emitted_header_tables(&out);
        assert!(gray_hdr.quant[1].is_none());
        assert!(gray_hdr.dc_huff[1].is_none());
        assert!(gray_hdr.ac_huff[1].is_none());
        let dec_gray = crate::decode::decode(&out).unwrap();
        assert_eq!(dec_gray.samples.as_u8().unwrap().len(), w * h);

        // 3. Config restart_interval changes & external_tables.restart_interval changes invalidate cache.
        ycbcr_cfg.restart_interval = 2;
        out.clear();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &ycbcr_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        assert_eq!(parse_emitted_header_tables(&out).restart_interval, Some(2));
        assert_eq!(
            ws.prepared.as_ref().unwrap().tables.restart_interval,
            Some(2)
        );
        assert_eq!(
            crate::decode::decode(&out)
                .unwrap()
                .samples
                .as_u8()
                .unwrap()
                .len(),
            w * h * 3
        );

        ycbcr_cfg.restart_interval = 0;
        let ext1 = Tables {
            restart_interval: Some(1),
            ..Tables::default()
        };
        out.clear();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &ycbcr_cfg,
            Some(&ext1),
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        assert_eq!(
            ws.prepared.as_ref().unwrap().tables.restart_interval,
            Some(1)
        );

        let ext2 = Tables {
            restart_interval: Some(3),
            ..Tables::default()
        };
        out.clear();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &ycbcr_cfg,
            Some(&ext2),
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        assert_eq!(
            ws.prepared.as_ref().unwrap().tables.restart_interval,
            Some(3)
        );

        out.clear();
        encode_with_tables_workspace_u8_into(
            &rgb,
            &ycbcr_cfg,
            None,
            TablesMode::BOTH,
            &mut ws,
            &mut out,
        )
        .unwrap();
        assert_eq!(parse_emitted_header_tables(&out).restart_interval, None);
        assert_eq!(ws.prepared.as_ref().unwrap().tables.restart_interval, None);
    }
}
