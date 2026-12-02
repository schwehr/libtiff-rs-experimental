// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! JPEG decoder supporting 8-bit/12-bit Baseline (`SOF0`), Extended Sequential (`SOF1`),
//! Progressive (`SOF2`), Lossless (`SOF3`), streaming MCU-row sequential decode, raw planar/MCU
//! output, restart resync, lenient recovery, and `JPEGTables`.

use std::borrow::Cow;
use std::sync::OnceLock;

use tiff_simd::jpeg_simd::{
    jpeg_ycbcr_to_rgb_planar_with_level, upsample_h1v2_fancy_row_with_level,
    upsample_h2v1_fancy_row_with_level, upsample_h2v2_fancy_row_with_level,
};
use tiff_simd::{SimdLevel, dispatch_fast_ctx_with_level};

use crate::color::{
    ColorSpace, upsample_h1v2_fancy_row_u16, upsample_h2v1_fancy_row_u16,
    upsample_h2v2_fancy_row_u16, upsample_plane_u8, upsample_plane_u16,
    ycbcr_planes_to_rgb_12_unchecked, ycck_planes_to_cmyk_8_unchecked,
    ycck_planes_to_cmyk_12_unchecked,
};
use crate::dct::{
    dequantize_idct_8bit_zigzag_strided_inlined, dequantize_idct_12bit_zigzag,
    idct_8bit_dc_only_strided, idct_8bit_natural_sparse_strided,
    idct_8bit_natural_sparse_strided_inlined, idct_12bit_dc_only_strided,
    idct_12bit_natural_sparse_strided,
};
use crate::error::{JpegError, Result, try_vec};
use crate::huffman::{BitReader, HuffDecodeTable, nz_mask_64};
use crate::lossless::{decode_lossless_scan, decode_lossless_u8_interleaved};
use crate::markers::{
    AdobeInfo, ComponentSpec, FrameHeader, HuffTableSpec, JfifInfo, MARKER_APP0, MARKER_APP14,
    MARKER_APP15, MARKER_COM, MARKER_DHP, MARKER_DHT, MARKER_DNL, MARKER_DQT, MARKER_DRI,
    MARKER_EOI, MARKER_EXP, MARKER_RST0, MARKER_RST7, MARKER_SOF5, MARKER_SOF15, MARKER_SOI,
    MARKER_SOS, MARKER_TEM, MarkerReader, QuantTable, STD_AC_CHROMA_BITS, STD_AC_CHROMA_VALS,
    STD_AC_LUMA_BITS, STD_AC_LUMA_VALS, STD_DC_CHROMA_BITS, STD_DC_CHROMA_VALS, STD_DC_LUMA_BITS,
    STD_DC_LUMA_VALS, ScanHeader, SofKind, Tables, ZIGZAG_TO_NATURAL, parse_app0_jfif,
    parse_app14_adobe, parse_dht, parse_dqt_with_strict, parse_dri, parse_sof, parse_sos,
    parse_tables_stream,
};

type HuffDecSet = [Option<HuffDecodeTable>; 4];

/// Resource limits and behavioral options for JPEG decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Maximum permitted image width in pixels (default `65500`).
    pub max_width: u32,
    /// Maximum permitted image height in pixels (default `65500`).
    pub max_height: u32,
    /// Maximum permitted pixel count `width * height` (default `268_435_456`).
    pub max_pixels: usize,
    /// Maximum permitted total internal buffer allocation in bytes (default `512 MiB`).
    pub max_memory_bytes: usize,
    /// Maximum permitted component count in `SOF` (default `10`).
    pub max_components: usize,
    /// Maximum permitted `SOS` scans per image (default `256`).
    pub max_scans: usize,
    /// Enable triangle/bilinear chroma upsampling (`do_fancy_upsampling`, default `true`).
    pub fancy_upsampling: bool,
    /// If `true`, return an error on missing/misplaced `RSTn` instead of resynchronizing.
    pub strict_restart: bool,
    /// Strict conformance mode (default `false` matching `libjpeg` / `tif_jpeg.c`).
    ///
    /// When `false`, supplies ITU-T T.81 Annex K standard Huffman tables when a DCT scan
    /// references an unpopulated `DHT` slot (e.g. MJPEG), tolerates `k > 63` spectral overflow
    /// and zero `DQT` entries cleanly, and zero-fills truncated scans while incrementing `warnings`.
    pub strict: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            max_width: 65500,
            max_height: 65500,
            max_pixels: 256 * 1024 * 1024,
            max_memory_bytes: 512 * 1024 * 1024,
            max_components: 10,
            max_scans: 256,
            fancy_upsampling: true,
            strict_restart: false,
            strict: false,
        }
    }
}

/// Decoded sample buffer distinguishing 8-bit (`U8`) and `9..=16`-bit (`U16`) output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleBuffer {
    /// 8-bit samples (`precision <= 8`).
    U8(Vec<u8>),
    /// 9..=16-bit samples (`precision > 8`).
    U16(Vec<u16>),
}

impl SampleBuffer {
    /// Borrow 8-bit samples if [`SampleBuffer::U8`].
    #[must_use]
    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v),
            Self::U16(_) => None,
        }
    }

    /// Borrow 16-bit samples if [`SampleBuffer::U16`].
    #[must_use]
    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::U16(v) => Some(v),
            Self::U8(_) => None,
        }
    }
}

/// Parsed JPEG header metadata returned by [`decode_header`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageHeader {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Sample precision in bits (`2..=16`).
    pub precision: u8,
    /// Coding process (`SOF0`, `SOF1`, `SOF2`, or `SOF3`).
    pub sof_kind: SofKind,
    /// Inferred JPEG color space from `JFIF`/`Adobe`/component IDs.
    pub color_space: ColorSpace,
    /// Component definitions from `SOF`.
    pub components: Vec<ComponentSpec>,
    /// Optional JFIF `APP0` metadata.
    pub jfif: Option<JfifInfo>,
    /// Optional Adobe `APP14` metadata.
    pub adobe: Option<AdobeInfo>,
    /// Restart interval in MCUs (`0` if unset).
    pub restart_interval: u16,
}

/// Fully decoded JPEG image (color-converted and upsampled to interleaved pixels).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Sample precision in bits (`2..=16`).
    pub precision: u8,
    /// Output color space (`Grayscale`, `Rgb`, `Cmyk`, or `Unknown`).
    pub color_space: ColorSpace,
    /// Source JPEG color space prior to YCbCr/YCCK conversion.
    pub jpeg_color_space: ColorSpace,
    /// Coding process (`SOF0`, `SOF1`, `SOF2`, or `SOF3`).
    pub sof_kind: SofKind,
    /// Component definitions from `SOF`.
    pub components: Vec<ComponentSpec>,
    /// Optional JFIF `APP0` metadata.
    pub jfif: Option<JfifInfo>,
    /// Optional Adobe `APP14` metadata.
    pub adobe: Option<AdobeInfo>,
    /// Restart interval in MCUs (`0` if unset).
    pub restart_interval: u16,
    /// Number of permissive restart-marker resynchronizations performed.
    pub restart_resyncs: usize,
    /// Number of non-fatal lenient warnings (truncated scans, Annex K DHT fallback, zero DQT, etc.).
    pub warnings: usize,
    /// Interleaved pixel data (`width * height * components`).
    pub samples: SampleBuffer,
}

/// Decoded raw downsampled component planes (no upsampling or color conversion).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRawPlanar {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Sample precision in bits (`2..=16`).
    pub precision: u8,
    /// Source JPEG color space.
    pub jpeg_color_space: ColorSpace,
    /// Coding process (`SOF0`, `SOF1`, `SOF2`, or `SOF3`).
    pub sof_kind: SofKind,
    /// Component definitions from `SOF`.
    pub components: Vec<ComponentSpec>,
    /// Downsampled `(width, height)` per component plane.
    pub plane_dims: Vec<(usize, usize)>,
    /// Number of permissive restart-marker resynchronizations performed.
    pub restart_resyncs: usize,
    /// Number of non-fatal lenient warnings encountered.
    pub warnings: usize,
    /// Raw downsampled component planes.
    pub planes: Vec<SampleBuffer>,
}

/// Decoded TIFF 6.0 §21 interleaved YCbCr MCU buffer (`[H*V Y, Cb, Cr]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRawMcu {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Sample precision in bits (`8` or `12`).
    pub precision: u8,
    /// Horizontal luma sampling factor `H`.
    pub h_samp: u8,
    /// Vertical luma sampling factor `V`.
    pub v_samp: u8,
    /// Number of permissive restart-marker resynchronizations performed.
    pub restart_resyncs: usize,
    /// Number of non-fatal lenient warnings encountered.
    pub warnings: usize,
    /// Interleaved YCbCr MCU samples.
    pub samples: SampleBuffer,
}

/// Standard ITU-T T.81 Annex K fallback decoder tables (`DC Luma`, `DC Chroma`, `AC Luma`, `AC Chroma`).
fn std_dct_huff_table(is_ac: bool, is_chroma: bool) -> &'static HuffDecodeTable {
    static DC_LUMA: OnceLock<HuffDecodeTable> = OnceLock::new();
    static DC_CHROMA: OnceLock<HuffDecodeTable> = OnceLock::new();
    static AC_LUMA: OnceLock<HuffDecodeTable> = OnceLock::new();
    static AC_CHROMA: OnceLock<HuffDecodeTable> = OnceLock::new();

    match (is_ac, is_chroma) {
        (false, false) => DC_LUMA.get_or_init(|| {
            HuffDecodeTable::from_spec_dc(&HuffTableSpec {
                bits: STD_DC_LUMA_BITS,
                values: STD_DC_LUMA_VALS.to_vec(),
            })
            .expect("valid STD_DC_LUMA")
        }),
        (false, true) => DC_CHROMA.get_or_init(|| {
            HuffDecodeTable::from_spec_dc(&HuffTableSpec {
                bits: STD_DC_CHROMA_BITS,
                values: STD_DC_CHROMA_VALS.to_vec(),
            })
            .expect("valid STD_DC_CHROMA")
        }),
        (true, false) => AC_LUMA.get_or_init(|| {
            HuffDecodeTable::from_spec(&HuffTableSpec {
                bits: STD_AC_LUMA_BITS,
                values: STD_AC_LUMA_VALS.to_vec(),
            })
            .expect("valid STD_AC_LUMA")
        }),
        (true, true) => AC_CHROMA.get_or_init(|| {
            HuffDecodeTable::from_spec(&HuffTableSpec {
                bits: STD_AC_CHROMA_BITS,
                values: STD_AC_CHROMA_VALS.to_vec(),
            })
            .expect("valid STD_AC_CHROMA")
        }),
    }
}

fn resolve_dct_huff_table<'a>(
    slot: u8,
    explicit: &'a [Option<HuffDecodeTable>; 4],
    is_ac: bool,
    strict: bool,
    warnings: &mut usize,
) -> Result<&'a HuffDecodeTable> {
    if let Some(tbl) = &explicit[usize::from(slot)] {
        return Ok(tbl);
    }
    if strict {
        return Err(JpegError::MissingTables(if is_ac {
            "missing AC Huffman table"
        } else {
            "missing DC Huffman table"
        }));
    }
    *warnings += 1;
    Ok(std_dct_huff_table(is_ac, slot != 0))
}

/// Parse only the image frame headers up to the first `SOS` without decoding entropy data.
pub fn decode_header(data: &[u8], options: &DecodeOptions) -> Result<ImageHeader> {
    let parsed = parse_until_sof_or_sos(data, None, options, true)?;
    let frame = parsed
        .frame
        .ok_or(JpegError::InvalidSof("missing SOF marker"))?;
    let color_space = infer_color_space(&frame, parsed.jfif, parsed.adobe);
    Ok(ImageHeader {
        width: u32::from(frame.width),
        height: u32::from(frame.height),
        precision: frame.precision,
        sof_kind: frame.kind,
        color_space,
        components: frame.components,
        jfif: parsed.jfif,
        adobe: parsed.adobe,
        restart_interval: parsed.tables.restart_interval.unwrap_or(0),
    })
}

/// Decode a complete standalone JPEG bitstream using default [`DecodeOptions`].
pub fn decode(data: &[u8]) -> Result<DecodedImage> {
    decode_with_options(data, &DecodeOptions::default())
}

/// Borrowed decoded JPEG output backed by a [`DecodeWorkspace`].
pub struct DecodedImageView<'a> {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Sample precision in bits (`2..=16`).
    pub precision: u8,
    /// Source JPEG color space prior to YCbCr/YCCK conversion.
    pub jpeg_color_space: ColorSpace,
    /// Number of decoded components (`1..=4`).
    pub component_count: usize,
    /// Maximum horizontal/vertical sampling factors `[max_h, max_v]`.
    pub max_sampling: [u8; 2],
    /// Borrowed 8-bit interleaved pixels (non-empty when `precision <= 8`).
    pub samples_u8: &'a [u8],
    /// Borrowed 16-bit interleaved pixels (non-empty when `precision > 8`).
    pub samples_u16: &'a [u16],
}

/// Reusable decode buffers and cached Huffman tables across multi-strip JPEG decodes.
#[derive(Default)]
pub struct DecodeWorkspace {
    out_u8: Vec<u8>,
    out_u16: Vec<u16>,
    strip_bufs: StreamingStripBufs<u8>,
    fast_bufs: [Vec<u8>; 8],
    has_huff_cache: bool,
    dc_specs: [Option<HuffTableSpec>; 4],
    ac_specs: [Option<HuffTableSpec>; 4],
    dc_dec: HuffDecSet,
    ac_dec: HuffDecSet,
}

#[inline]
fn reuse_vec<T: Copy>(v: &mut Vec<T>, len: usize, val: T) -> Result<()> {
    if v.capacity() < len {
        v.clear();
        v.try_reserve_exact(len)
            .map_err(|_| JpegError::LimitExceeded("buffer allocation failed"))?;
    } else {
        v.clear();
    }
    v.resize(len, val);
    Ok(())
}

#[inline]
fn huff_slot_eq(a: Option<&HuffTableSpec>, b: Option<&HuffTableSpec>) -> bool {
    a.map(|h| (h.bits, h.values.as_slice())) == b.map(|h| (h.bits, h.values.as_slice()))
}

impl DecodeWorkspace {
    /// Creates an empty reusable decode workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            out_u8: Vec::new(),
            out_u16: Vec::new(),
            strip_bufs: StreamingStripBufs::new(),
            fast_bufs: [const { Vec::new() }; 8],
            has_huff_cache: false,
            dc_specs: [None, None, None, None],
            ac_specs: [None, None, None, None],
            dc_dec: [None, None, None, None],
            ac_dec: [None, None, None, None],
        }
    }

    /// Invalidates cached Huffman decoder tables (e.g. when `TIFFTAG_JPEGTABLES` changes).
    pub fn reset_tables(&mut self) {
        self.has_huff_cache = false;
    }

    /// Clears scratch buffers and drops cached Huffman decoders, freeing retained allocations.
    pub fn clear(&mut self) {
        self.reset_tables();
        self.dc_dec = [None, None, None, None];
        self.ac_dec = [None, None, None, None];
        self.dc_specs = [None, None, None, None];
        self.ac_specs = [None, None, None, None];
        self.out_u8.clear();
        self.out_u8.shrink_to_fit();
        self.out_u16.clear();
        self.out_u16.shrink_to_fit();
        for b in &mut self.fast_bufs {
            b.clear();
            b.shrink_to_fit();
        }
        self.strip_bufs.clear();
    }

    fn ensure_huff_decoders(&mut self, tables: &Tables) -> Result<()> {
        if self.has_huff_cache
            && (0..4).all(|i| {
                huff_slot_eq(self.dc_specs[i].as_ref(), tables.dc_huff[i].as_ref())
                    && huff_slot_eq(self.ac_specs[i].as_ref(), tables.ac_huff[i].as_ref())
            })
        {
            return Ok(());
        }
        self.has_huff_cache = false;
        rebuild_huff_decoders(tables, &mut self.dc_dec, &mut self.ac_dec)?;
        for i in 0..4 {
            self.dc_specs[i].clone_from(&tables.dc_huff[i]);
            self.ac_specs[i].clone_from(&tables.ac_huff[i]);
        }
        self.has_huff_cache = true;
        Ok(())
    }
}

/// Decode a standalone or abbreviated JPEG bitstream into reusable workspace memory.
pub fn decode_with_workspace_view<'w>(
    data: &[u8],
    tables: Option<&Tables>,
    options: &DecodeOptions,
    ws: &'w mut DecodeWorkspace,
) -> Result<DecodedImageView<'w>> {
    let meta = decode_internal_ws(data, tables, options, ws)?;
    let max_h = meta.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = meta.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    Ok(DecodedImageView {
        width: meta.width,
        height: meta.height,
        precision: meta.precision,
        jpeg_color_space: meta.jpeg_color_space,
        component_count: meta.components.len(),
        max_sampling: [max_h, max_v],
        samples_u8: if meta.precision <= 8 { &ws.out_u8 } else { &[] },
        samples_u16: if meta.precision > 8 { &ws.out_u16 } else { &[] },
    })
}

/// Decode a standalone JPEG bitstream using caller-supplied [`DecodeOptions`].
pub fn decode_with_options(data: &[u8], options: &DecodeOptions) -> Result<DecodedImage> {
    decode_internal(data, None, options)
}

/// Decode an abbreviated JPEG bitstream using pre-parsed [`Tables`] (from `TIFFTAG_JPEGTABLES`).
pub fn decode_with_tables(
    data: &[u8],
    tables: &Tables,
    options: &DecodeOptions,
) -> Result<DecodedImage> {
    decode_internal(data, Some(tables), options)
}

/// Decode an abbreviated JPEG bitstream using raw `TIFFTAG_JPEGTABLES` bytes.
pub fn decode_with_tables_bytes(
    data: &[u8],
    tables_bytes: &[u8],
    options: &DecodeOptions,
) -> Result<DecodedImage> {
    let tables = parse_tables_stream(tables_bytes)?;
    decode_internal(data, Some(&tables), options)
}

/// Decode a JPEG bitstream into raw downsampled component planes without color conversion or upsampling.
pub fn decode_raw_planar(
    data: &[u8],
    tables: Option<&Tables>,
    options: &DecodeOptions,
) -> Result<DecodedRawPlanar> {
    let prefix = parse_until_sof_or_sos(data, tables, options, false)?;
    let frame = prefix.frame.expect("SOS guarantees SOF");
    let jpeg_cs = infer_color_space(&frame, prefix.jfif, prefix.adobe);
    let nc = frame.components.len();
    let first_sos_payload = prefix
        .first_sos_payload
        .expect("SOS guarantees first SOS payload");
    let first_scan_pos = prefix
        .first_sos_pos
        .expect("SOS guarantees first scan position");

    if !frame.kind.is_progressive()
        && !frame.kind.is_lossless()
        && frame.precision <= 8
        && nc <= 4
        && options.max_scans >= 1
    {
        let first_scan = parse_sos(first_sos_payload, &frame)?;
        if first_scan.components.len() == nc {
            return decode_raw_planar_streaming_u8(
                data,
                frame,
                prefix.tables.into_owned(),
                jpeg_cs,
                &first_scan,
                first_scan_pos,
                prefix.warnings,
                options,
            );
        }
    }

    let core = decode_planes_core_from_prefix(
        data,
        frame,
        prefix.tables.into_owned(),
        jpeg_cs,
        prefix.jfif,
        prefix.adobe,
        first_sos_payload.to_vec(),
        first_scan_pos,
        prefix.warnings,
        options,
        false,
        true,
    )?;
    let planes: Vec<SampleBuffer> = match core.planes {
        RawPlanes::U8(v) => v.into_iter().map(SampleBuffer::U8).collect(),
        RawPlanes::U16(v) => v.into_iter().map(SampleBuffer::U16).collect(),
    };
    Ok(DecodedRawPlanar {
        width: u32::from(core.frame.width),
        height: u32::from(core.frame.height),
        precision: core.frame.precision,
        jpeg_color_space: core.jpeg_cs,
        sof_kind: core.frame.kind,
        components: core.frame.components,
        plane_dims: core.plane_dims,
        restart_resyncs: core.resyncs,
        warnings: core.warnings,
        planes,
    })
}

#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_raw_planar_streaming_u8(
    data: &[u8],
    frame: FrameHeader,
    mut tables: Tables,
    jpeg_cs: ColorSpace,
    scan: &ScanHeader,
    scan_start: usize,
    mut warnings: usize,
    options: &DecodeOptions,
) -> Result<DecodedRawPlanar> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = usize::from(frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1));
    let max_v = usize::from(frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1));
    let ri = usize::from(tables.restart_interval.unwrap_or(0));
    let level = SimdLevel::detect();

    for comp in &frame.components {
        if tables.quant[usize::from(comp.quant_tbl_no)].is_none() {
            return Err(JpegError::MissingTables("missing DQT quantization table"));
        }
    }
    let mut quants: [&QuantTable; 4] = [&QuantTable { values: [1; 64] }; 4];
    let mut vh = [1usize; 4];
    let mut vv = [1usize; 4];
    let mut plane_dims = Vec::with_capacity(nc);
    let mut total_plane_bytes = 0usize;
    for (i, comp) in frame.components.iter().enumerate() {
        quants[i] = tables.quant[usize::from(comp.quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        vh[i] = usize::from(comp.h_samp);
        vv[i] = usize::from(comp.v_samp);
        let cw = (w * vh[i]).div_ceil(max_h);
        let ch = (h * vv[i]).div_ceil(max_v);
        let bytes = lim_mul(cw, ch, "raw plane size overflow")?;
        total_plane_bytes = lim_add(total_plane_bytes, bytes, "raw plane size overflow")?;
        plane_dims.push((cw, ch));
    }
    debug_assert!(total_plane_bytes <= options.max_memory_bytes);
    let ns = scan.components.len();
    let (mcus_x, mcus_y) = if ns == 1 {
        let (cw, ch) = plane_dims[scan.components[0].comp_idx];
        (cw.div_ceil(8), ch.div_ceil(8))
    } else {
        (w.div_ceil(max_h * 8), h.div_ceil(max_v * 8))
    };
    let total_mcus = mcus_x * mcus_y;

    let mut dc_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    let mut ac_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    rebuild_huff_decoders(&tables, &mut dc_dec, &mut ac_dec)?;
    let mut scan_tbls = Vec::with_capacity(nc);
    for sc in &scan.components {
        let d_tbl =
            resolve_dct_huff_table(sc.dc_tbl_no, &dc_dec, false, options.strict, &mut warnings)?;
        let a_tbl =
            resolve_dct_huff_table(sc.ac_tbl_no, &ac_dec, true, options.strict, &mut warnings)?;
        scan_tbls.push((d_tbl, a_tbl));
    }

    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(nc);
    for &(cw, ch) in &plane_dims {
        planes.push(try_vec(cw * ch, 128u8)?);
    }

    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut bc = reader.cache();
    let mut prev_dc = [0i64; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut resyncs = 0usize;
    let mut coeffs_nat = [0i32; 64];
    let mut edge_blk = [0u8; 64];
    let mut truncated = false;
    let is_fast_420 = nc == 3
        && vh[..3] == [2, 1, 1]
        && vv[..3] == [2, 1, 1]
        && scan
            .components
            .iter()
            .enumerate()
            .all(|(i, s)| s.comp_idx == i);

    'mcu: for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if is_fast_420 {
                let (cw0, ch0) = plane_dims[0];
                let (cw1, ch1) = plane_dims[1];
                let (cw2, ch2) = plane_dims[2];
                for dy in 0..2 {
                    let py = (my * 2 + dy) * 8;
                    for dx in 0..2 {
                        let px = (mx * 2 + dx) * 8;
                        let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                            &mut bc,
                            scan_tbls[0].0,
                            scan_tbls[0].1,
                            &mut coeffs_nat,
                            options.strict,
                        )?;
                        let dc_val = prev_dc[0] + i64::from(dc_diff);
                        prev_dc[0] = dc_val;
                        let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                        if py + 8 <= ch0 && px + 8 <= cw0 {
                            let dst = &mut planes[0][py * cw0 + px..];
                            if last_k > 0 {
                                idct_8bit_natural_sparse_strided(
                                    &mut coeffs_nat,
                                    dc_coef,
                                    last_k,
                                    quants[0],
                                    dst,
                                    cw0,
                                    level,
                                );
                            } else {
                                idct_8bit_dc_only_strided(dc_coef, quants[0].values[0], dst, cw0);
                            }
                        } else if py < ch0 && px < cw0 {
                            if last_k > 0 {
                                idct_8bit_natural_sparse_strided(
                                    &mut coeffs_nat,
                                    dc_coef,
                                    last_k,
                                    quants[0],
                                    &mut edge_blk,
                                    8,
                                    level,
                                );
                            } else {
                                idct_8bit_dc_only_strided(
                                    dc_coef,
                                    quants[0].values[0],
                                    &mut edge_blk,
                                    8,
                                );
                            }
                            let rows = (ch0 - py).min(8);
                            let cols = (cw0 - px).min(8);
                            for r in 0..rows {
                                let dst_off = (py + r) * cw0 + px;
                                planes[0][dst_off..dst_off + cols]
                                    .copy_from_slice(&edge_blk[r * 8..r * 8 + cols]);
                            }
                        }
                    }
                }
                let cy = my * 8;
                let cx = mx * 8;
                for (c, &(cw, ch)) in [(1usize, &(cw1, ch1)), (2usize, &(cw2, ch2))] {
                    let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                        &mut bc,
                        scan_tbls[c].0,
                        scan_tbls[c].1,
                        &mut coeffs_nat,
                        options.strict,
                    )?;
                    let dc_val = prev_dc[c] + i64::from(dc_diff);
                    prev_dc[c] = dc_val;
                    let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                    if cy + 8 <= ch && cx + 8 <= cw {
                        let dst = &mut planes[c][cy * cw + cx..];
                        if last_k > 0 {
                            idct_8bit_natural_sparse_strided(
                                &mut coeffs_nat,
                                dc_coef,
                                last_k,
                                quants[c],
                                dst,
                                cw,
                                level,
                            );
                        } else {
                            idct_8bit_dc_only_strided(dc_coef, quants[c].values[0], dst, cw);
                        }
                    } else if cy < ch && cx < cw {
                        if last_k > 0 {
                            idct_8bit_natural_sparse_strided(
                                &mut coeffs_nat,
                                dc_coef,
                                last_k,
                                quants[c],
                                &mut edge_blk,
                                8,
                                level,
                            );
                        } else {
                            idct_8bit_dc_only_strided(
                                dc_coef,
                                quants[c].values[0],
                                &mut edge_blk,
                                8,
                            );
                        }
                        let rows = (ch - cy).min(8);
                        let cols = (cw - cx).min(8);
                        for r in 0..rows {
                            let dst_off = (cy + r) * cw + cx;
                            planes[c][dst_off..dst_off + cols]
                                .copy_from_slice(&edge_blk[r * 8..r * 8 + cols]);
                        }
                    }
                }
            } else {
                for (sc_pos, sc) in scan.components.iter().enumerate() {
                    let c = sc.comp_idx;
                    let (cw, ch) = plane_dims[c];
                    let q = quants[c];
                    let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                    let (eff_vh, eff_vv) = if ns == 1 { (1, 1) } else { (vh[c], vv[c]) };
                    for dy in 0..eff_vv {
                        let py = (my * eff_vv + dy) * 8;
                        for dx in 0..eff_vh {
                            let px = (mx * eff_vh + dx) * 8;
                            let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                                &mut bc,
                                dc_tbl,
                                ac_tbl,
                                &mut coeffs_nat,
                                options.strict,
                            )?;
                            let dc_val = prev_dc[sc_pos] + i64::from(dc_diff);
                            prev_dc[sc_pos] = dc_val;
                            let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                            if py + 8 <= ch && px + 8 <= cw {
                                let dst = &mut planes[c][py * cw + px..];
                                if last_k > 0 {
                                    idct_8bit_natural_sparse_strided(
                                        &mut coeffs_nat,
                                        dc_coef,
                                        last_k,
                                        q,
                                        dst,
                                        cw,
                                        level,
                                    );
                                } else {
                                    idct_8bit_dc_only_strided(dc_coef, q.values[0], dst, cw);
                                }
                            } else if py < ch && px < cw {
                                if last_k > 0 {
                                    idct_8bit_natural_sparse_strided(
                                        &mut coeffs_nat,
                                        dc_coef,
                                        last_k,
                                        q,
                                        &mut edge_blk,
                                        8,
                                        level,
                                    );
                                } else {
                                    idct_8bit_dc_only_strided(
                                        dc_coef,
                                        q.values[0],
                                        &mut edge_blk,
                                        8,
                                    );
                                }
                                let rows = (ch - py).min(8);
                                let cols = (cw - px).min(8);
                                for r in 0..rows {
                                    let dst_off = (py + r) * cw + px;
                                    planes[c][dst_off..dst_off + cols]
                                        .copy_from_slice(&edge_blk[r * 8..r * 8 + cols]);
                                }
                            }
                        }
                    }
                }
            }
            warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                warnings += 1;
                reader.commit(bc);
                truncated = true;
                break 'mcu;
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 4];
                reader.commit(bc);
                match reader
                    .align_and_expect_restart(rst_num, options.strict_restart || options.strict)
                {
                    Ok(resynced) => {
                        if resynced {
                            resyncs += 1;
                            warnings += 1;
                            if let Some(m) = reader.seen_marker()
                                && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                            {
                                truncated = true;
                                break 'mcu;
                            }
                        }
                    }
                    Err(JpegError::UnexpectedEof) if !options.strict && !options.strict_restart => {
                        warnings += 1;
                        truncated = true;
                        break 'mcu;
                    }
                    Err(e) => return Err(e),
                }
                bc = reader.cache();
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    if !truncated {
        reader.commit(bc);
        if let Some(m) = reader.finish_scan()
            && m != MARKER_EOI
        {
            let _ = advance_to_next_scan(
                data,
                reader.position(),
                Some(m),
                &mut tables,
                &mut dc_dec,
                &mut ac_dec,
                options.strict,
                &mut warnings,
            )?;
        }
    }

    Ok(DecodedRawPlanar {
        width: u32::from(frame.width),
        height: u32::from(frame.height),
        precision: frame.precision,
        jpeg_color_space: jpeg_cs,
        sof_kind: frame.kind,
        components: frame.components,
        plane_dims,
        restart_resyncs: resyncs,
        warnings,
        planes: planes.into_iter().map(SampleBuffer::U8).collect(),
    })
}

/// Decode a YCbCr JPEG bitstream into TIFF 6.0 §21 interleaved MCU samples (`[H*V Y, Cb, Cr]`).
///
/// Preserves true decoded luma samples in MCU edge padding when image dimensions are not multiples
/// of `[H, V]`.
pub fn decode_raw_mcu(
    data: &[u8],
    tables: Option<&Tables>,
    options: &DecodeOptions,
) -> Result<DecodedRawMcu> {
    let prefix = parse_until_sof_or_sos(data, tables, options, false)?;
    let frame = prefix.frame.expect("SOS guarantees SOF");
    if frame.components.len() != 3 {
        return Err(JpegError::InvalidParameter(
            "decode_raw_mcu requires 3-component YCbCr JPEG",
        ));
    }
    let h_s = frame.components[0].h_samp;
    let v_s = frame.components[0].v_samp;
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    if frame.components[1].h_samp != 1
        || frame.components[1].v_samp != 1
        || frame.components[2].h_samp != 1
        || frame.components[2].v_samp != 1
        || h_s != max_h
        || v_s != max_v
    {
        return Err(JpegError::UnsupportedFeature(
            "decode_raw_mcu requires 1x1 chroma sampling factors",
        ));
    }
    let jpeg_cs = infer_color_space(&frame, prefix.jfif, prefix.adobe);
    let first_sos_payload = prefix
        .first_sos_payload
        .expect("SOS guarantees first SOS payload");
    let first_scan_pos = prefix
        .first_sos_pos
        .expect("SOS guarantees first scan position");
    let core = decode_planes_core_from_prefix(
        data,
        frame,
        prefix.tables.into_owned(),
        jpeg_cs,
        prefix.jfif,
        prefix.adobe,
        first_sos_payload.to_vec(),
        first_scan_pos,
        prefix.warnings,
        options,
        true,
        true,
    )?;
    let w = usize::from(core.frame.width);
    let h = usize::from(core.frame.height);
    let samples = match core.planes {
        RawPlanes::U8(p) => SampleBuffer::U8(pack_decoded_raw_mcu(
            &p[0],
            &p[1],
            &p[2],
            core.plane_dims[0].0,
            w,
            h,
            h_s,
            v_s,
        )?),
        RawPlanes::U16(p) => SampleBuffer::U16(pack_decoded_raw_mcu(
            &p[0],
            &p[1],
            &p[2],
            core.plane_dims[0].0,
            w,
            h,
            h_s,
            v_s,
        )?),
    };
    Ok(DecodedRawMcu {
        width: u32::from(core.frame.width),
        height: u32::from(core.frame.height),
        precision: core.frame.precision,
        h_samp: h_s,
        v_samp: v_s,
        restart_resyncs: core.resyncs,
        warnings: core.warnings,
        samples,
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_decoded_raw_mcu<T: Copy + Default>(
    y_padded_plane: &[T],
    cb_plane: &[T],
    cr_plane: &[T],
    y_pw: usize,
    width: usize,
    height: usize,
    h_samp: u8,
    v_samp: u8,
) -> Result<Vec<T>> {
    let total = crate::color::raw_mcu_buffer_len(width, height, h_samp, v_samp)
        .ok_or(JpegError::LimitExceeded("MCU buffer size overflow"))?;
    let h = usize::from(h_samp);
    let v = usize::from(v_samp);
    let units_x = width.div_ceil(h);
    let units_y = height.div_ceil(v);
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| JpegError::LimitExceeded("MCU buffer allocation failed"))?;
    for uy in 0..units_y {
        for ux in 0..units_x {
            for dy in 0..v {
                let py = uy * v + dy;
                for dx in 0..h {
                    let px = ux * h + dx;
                    out.push(y_padded_plane[py * y_pw + px]);
                }
            }
            let c_idx = uy * units_x + ux;
            out.push(cb_plane[c_idx]);
            out.push(cr_plane[c_idx]);
        }
    }
    Ok(out)
}

fn infer_color_space(
    frame: &FrameHeader,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
) -> ColorSpace {
    match frame.components.len() {
        1 => ColorSpace::Grayscale,
        3 => {
            if jfif.is_some() {
                ColorSpace::YCbCr
            } else if let Some(ad) = adobe {
                if ad.color_transform == 0 {
                    ColorSpace::Rgb
                } else {
                    ColorSpace::YCbCr
                }
            } else if frame.components[0].id == b'R'
                && frame.components[1].id == b'G'
                && frame.components[2].id == b'B'
            {
                ColorSpace::Rgb
            } else {
                ColorSpace::YCbCr
            }
        }
        4 => {
            if let Some(ad) = adobe {
                if ad.color_transform == 0 {
                    ColorSpace::Cmyk
                } else {
                    ColorSpace::Ycck
                }
            } else {
                ColorSpace::Cmyk
            }
        }
        n => ColorSpace::Unknown(n as u8),
    }
}

struct ParsedPrefix<'a> {
    tables: Cow<'a, Tables>,
    frame: Option<FrameHeader>,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    first_sos_pos: Option<usize>,
    first_sos_payload: Option<&'a [u8]>,
    warnings: usize,
}

fn parse_until_sof_or_sos<'a>(
    data: &'a [u8],
    external_tables: Option<&'a Tables>,
    options: &DecodeOptions,
    stop_at_sof: bool,
) -> Result<ParsedPrefix<'a>> {
    let mut reader = MarkerReader::new(data);
    let mut tables = match external_tables {
        Some(t) => Cow::Borrowed(t),
        None => Cow::Owned(Tables::default()),
    };
    let mut frame: Option<FrameHeader> = None;
    let mut jfif: Option<JfifInfo> = None;
    let mut adobe: Option<AdobeInfo> = None;
    let mut warnings = 0usize;

    let first = reader.read_marker()?;
    if first != MARKER_SOI {
        return Err(JpegError::InvalidMarker {
            offset: 0,
            marker: first,
        });
    }

    while !reader.is_eof() {
        let marker = reader.read_marker()?;
        match marker {
            MARKER_EOI => {
                return Err(JpegError::UnexpectedEof);
            }
            MARKER_DQT => {
                let payload = reader.read_segment_payload()?;
                warnings += parse_dqt_with_strict(payload, tables.to_mut(), options.strict)?;
            }
            MARKER_DHT => {
                let payload = reader.read_segment_payload()?;
                parse_dht(payload, tables.to_mut())?;
            }
            MARKER_DRI => {
                let payload = reader.read_segment_payload()?;
                tables.to_mut().restart_interval = Some(parse_dri(payload)?);
            }
            MARKER_APP0 => {
                let payload = reader.read_segment_payload()?;
                if jfif.is_none() {
                    jfif = parse_app0_jfif(payload);
                }
            }
            MARKER_APP14 => {
                let payload = reader.read_segment_payload()?;
                if adobe.is_none() {
                    adobe = parse_app14_adobe(payload);
                }
            }
            MARKER_APP0..=MARKER_APP15 | MARKER_COM => {
                let _ = reader.read_segment_payload()?;
            }
            0xC0..=0xC3 => {
                if frame.is_some() {
                    return Err(JpegError::InvalidSof("duplicate SOF marker"));
                }
                let kind = match marker {
                    0xC0 => SofKind::Baseline,
                    0xC1 => SofKind::ExtendedSequential,
                    0xC2 => SofKind::Progressive,
                    _ => SofKind::Lossless,
                };
                let payload = reader.read_segment_payload()?;
                let f = parse_sof(kind, payload, options.max_components)?;
                validate_frame_limits(&f, options)?;
                frame = Some(f);
                if stop_at_sof {
                    return Ok(ParsedPrefix {
                        tables,
                        frame,
                        jfif,
                        adobe,
                        first_sos_pos: None,
                        first_sos_payload: None,
                        warnings,
                    });
                }
            }
            MARKER_SOF5..=MARKER_SOF15 | MARKER_DHP | MARKER_EXP => {
                return Err(JpegError::UnsupportedFeature(
                    "arithmetic, hierarchical, or differential JPEG coding is unsupported",
                ));
            }
            MARKER_SOS => {
                if frame.is_none() {
                    return Err(JpegError::InvalidSos("SOS encountered before SOF"));
                }
                let payload = reader.read_segment_payload()?;
                return Ok(ParsedPrefix {
                    tables,
                    frame,
                    jfif,
                    adobe,
                    first_sos_pos: Some(reader.position()),
                    first_sos_payload: Some(payload),
                    warnings,
                });
            }
            MARKER_TEM => {}
            _ => {
                return Err(JpegError::InvalidMarker {
                    offset: reader.position() - 1,
                    marker,
                });
            }
        }
    }
    Err(JpegError::UnexpectedEof)
}

#[inline]
fn lim_mul(a: usize, b: usize, msg: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(JpegError::LimitExceeded(msg))
}

#[inline]
fn lim_add(a: usize, b: usize, msg: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or(JpegError::LimitExceeded(msg))
}

#[inline]
fn lim_mul3(a: usize, b: usize, c: usize, msg: &'static str) -> Result<usize> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or(JpegError::LimitExceeded(msg))
}

fn sum_dct_component_mem(
    frame: &FrameHeader,
    plane_dims: Option<&[(usize, usize)]>,
    sample_bytes: usize,
    single_up_bytes: usize,
) -> Result<(usize, usize, usize)> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcus_x = w.div_ceil(usize::from(max_h) * 8);
    let mcus_y = h.div_ceil(usize::from(max_v) * 8);
    let mut coef_total = 0usize;
    let mut planes_total = 0usize;
    let mut up_total = 0usize;

    for (i, c) in frame.components.iter().enumerate() {
        let bw = mcus_x.saturating_mul(usize::from(c.h_samp));
        let bh = mcus_y.saturating_mul(usize::from(c.v_samp));
        let cb = lim_mul3(bw, bh, 64 * 2, "DCT coefficient buffer overflow")?;
        coef_total = lim_add(coef_total, cb, "DCT coefficient buffer overflow")?;
        let (cw, ch) = match plane_dims {
            Some(pd) => pd[i],
            None => (
                w.saturating_mul(usize::from(c.h_samp))
                    .div_ceil(usize::from(max_h)),
                h.saturating_mul(usize::from(c.v_samp))
                    .div_ceil(usize::from(max_v)),
            ),
        };
        let pb = lim_mul3(cw, ch, sample_bytes, "plane buffer overflow")?;
        planes_total = lim_add(planes_total, pb, "plane buffer overflow")?;
        if cw != w || ch != h || c.h_samp != max_h || c.v_samp != max_v {
            up_total = lim_add(up_total, single_up_bytes, "upsample buffer overflow")?;
        } else {
            up_total = up_total.saturating_add(pb);
        }
    }
    Ok((coef_total, planes_total, up_total))
}

fn streaming_strip_scratch_bytes(
    frame: &FrameHeader,
    sample_bytes: usize,
    fancy_upsampling: bool,
    check_c2_width: bool,
) -> Result<usize> {
    let w = usize::from(frame.width);
    let nc = frame.components.len();
    if nc == 1 {
        return Ok(0);
    }
    let max_h = usize::from(frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1));
    let max_v = usize::from(frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1));
    let mcus_x = w.div_ceil(max_h * 8);

    let mut total = 0usize;
    let mut has_vert_fancy = false;
    let mut has_prev_last = [false; 4];
    for (i, comp) in frame.components.iter().enumerate() {
        let vh = usize::from(comp.h_samp);
        let vv = usize::from(comp.v_samp);
        let cw = (w * vh).div_ceil(max_h);
        let strip_w = mcus_x * vh * 8;
        let strip_h = vv * 8;
        let strip_b = lim_mul3(strip_w, strip_h, sample_bytes, "strip buffer overflow")?;
        total = lim_add(total, strip_b, "strip buffer overflow")?;
        if vh != max_h || vv != max_v || cw != w {
            let up_b = lim_mul(w, sample_bytes, "upsample scratch overflow")?;
            total = lim_add(total, up_b, "upsample scratch overflow")?;
        }
        if fancy_upsampling && vv * 2 == max_v && (!check_c2_width || max_h == vh || cw > 2) {
            has_vert_fancy = true;
            has_prev_last[i] = true;
            let prev_b = lim_mul(cw, sample_bytes, "prev row buffer overflow")?;
            total = lim_add(total, prev_b, "prev row buffer overflow")?;
        }
    }
    if has_vert_fancy {
        for &has_prev in has_prev_last.iter().take(nc) {
            if !has_prev {
                let held_b = lim_mul(w, sample_bytes, "held row buffer overflow")?;
                total = lim_add(total, held_b, "held row buffer overflow")?;
            }
        }
    }
    if sample_bytes == 1
        && fancy_upsampling
        && nc == 3
        && max_h == 2
        && max_v == 2
        && frame.components[0].h_samp == 2
        && frame.components[0].v_samp == 2
        && frame.components[1].h_samp == 1
        && frame.components[1].v_samp == 1
        && frame.components[2].h_samp == 1
        && frame.components[2].v_samp == 1
    {
        let cw = w.div_ceil(2);
        let pad_cw = if SimdLevel::detect() == SimdLevel::Avx2 && cw >= 3 {
            (cw - 2).next_multiple_of(32) + 2
        } else {
            cw
        };
        let y_sw = mcus_x * 16;
        let c_sw = (mcus_x * 8).max(pad_cw);
        let fast_420 = y_sw
            .saturating_mul(16)
            .saturating_add(c_sw.saturating_mul(16))
            .saturating_add(w)
            .saturating_add(pad_cw.saturating_mul(6));
        total = total.max(fast_420);
    }
    Ok(total)
}

fn direct_recon_scratch_bytes(
    frame: &FrameHeader,
    jpeg_cs: Option<ColorSpace>,
    fancy_upsampling: bool,
) -> usize {
    let w = usize::from(frame.width);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    if nc == 3
        && max_h == 1
        && max_v == 1
        && jpeg_cs.is_none_or(|cs| matches!(cs, ColorSpace::YCbCr | ColorSpace::Rgb))
    {
        w.div_ceil(8).saturating_mul(8).saturating_mul(24)
    } else if nc == 3
        && fancy_upsampling
        && max_h == 2
        && max_v == 2
        && frame.components[0].h_samp == 2
        && frame.components[0].v_samp == 2
        && frame.components[1].h_samp == 1
        && frame.components[1].v_samp == 1
        && frame.components[2].h_samp == 1
        && frame.components[2].v_samp == 1
        && jpeg_cs.is_none_or(|cs| cs == ColorSpace::YCbCr)
    {
        let cw = w.div_ceil(2);
        let mcus_x = w.div_ceil(16);
        let y_sw = mcus_x * 16;
        let c_sw = mcus_x * 8;
        y_sw.saturating_mul(16)
            .saturating_add(c_sw.saturating_mul(16))
            .saturating_add(w.saturating_mul(3))
            .saturating_add(cw.saturating_mul(2))
    } else {
        0
    }
}

fn validate_frame_limits(frame: &FrameHeader, options: &DecodeOptions) -> Result<()> {
    let w = u32::from(frame.width);
    let h = u32::from(frame.height);
    if w == 0 {
        return Err(JpegError::InvalidSof("image width must be > 0"));
    }
    if h == 0 {
        return Err(JpegError::UnsupportedFeature(
            "DNL deferred height (SOF height == 0) is unsupported",
        ));
    }
    if w > options.max_width || h > options.max_height {
        return Err(JpegError::LimitExceeded(
            "image dimensions exceed DecodeOptions limit",
        ));
    }
    let pixels = lim_mul(w as usize, h as usize, "pixel count overflows usize")?;
    if pixels > options.max_pixels {
        return Err(JpegError::LimitExceeded(
            "pixel count exceeds DecodeOptions::max_pixels",
        ));
    }
    let nc = frame.components.len();
    let sample_bytes = if frame.precision > 8 { 2usize } else { 1usize };
    let out_bytes = lim_mul3(
        pixels,
        nc,
        sample_bytes,
        "output image buffer overflows usize",
    )?;

    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mut mem_needed = out_bytes;
    if frame.kind.is_lossless() {
        let mut up_sub_bytes = 0usize;
        let single_up_bytes = lim_mul(pixels, sample_bytes, "upsample plane overflow")?;
        for c in &frame.components {
            let cw = (w as usize)
                .saturating_mul(usize::from(c.h_samp))
                .div_ceil(usize::from(max_h));
            let ch = (h as usize)
                .saturating_mul(usize::from(c.v_samp))
                .div_ceil(usize::from(max_v));
            let plane_bytes = lim_mul3(cw, ch, 2, "lossless plane size overflow")?;
            mem_needed = mem_needed.saturating_add(plane_bytes);
            if cw != w as usize || ch != h as usize || c.h_samp != max_h || c.v_samp != max_v {
                up_sub_bytes = lim_add(up_sub_bytes, single_up_bytes, "upsample buffer overflow")?;
            }
        }
        mem_needed = mem_needed.saturating_add(up_sub_bytes);
    } else if frame.kind.is_progressive()
        || (frame.precision > 8 && !(frame.precision == 12 && nc <= 4))
        || nc >= 5
    {
        let single_up_bytes = lim_mul(pixels, sample_bytes, "upsample plane overflow")?;
        let (coef_total, planes_total, up_total) =
            sum_dct_component_mem(frame, None, sample_bytes, single_up_bytes)?;
        let direct_scratch = if frame.precision <= 8 {
            direct_recon_scratch_bytes(frame, None, options.fancy_upsampling)
        } else {
            0
        };
        let prog_state = if frame.kind.is_progressive() {
            nc * 64
        } else {
            0
        };
        mem_needed = coef_total
            .saturating_add(planes_total.max(out_bytes.saturating_add(direct_scratch)))
            .saturating_add(prog_state)
            .max(out_bytes.saturating_add(up_total));
    } else {
        // Streaming sequential 8-bit or 12-bit keeps 1 MCU row of strip + upsample scratch.
        let strip_scratch = streaming_strip_scratch_bytes(
            frame,
            sample_bytes,
            options.fancy_upsampling,
            frame.precision > 8,
        )?;
        mem_needed = mem_needed.saturating_add(strip_scratch);
    }
    if mem_needed > options.max_memory_bytes {
        return Err(JpegError::LimitExceeded(
            "estimated buffer allocation exceeds DecodeOptions::max_memory_bytes",
        ));
    }
    Ok(())
}

/// Validate peak concurrent heap allocations for buffered non-streaming DCT decode paths.
fn validate_dct_decode_memory(
    frame: &FrameHeader,
    plane_dims: &[(usize, usize)],
    jpeg_cs: ColorSpace,
    options: &DecodeOptions,
    is_raw: bool,
    keep_mcu_unit_pad: bool,
) -> Result<()> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let sample_bytes = if frame.precision > 8 { 2usize } else { 1usize };
    let pixels = w.saturating_mul(h);

    let single_up_bytes = lim_mul(pixels, sample_bytes, "upsample plane overflow")?;
    let (coef_bytes, planes_bytes, up_and_non_sub_bytes) =
        sum_dct_component_mem(frame, Some(plane_dims), sample_bytes, single_up_bytes)?;
    let prog_state = if frame.kind.is_progressive() {
        nc * 64
    } else {
        0
    };

    let need = if is_raw {
        let mcu_out_bytes = if keep_mcu_unit_pad && nc >= 1 {
            let n = crate::color::raw_mcu_buffer_len(
                w,
                h,
                frame.components[0].h_samp,
                frame.components[0].v_samp,
            )
            .ok_or(JpegError::LimitExceeded("raw MCU buffer overflow"))?;
            lim_mul(n, sample_bytes, "raw MCU buffer overflow")?
        } else {
            0
        };
        coef_bytes
            .saturating_add(planes_bytes)
            .saturating_add(prog_state)
            .max(planes_bytes.saturating_add(mcu_out_bytes))
    } else {
        let out_bytes = lim_mul3(pixels, nc, sample_bytes, "output image buffer overflow")?;
        let has_direct_recon = frame.precision <= 8
            && ((jpeg_cs == ColorSpace::Grayscale && nc == 1)
                || (matches!(jpeg_cs, ColorSpace::YCbCr | ColorSpace::Rgb)
                    && nc == 3
                    && max_h == 1
                    && max_v == 1)
                || (jpeg_cs == ColorSpace::YCbCr
                    && nc == 3
                    && options.fancy_upsampling
                    && max_h == 2
                    && max_v == 2
                    && frame.components[0].h_samp == 2
                    && frame.components[0].v_samp == 2
                    && frame.components[1].h_samp == 1
                    && frame.components[1].v_samp == 1
                    && frame.components[2].h_samp == 1
                    && frame.components[2].v_samp == 1));
        if has_direct_recon {
            let direct_scratch =
                direct_recon_scratch_bytes(frame, Some(jpeg_cs), options.fancy_upsampling);
            coef_bytes
                .saturating_add(out_bytes)
                .saturating_add(direct_scratch)
                .saturating_add(prog_state)
        } else {
            coef_bytes
                .saturating_add(planes_bytes)
                .saturating_add(prog_state)
                .max(up_and_non_sub_bytes.saturating_add(out_bytes))
        }
    };

    if need > options.max_memory_bytes {
        return Err(JpegError::LimitExceeded(
            "DCT decode buffers exceed DecodeOptions::max_memory_bytes",
        ));
    }
    Ok(())
}

enum RawPlanes {
    U8(Vec<Vec<u8>>),
    U16(Vec<Vec<u16>>),
}

struct DecodedPlanesCore {
    frame: FrameHeader,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    jpeg_cs: ColorSpace,
    restart_interval: u16,
    resyncs: usize,
    warnings: usize,
    plane_dims: Vec<(usize, usize)>,
    planes: RawPlanes,
}

#[inline]
fn prepare_out_u8(out: &mut Vec<u8>, len: usize) -> Result<()> {
    if out.capacity() < len {
        *out = try_vec(len, 0u8)?;
    } else {
        out.clear();
        out.resize(len, 0);
    }
    Ok(())
}

#[inline]
fn handle_fast_restart(
    reader: &mut BitReader<'_>,
    bc: &mut crate::huffman::BitCache,
    rst_num: &mut u8,
    options: &DecodeOptions,
    truncated: &mut bool,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<()> {
    reader.commit(*bc);
    match reader.align_and_expect_restart(*rst_num, options.strict_restart || options.strict) {
        Ok(resynced) => {
            if resynced {
                *resyncs += 1;
                *warnings += 1;
                if let Some(m) = reader.seen_marker()
                    && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                {
                    *truncated = true;
                }
            }
        }
        Err(JpegError::UnexpectedEof) if !options.strict && !options.strict_restart => {
            *warnings += 1;
            *truncated = true;
        }
        Err(e) => return Err(e),
    }
    if !*truncated {
        *bc = reader.cache();
    }
    *rst_num = (*rst_num + 1) & 7;
    Ok(())
}

#[inline(never)]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_seq_fast_gray(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    q: &QuantTable,
    tbls: (&HuffDecodeTable, &HuffDecodeTable),
    options: &DecodeOptions,
    level: SimdLevel,
    out: &mut Vec<u8>,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    prepare_out_u8(out, w * h)?;
    dispatch_fast_ctx_with_level(
        level,
        (out, warnings, resyncs),
        |(out, warnings, resyncs)| {
            decode_seq_fast_gray_inner(
                data, scan_start, w, h, mcus_x, mcus_y, ri, q, tbls, options, level, out, warnings,
                resyncs,
            )
        },
        |(out, warnings, resyncs)| {
            decode_seq_fast_gray_inner(
                data, scan_start, w, h, mcus_x, mcus_y, ri, q, tbls, options, level, out, warnings,
                resyncs,
            )
        },
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn decode_seq_fast_gray_inner(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    q: &QuantTable,
    tbls: (&HuffDecodeTable, &HuffDecodeTable),
    options: &DecodeOptions,
    level: SimdLevel,
    out: &mut [u8],
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let total_mcus = mcus_x * mcus_y;
    let (dc_tbl, ac_tbl) = tbls;
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = 0i64;
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_nat = [0i32; 64];
    let mut edge_blk = [0u8; 64];
    let mut truncated = false;

    let mut bc = reader.cache();
    for my in 0..mcus_y {
        let y_start = my * 8;
        let out_base = y_start * w;
        if truncated {
            out[out_base..].fill(128);
            break;
        }
        let valid_rows = (h - y_start).min(8);
        for mx in 0..mcus_x {
            let x_start = mx * 8;
            if truncated {
                let cols = (w - x_start).min(8);
                for py in 0..valid_rows {
                    let dst_off = out_base + py * w + x_start;
                    out[dst_off..dst_off + cols].fill(128);
                }
                continue;
            }
            let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                &mut bc,
                dc_tbl,
                ac_tbl,
                &mut coeffs_nat,
                options.strict,
            )?;
            prev_dc += i64::from(dc_diff);
            let dc_coef = prev_dc.clamp(-32768, 32767) as i32;

            if valid_rows == 8 && x_start + 8 <= w {
                let dst = &mut out[out_base + x_start..];
                if last_k > 0 {
                    idct_8bit_natural_sparse_strided_inlined(
                        &mut coeffs_nat,
                        dc_coef,
                        last_k,
                        q,
                        dst,
                        w,
                        level,
                    );
                } else {
                    idct_8bit_dc_only_strided(dc_coef, q.values[0], dst, w);
                }
            } else {
                if last_k > 0 {
                    idct_8bit_natural_sparse_strided_inlined(
                        &mut coeffs_nat,
                        dc_coef,
                        last_k,
                        q,
                        &mut edge_blk,
                        8,
                        level,
                    );
                } else {
                    idct_8bit_dc_only_strided(dc_coef, q.values[0], &mut edge_blk, 8);
                }
                let cols = (w - x_start).min(8);
                for py in 0..valid_rows {
                    let dst_off = out_base + py * w + x_start;
                    out[dst_off..dst_off + cols].copy_from_slice(&edge_blk[py * 8..py * 8 + cols]);
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                *warnings += 1;
                reader.commit(bc);
                truncated = true;
                continue;
            }

            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = 0;
                handle_fast_restart(
                    &mut reader,
                    &mut bc,
                    &mut rst_num,
                    options,
                    &mut truncated,
                    warnings,
                    resyncs,
                )?;
            }
        }
    }
    if !truncated {
        reader.commit(bc);
    }

    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((ColorSpace::Grayscale, reader.position(), next_m))
}

#[inline(never)]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_seq_fast_444(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    jpeg_cs: ColorSpace,
    out_cs: ColorSpace,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    fast_bufs: &mut [Vec<u8>; 8],
    out: &mut Vec<u8>,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let pad_w = if level == SimdLevel::Avx2 && w >= 32 {
        w.next_multiple_of(32)
    } else {
        w
    };
    let sw = (mcus_x * 8).max(pad_w);
    let [s0, s1, s2, ..] = fast_bufs;
    reuse_vec(s0, sw * 8, 128u8)?;
    reuse_vec(s1, sw * 8, 128u8)?;
    reuse_vec(s2, sw * 8, 128u8)?;
    prepare_out_u8(out, w * h * 3)?;
    dispatch_fast_ctx_with_level(
        level,
        (s0, s1, s2, out, warnings, resyncs),
        |(s0, s1, s2, out, warnings, resyncs)| {
            decode_seq_fast_444_inner(
                data, scan_start, w, pad_w, h, jpeg_cs, out_cs, mcus_x, mcus_y, ri, quants,
                scan_tbls, options, level, sw, s0, s1, s2, out, warnings, resyncs,
            )
        },
        |(s0, s1, s2, out, warnings, resyncs)| {
            decode_seq_fast_444_inner(
                data, scan_start, w, pad_w, h, jpeg_cs, out_cs, mcus_x, mcus_y, ri, quants,
                scan_tbls, options, level, sw, s0, s1, s2, out, warnings, resyncs,
            )
        },
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn decode_seq_fast_444_inner(
    data: &[u8],
    scan_start: usize,
    w: usize,
    pad_w: usize,
    h: usize,
    jpeg_cs: ColorSpace,
    out_cs: ColorSpace,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    sw: usize,
    s0: &mut [u8],
    s1: &mut [u8],
    s2: &mut [u8],
    out: &mut [u8],
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let total_mcus = mcus_x * mcus_y;
    let (q0, q1, q2) = (quants[0], quants[1], quants[2]);
    let (dc0, ac0) = scan_tbls[0];
    let (dc1, ac1) = scan_tbls[1];
    let (dc2, ac2) = scan_tbls[2];
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = [0i64; 3];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_nat = [0i32; 64];
    let mut truncated = false;
    let mut bc = reader.cache();

    for my in 0..mcus_y {
        let out_base = my * 8 * w * 3;
        if truncated {
            out[out_base..].fill(128);
            break;
        }
        let valid_rows = (h - my * 8).min(8);
        for mx in 0..mcus_x {
            let bx = mx * 8;
            if truncated {
                idct_8bit_dc_only_strided(0, 1, &mut s0[bx..], sw);
                idct_8bit_dc_only_strided(0, 1, &mut s1[bx..], sw);
                idct_8bit_dc_only_strided(0, 1, &mut s2[bx..], sw);
                continue;
            }
            macro_rules! dec_1x1_blk {
                ($sc_pos:expr, $dc_t:expr, $ac_t:expr, $q:expr, $strip:expr) => {
                    let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                        &mut bc,
                        $dc_t,
                        $ac_t,
                        &mut coeffs_nat,
                        options.strict,
                    )?;
                    let dc_val = prev_dc[$sc_pos] + i64::from(dc_diff);
                    prev_dc[$sc_pos] = dc_val;
                    let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                    if last_k > 0 {
                        idct_8bit_natural_sparse_strided_inlined(
                            &mut coeffs_nat,
                            dc_coef,
                            last_k,
                            $q,
                            &mut $strip[bx..],
                            sw,
                            level,
                        );
                    } else {
                        idct_8bit_dc_only_strided(dc_coef, $q.values[0], &mut $strip[bx..], sw);
                    }
                };
            }
            dec_1x1_blk!(0, dc0, ac0, q0, s0);
            dec_1x1_blk!(1, dc1, ac1, q1, s1);
            dec_1x1_blk!(2, dc2, ac2, q2, s2);
            if !options.strict && reader.hit_eof() && !truncated {
                *warnings += 1;
                reader.commit(bc);
                truncated = true;
            }
            mcu_idx += 1;
            if !truncated && ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 3];
                handle_fast_restart(
                    &mut reader,
                    &mut bc,
                    &mut rst_num,
                    options,
                    &mut truncated,
                    warnings,
                    resyncs,
                )?;
            }
        }

        if jpeg_cs == ColorSpace::YCbCr {
            emit_ycbcr_to_rgb_fast_rows(
                s0, sw, s1, s2, sw, w, pad_w, valid_rows, out, out_base, level,
            );
        } else {
            for r in 0..valid_rows {
                let ro = r * sw;
                let dst = &mut out[out_base + r * w * 3..out_base + (r + 1) * w * 3];
                for ((&r_v, &g_v), (&b_v, px)) in s0[ro..ro + w]
                    .iter()
                    .zip(&s1[ro..ro + w])
                    .zip(s2[ro..ro + w].iter().zip(dst.chunks_exact_mut(3)))
                {
                    px[0] = r_v;
                    px[1] = g_v;
                    px[2] = b_v;
                }
            }
        }
    }
    *warnings += reader.take_bad_huff_warnings();
    if !truncated {
        reader.commit(bc);
    }
    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((out_cs, reader.position(), next_m))
}

#[inline(never)]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_seq_fast_422(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    fast_bufs: &mut [Vec<u8>; 8],
    out: &mut Vec<u8>,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let cw = w.div_ceil(2);
    let pad_cw = if level == SimdLevel::Avx2 && cw >= 3 && options.fancy_upsampling {
        (cw - 2).next_multiple_of(32) + 2
    } else {
        cw
    };
    let pad_w = if level == SimdLevel::Avx2 && w >= 32 {
        w.next_multiple_of(32)
    } else {
        w
    };
    let y_sw = (mcus_x * 16).max(pad_w);
    let c_sw = (mcus_x * 8).max(pad_cw);
    let [y_strip, cb_strip, cr_strip, _, _, _, up_cb, up_cr] = fast_bufs;
    reuse_vec(y_strip, y_sw * 8, 128u8)?;
    reuse_vec(cb_strip, c_sw * 8, 128u8)?;
    reuse_vec(cr_strip, c_sw * 8, 128u8)?;
    let up_stride = (pad_cw * 2).max(pad_w);
    let up_rows = if level == SimdLevel::Avx2 {
        (262_144 / up_stride.max(1)).clamp(1, h.min(16))
    } else {
        1
    };
    reuse_vec(up_cb, up_stride * up_rows, 0u8)?;
    reuse_vec(up_cr, up_stride * up_rows, 0u8)?;
    prepare_out_u8(out, w * h * 3)?;

    dispatch_fast_ctx_with_level(
        level,
        (
            y_strip, cb_strip, cr_strip, up_cb, up_cr, out, warnings, resyncs,
        ),
        |(y_strip, cb_strip, cr_strip, up_cb, up_cr, out, warnings, resyncs)| {
            decode_seq_fast_422_inner(
                data, scan_start, w, pad_w, h, cw, pad_cw, mcus_x, mcus_y, ri, quants, scan_tbls,
                options, level, y_sw, c_sw, y_strip, cb_strip, cr_strip, up_cb, up_cr, out,
                warnings, resyncs,
            )
        },
        |(y_strip, cb_strip, cr_strip, up_cb, up_cr, out, warnings, resyncs)| {
            decode_seq_fast_422_inner(
                data, scan_start, w, pad_w, h, cw, pad_cw, mcus_x, mcus_y, ri, quants, scan_tbls,
                options, level, y_sw, c_sw, y_strip, cb_strip, cr_strip, up_cb, up_cr, out,
                warnings, resyncs,
            )
        },
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn decode_seq_fast_422_inner(
    data: &[u8],
    scan_start: usize,
    w: usize,
    pad_w: usize,
    h: usize,
    cw: usize,
    pad_cw: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    y_sw: usize,
    c_sw: usize,
    y_strip: &mut [u8],
    cb_strip: &mut [u8],
    cr_strip: &mut [u8],
    up_cb: &mut [u8],
    up_cr: &mut [u8],
    out: &mut [u8],
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let total_mcus = mcus_x * mcus_y;
    let (q0, q1, q2) = (quants[0], quants[1], quants[2]);
    let (dc0, ac0) = scan_tbls[0];
    let (dc1, ac1) = scan_tbls[1];
    let (dc2, ac2) = scan_tbls[2];
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = [0i64; 3];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_nat = [0i32; 64];
    let mut truncated = false;
    let mut bc = reader.cache();
    let fix_right_edge = pad_cw > cw && w >= 2 * cw;
    let edge_idx = 2 * cw - 1;
    let mut out_written = 0usize;

    for my in 0..mcus_y {
        if truncated {
            out[out_written..].fill(128);
            break;
        }
        for mx in 0..mcus_x {
            let yx = mx * 16;
            let cx = mx * 8;
            if truncated {
                idct_8bit_dc_only_strided(0, 1, &mut y_strip[yx..], y_sw);
                idct_8bit_dc_only_strided(0, 1, &mut y_strip[yx + 8..], y_sw);
                idct_8bit_dc_only_strided(0, 1, &mut cb_strip[cx..], c_sw);
                idct_8bit_dc_only_strided(0, 1, &mut cr_strip[cx..], c_sw);
                continue;
            }
            macro_rules! dec_422_blk {
                ($sc_pos:expr, $dc_t:expr, $ac_t:expr, $q:expr, $dst:expr, $stride:expr) => {
                    let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                        &mut bc,
                        $dc_t,
                        $ac_t,
                        &mut coeffs_nat,
                        options.strict,
                    )?;
                    let dc_val = prev_dc[$sc_pos] + i64::from(dc_diff);
                    prev_dc[$sc_pos] = dc_val;
                    let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                    if last_k > 0 {
                        idct_8bit_natural_sparse_strided_inlined(
                            &mut coeffs_nat,
                            dc_coef,
                            last_k,
                            $q,
                            $dst,
                            $stride,
                            level,
                        );
                    } else {
                        idct_8bit_dc_only_strided(dc_coef, $q.values[0], $dst, $stride);
                    }
                };
            }
            dec_422_blk!(0, dc0, ac0, q0, &mut y_strip[yx..], y_sw);
            dec_422_blk!(0, dc0, ac0, q0, &mut y_strip[yx + 8..], y_sw);
            dec_422_blk!(1, dc1, ac1, q1, &mut cb_strip[cx..], c_sw);
            dec_422_blk!(2, dc2, ac2, q2, &mut cr_strip[cx..], c_sw);
            if !options.strict && reader.hit_eof() && !truncated {
                *warnings += 1;
                reader.commit(bc);
                truncated = true;
            }
            mcu_idx += 1;
            if !truncated && ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 3];
                handle_fast_restart(
                    &mut reader,
                    &mut bc,
                    &mut rst_num,
                    options,
                    &mut truncated,
                    warnings,
                    resyncs,
                )?;
            }
        }

        let valid_rows = (h - my * 8).min(8);
        for r in 0..valid_rows {
            let cb_row = &cb_strip[r * c_sw..r * c_sw + pad_cw];
            let cr_row = &cr_strip[r * c_sw..r * c_sw + pad_cw];
            if options.fancy_upsampling {
                upsample_h2v1_fancy_row_with_level(cb_row, &mut up_cb[..pad_cw * 2], level);
                upsample_h2v1_fancy_row_with_level(cr_row, &mut up_cr[..pad_cw * 2], level);
                if fix_right_edge {
                    up_cb[edge_idx] = cb_row[cw - 1];
                    up_cr[edge_idx] = cr_row[cw - 1];
                }
            } else {
                for (ci, &v) in cb_row[..cw].iter().enumerate() {
                    up_cb[ci * 2] = v;
                    up_cb[ci * 2 + 1] = v;
                }
                for (ci, &v) in cr_row[..cw].iter().enumerate() {
                    up_cr[ci * 2] = v;
                    up_cr[ci * 2 + 1] = v;
                }
            }
            let yo = r * y_sw;
            emit_ycbcr_to_rgb_fast_rows(
                &y_strip[yo..],
                y_sw,
                up_cb,
                up_cr,
                pad_w,
                w,
                pad_w,
                1,
                out,
                out_written,
                level,
            );
            out_written += w * 3;
        }
    }
    *warnings += reader.take_bad_huff_warnings();
    if !truncated {
        reader.commit(bc);
    }
    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((ColorSpace::Rgb, reader.position(), next_m))
}

#[inline(never)]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_seq_fast_420(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    fast_bufs: &mut [Vec<u8>; 8],
    out: &mut Vec<u8>,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    // Pad chroma row width for AVX2 32-byte `upsample_h2v2_fancy_row` alignment (avoids scalar tail).
    let pad_cw = if level == SimdLevel::Avx2 && cw >= 3 {
        (cw - 2).next_multiple_of(32) + 2
    } else {
        cw
    };
    let pad_w = if level == SimdLevel::Avx2 && w >= 32 {
        w.next_multiple_of(32)
    } else {
        w
    };
    let y_sw = (mcus_x * 16).max(pad_w);
    let c_sw = (mcus_x * 8).max(pad_cw);
    let [
        y_strip,
        cb_strip,
        cr_strip,
        prev_y15,
        prev_cb7,
        prev_cr7,
        up_cb,
        up_cr,
    ] = fast_bufs;
    reuse_vec(y_strip, y_sw * 16, 128u8)?;
    reuse_vec(cb_strip, c_sw * 8, 128u8)?;
    reuse_vec(cr_strip, c_sw * 8, 128u8)?;
    reuse_vec(prev_y15, pad_w, 0u8)?;
    reuse_vec(prev_cb7, pad_cw, 128u8)?;
    reuse_vec(prev_cr7, pad_cw, 128u8)?;
    let up_stride = (pad_cw * 2).max(pad_w);
    let up_rows = if level == SimdLevel::Avx2 {
        (262_144 / up_stride.max(1)).clamp(1, h.min(16))
    } else {
        1
    };
    reuse_vec(up_cb, up_stride * up_rows, 0u8)?;
    reuse_vec(up_cr, up_stride * up_rows, 0u8)?;
    prepare_out_u8(out, w * h * 3)?;

    dispatch_fast_ctx_with_level(
        level,
        (
            y_strip, cb_strip, cr_strip, prev_y15, prev_cb7, prev_cr7, up_cb, up_cr, out, warnings,
            resyncs,
        ),
        |(
            y_strip,
            cb_strip,
            cr_strip,
            prev_y15,
            prev_cb7,
            prev_cr7,
            up_cb,
            up_cr,
            out,
            warnings,
            resyncs,
        )| {
            decode_seq_fast_420_inner(
                data, scan_start, w, pad_w, h, cw, pad_cw, ch, mcus_x, mcus_y, ri, quants,
                scan_tbls, options, level, y_sw, c_sw, y_strip, cb_strip, cr_strip, prev_y15,
                prev_cb7, prev_cr7, up_cb, up_cr, out, warnings, resyncs,
            )
        },
        |(
            y_strip,
            cb_strip,
            cr_strip,
            prev_y15,
            prev_cb7,
            prev_cr7,
            up_cb,
            up_cr,
            out,
            warnings,
            resyncs,
        )| {
            decode_seq_fast_420_inner(
                data, scan_start, w, pad_w, h, cw, pad_cw, ch, mcus_x, mcus_y, ri, quants,
                scan_tbls, options, level, y_sw, c_sw, y_strip, cb_strip, cr_strip, prev_y15,
                prev_cb7, prev_cr7, up_cb, up_cr, out, warnings, resyncs,
            )
        },
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn decode_seq_fast_420_inner(
    data: &[u8],
    scan_start: usize,
    w: usize,
    pad_w: usize,
    h: usize,
    cw: usize,
    pad_cw: usize,
    ch: usize,
    mcus_x: usize,
    mcus_y: usize,
    ri: usize,
    quants: [&QuantTable; 3],
    scan_tbls: [(&HuffDecodeTable, &HuffDecodeTable); 3],
    options: &DecodeOptions,
    level: SimdLevel,
    y_sw: usize,
    c_sw: usize,
    y_strip: &mut [u8],
    cb_strip: &mut [u8],
    cr_strip: &mut [u8],
    prev_y15: &mut [u8],
    prev_cb7: &mut [u8],
    prev_cr7: &mut [u8],
    up_cb: &mut [u8],
    up_cr: &mut [u8],
    out: &mut [u8],
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    #[repr(C, align(64))]
    struct AlignedCoeffs2([[i32; 64]; 2]);
    let total_mcus = mcus_x * mcus_y;
    let (q0, q1, q2) = (quants[0], quants[1], quants[2]);
    let (dc0, ac0) = scan_tbls[0];
    let (dc1, ac1) = scan_tbls[1];
    let (dc2, ac2) = scan_tbls[2];
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = [0i64; 3];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_pair = AlignedCoeffs2([[0i32; 64]; 2]);
    let mut has_held_row = false;
    let mut truncated = false;
    let mut out_written = 0usize;
    let mut bc = reader.cache();

    for my in 0..mcus_y {
        if truncated {
            out[out_written..].fill(128);
            break;
        }

        for mx in 0..mcus_x {
            let yx = mx * 16;
            let cx = mx * 8;
            if truncated {
                for &y_off in &[yx, yx + 8, 8 * y_sw + yx, 8 * y_sw + yx + 8] {
                    idct_8bit_dc_only_strided(0, 1, &mut y_strip[y_off..], y_sw);
                }
                idct_8bit_dc_only_strided(0, 1, &mut cb_strip[cx..], c_sw);
                idct_8bit_dc_only_strided(0, 1, &mut cr_strip[cx..], c_sw);
                continue;
            }
            for y_row_off in [0usize, 8 * y_sw] {
                let mut y_dc = [0i32; 2];
                let mut y_k = [0u8; 2];
                for j in 0..2usize {
                    let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                        &mut bc,
                        dc0,
                        ac0,
                        &mut coeffs_pair.0[j],
                        options.strict,
                    )?;
                    let dc_val = prev_dc[0] + i64::from(dc_diff);
                    prev_dc[0] = dc_val;
                    y_dc[j] = dc_val.clamp(-32768, 32767) as i32;
                    y_k[j] = last_k;
                }
                for j in 0..2usize {
                    let dst = &mut y_strip[y_row_off + yx + j * 8..];
                    if y_k[j] > 0 {
                        idct_8bit_natural_sparse_strided_inlined(
                            &mut coeffs_pair.0[j],
                            y_dc[j],
                            y_k[j],
                            q0,
                            dst,
                            y_sw,
                            level,
                        );
                    } else {
                        idct_8bit_dc_only_strided(y_dc[j], q0.values[0], dst, y_sw);
                    }
                }
            }
            let mut c_dc = [0i32; 2];
            let mut c_k = [0u8; 2];
            for (j, (dc_t, ac_t)) in [(dc1, ac1), (dc2, ac2)].into_iter().enumerate() {
                let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                    &mut bc,
                    dc_t,
                    ac_t,
                    &mut coeffs_pair.0[j],
                    options.strict,
                )?;
                let dc_val = prev_dc[j + 1] + i64::from(dc_diff);
                prev_dc[j + 1] = dc_val;
                c_dc[j] = dc_val.clamp(-32768, 32767) as i32;
                c_k[j] = last_k;
            }
            for (j, (c_strip, q_t)) in [(&mut *cb_strip, q1), (&mut *cr_strip, q2)]
                .into_iter()
                .enumerate()
            {
                let dst = &mut c_strip[cx..];
                if c_k[j] > 0 {
                    idct_8bit_natural_sparse_strided_inlined(
                        &mut coeffs_pair.0[j],
                        c_dc[j],
                        c_k[j],
                        q_t,
                        dst,
                        c_sw,
                        level,
                    );
                } else {
                    idct_8bit_dc_only_strided(c_dc[j], q_t.values[0], dst, c_sw);
                }
            }
            if !options.strict && reader.hit_eof() && !truncated {
                *warnings += 1;
                reader.commit(bc);
                truncated = true;
            }
            mcu_idx += 1;
            if !truncated && ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 3];
                handle_fast_restart(
                    &mut reader,
                    &mut bc,
                    &mut rst_num,
                    options,
                    &mut truncated,
                    warnings,
                    resyncs,
                )?;
            }
        }

        emit_420_mcu_row(
            my,
            mcus_y,
            w,
            pad_w,
            h,
            cw,
            pad_cw,
            ch,
            y_sw,
            c_sw,
            truncated,
            y_strip,
            cb_strip,
            cr_strip,
            prev_y15,
            prev_cb7,
            prev_cr7,
            up_cb,
            up_cr,
            out,
            &mut out_written,
            &mut has_held_row,
            level,
        );
    }
    *warnings += reader.take_bad_huff_warnings();
    if !truncated {
        reader.commit(bc);
    }
    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((ColorSpace::Rgb, reader.position(), next_m))
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn ycbcr_px_to_rgb(yv: u8, cb_s: i32, cr_s: i32, dst: &mut [u8]) {
    let yy = i32::from(yv);
    dst[0] = (yy + ((91881 * cr_s + 32768) >> 16)).clamp(0, 255) as u8;
    dst[1] = (yy + ((-22554 * cb_s - 46802 * cr_s + 32768) >> 16)).clamp(0, 255) as u8;
    dst[2] = (yy + ((116_130 * cb_s + 32768) >> 16)).clamp(0, 255) as u8;
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ycbcr_to_rgb_fast_strip(
    s0: &[u8],
    y_stride: usize,
    s1: &[u8],
    s2: &[u8],
    c_stride: usize,
    w: usize,
    out_stride: usize,
    rows: usize,
    out: &mut [u8],
    level: SimdLevel,
) {
    if rows == 0 {
        return;
    }
    dispatch_fast_ctx_with_level(
        level,
        &mut *out,
        |out| {
            for r in 0..rows {
                let yo = r * y_stride;
                let co = r * c_stride;
                let dst = &mut out[r * out_stride..r * out_stride + w * 3];
                for ((&yv, (&cbv, &crv)), px) in s0[yo..yo + w]
                    .iter()
                    .zip(s1[co..co + w].iter().zip(&s2[co..co + w]))
                    .zip(dst.chunks_exact_mut(3))
                {
                    ycbcr_px_to_rgb(yv, i32::from(cbv) - 128, i32::from(crv) - 128, px);
                }
            }
        },
        |_| {},
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_ycbcr_to_rgb_fast_rows(
    s0: &[u8],
    y_stride: usize,
    s1: &[u8],
    s2: &[u8],
    c_stride: usize,
    w: usize,
    pad_w: usize,
    rows: usize,
    out: &mut [u8],
    out_base: usize,
    level: SimdLevel,
) {
    if rows == 0 {
        return;
    }
    let out_len = out.len();
    if level == SimdLevel::Avx2 {
        let row_bytes = w * 3;
        let rem = out_len.saturating_sub(out_base);
        let pad_bytes = pad_w * 3;
        let full_pad_rows = if pad_w == w || rem >= (rows - 1) * row_bytes + pad_bytes {
            rows
        } else if rem < pad_bytes {
            0
        } else {
            ((rem - pad_bytes) / row_bytes + 1).min(rows)
        };
        if full_pad_rows > 0 {
            ycbcr_to_rgb_fast_strip(
                s0,
                y_stride,
                s1,
                s2,
                c_stride,
                pad_w,
                row_bytes,
                full_pad_rows,
                &mut out[out_base..],
                level,
            );
        }
        if full_pad_rows < rows {
            let y_off = full_pad_rows * y_stride;
            let c_off = full_pad_rows * c_stride;
            let dst_off = out_base + full_pad_rows * row_bytes;
            ycbcr_to_rgb_fast_strip(
                &s0[y_off..],
                y_stride,
                &s1[c_off..],
                &s2[c_off..],
                c_stride,
                w,
                row_bytes,
                rows - full_pad_rows,
                &mut out[dst_off..],
                level,
            );
        }
        return;
    }
    for r in 0..rows {
        let yo = r * y_stride;
        let co = r * c_stride;
        let dst_off = out_base + r * w * 3;
        let simd_w = if dst_off + pad_w * 3 <= out_len {
            pad_w
        } else {
            w
        };
        jpeg_ycbcr_to_rgb_planar_with_level(
            &s0[yo..yo + simd_w],
            &s1[co..co + simd_w],
            &s2[co..co + simd_w],
            &mut out[dst_off..dst_off + simd_w * 3],
            level,
        );
    }
}

#[inline(never)]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn emit_420_mcu_row(
    my: usize,
    mcus_y: usize,
    w: usize,
    pad_w: usize,
    h: usize,
    cw: usize,
    pad_cw: usize,
    ch: usize,
    y_sw: usize,
    c_sw: usize,
    truncated: bool,
    y_strip: &[u8],
    cb_strip: &[u8],
    cr_strip: &[u8],
    prev_y15: &mut [u8],
    prev_cb7: &mut [u8],
    prev_cr7: &mut [u8],
    up_cb: &mut [u8],
    up_cr: &mut [u8],
    out: &mut [u8],
    out_written: &mut usize,
    has_held_row: &mut bool,
    level: SimdLevel,
) {
    let mcu_y_start = my * 16;
    let mcu_rows = (h - mcu_y_start).min(16);
    let hold_last = !truncated && my + 1 < mcus_y && mcu_rows == 16;
    let emit_count = if hold_last { 15 } else { mcu_rows };
    let fix_right_edge = pad_cw > cw && w >= 2 * cw;
    let edge_idx = 2 * cw - 1;
    let up_slice_len = pad_cw * 2;
    let up_stride = up_slice_len.max(pad_w);

    if *has_held_row {
        let cb_next = &cb_strip[..pad_cw];
        let cr_next = &cr_strip[..pad_cw];
        upsample_h2v2_fancy_row_with_level(prev_cb7, cb_next, &mut up_cb[..up_slice_len], level);
        upsample_h2v2_fancy_row_with_level(prev_cr7, cr_next, &mut up_cr[..up_slice_len], level);
        if fix_right_edge {
            up_cb[edge_idx] =
                ((3 * u16::from(prev_cb7[cw - 1]) + u16::from(cb_next[cw - 1]) + 1) >> 2) as u8;
            up_cr[edge_idx] =
                ((3 * u16::from(prev_cr7[cw - 1]) + u16::from(cr_next[cw - 1]) + 1) >> 2) as u8;
        }
        emit_ycbcr_to_rgb_fast_rows(
            &prev_y15[..pad_w],
            pad_w,
            up_cb,
            up_cr,
            up_stride,
            w,
            pad_w,
            1,
            out,
            *out_written,
            level,
        );
        *out_written += w * 3;
        *has_held_row = false;
    }

    let c_strip_base = my * 8;

    if level == SimdLevel::Avx2 && emit_count > 0 && up_cb.len() >= up_stride * emit_count {
        for r in 0..emit_count {
            let y_abs = mcu_y_start + r;
            let cy = (y_abs >> 1).min(ch - 1);
            let cy_local = (cy - c_strip_base).min(7);
            let cb_cur = &cb_strip[cy_local * c_sw..cy_local * c_sw + pad_cw];
            let cr_cur = &cr_strip[cy_local * c_sw..cy_local * c_sw + pad_cw];
            let (cb_near, cr_near) = if (y_abs & 1) == 0 {
                if cy == 0 {
                    (cb_cur, cr_cur)
                } else if cy_local == 0 {
                    (&prev_cb7[..pad_cw], &prev_cr7[..pad_cw])
                } else {
                    let off = (cy_local - 1) * c_sw;
                    (&cb_strip[off..off + pad_cw], &cr_strip[off..off + pad_cw])
                }
            } else {
                let ny_local = ((cy + 1).min(ch - 1) - c_strip_base).min(7);
                let off = ny_local * c_sw;
                (&cb_strip[off..off + pad_cw], &cr_strip[off..off + pad_cw])
            };
            let uo = r * up_stride;
            upsample_h2v2_fancy_row_with_level(
                cb_cur,
                cb_near,
                &mut up_cb[uo..uo + up_slice_len],
                level,
            );
            upsample_h2v2_fancy_row_with_level(
                cr_cur,
                cr_near,
                &mut up_cr[uo..uo + up_slice_len],
                level,
            );
            if fix_right_edge {
                up_cb[uo + edge_idx] =
                    ((3 * u16::from(cb_cur[cw - 1]) + u16::from(cb_near[cw - 1]) + 1) >> 2) as u8;
                up_cr[uo + edge_idx] =
                    ((3 * u16::from(cr_cur[cw - 1]) + u16::from(cr_near[cw - 1]) + 1) >> 2) as u8;
            }
        }
        emit_ycbcr_to_rgb_fast_rows(
            y_strip,
            y_sw,
            up_cb,
            up_cr,
            up_stride,
            w,
            pad_w,
            emit_count,
            out,
            *out_written,
            level,
        );
        *out_written += emit_count * w * 3;
    } else {
        for r in 0..emit_count {
            let y_abs = mcu_y_start + r;
            let cy = (y_abs >> 1).min(ch - 1);
            let cy_local = (cy - c_strip_base).min(7);
            let cb_cur = &cb_strip[cy_local * c_sw..cy_local * c_sw + pad_cw];
            let cr_cur = &cr_strip[cy_local * c_sw..cy_local * c_sw + pad_cw];
            let (cb_near, cr_near) = if (y_abs & 1) == 0 {
                if cy == 0 {
                    (cb_cur, cr_cur)
                } else if cy_local == 0 {
                    (&prev_cb7[..pad_cw], &prev_cr7[..pad_cw])
                } else {
                    let off = (cy_local - 1) * c_sw;
                    (&cb_strip[off..off + pad_cw], &cr_strip[off..off + pad_cw])
                }
            } else {
                let ny_local = ((cy + 1).min(ch - 1) - c_strip_base).min(7);
                let off = ny_local * c_sw;
                (&cb_strip[off..off + pad_cw], &cr_strip[off..off + pad_cw])
            };
            upsample_h2v2_fancy_row_with_level(cb_cur, cb_near, &mut up_cb[..up_slice_len], level);
            upsample_h2v2_fancy_row_with_level(cr_cur, cr_near, &mut up_cr[..up_slice_len], level);
            if fix_right_edge {
                up_cb[edge_idx] =
                    ((3 * u16::from(cb_cur[cw - 1]) + u16::from(cb_near[cw - 1]) + 1) >> 2) as u8;
                up_cr[edge_idx] =
                    ((3 * u16::from(cr_cur[cw - 1]) + u16::from(cr_near[cw - 1]) + 1) >> 2) as u8;
            }
            let yo = r * y_sw;
            emit_ycbcr_to_rgb_fast_rows(
                &y_strip[yo..],
                y_sw,
                up_cb,
                up_cr,
                up_stride,
                w,
                pad_w,
                1,
                out,
                *out_written,
                level,
            );
            *out_written += w * 3;
        }
    }

    if hold_last {
        prev_y15.copy_from_slice(&y_strip[15 * y_sw..15 * y_sw + pad_w]);
        prev_cb7.copy_from_slice(&cb_strip[7 * c_sw..7 * c_sw + pad_cw]);
        prev_cr7.copy_from_slice(&cr_strip[7 * c_sw..7 * c_sw + pad_cw]);
        *has_held_row = true;
    } else if my + 1 < mcus_y {
        prev_cb7.copy_from_slice(&cb_strip[7 * c_sw..7 * c_sw + pad_cw]);
        prev_cr7.copy_from_slice(&cr_strip[7 * c_sw..7 * c_sw + pad_cw]);
    }
}

/// Fast MCU-row streaming sequential 8-bit decoder (`SOF0`/`SOF1`) for single-scan images.
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_streaming_sequential_u8(
    data: &[u8],
    scan_start: usize,
    frame: &FrameHeader,
    scan: &ScanHeader,
    tables: &Tables,
    dc_dec: &HuffDecSet,
    ac_dec: &HuffDecSet,
    jpeg_cs: ColorSpace,
    options: &DecodeOptions,
    strip_bufs: &mut StreamingStripBufs<u8>,
    fast_bufs: &mut [Vec<u8>; 8],
    out: &mut Vec<u8>,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, usize, Option<u8>)> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = usize::from(frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1));
    let max_v = usize::from(frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1));
    let mcus_x = w.div_ceil(max_h * 8);
    let mcus_y = h.div_ceil(max_v * 8);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(tables.restart_interval.unwrap_or(0));
    let level = SimdLevel::detect();

    for comp in &frame.components {
        if tables.quant[usize::from(comp.quant_tbl_no)].is_none() {
            return Err(JpegError::MissingTables("missing DQT quantization table"));
        }
    }

    let mut quants: [&QuantTable; 4] = [&QuantTable { values: [1; 64] }; 4];
    for (i, comp) in frame.components.iter().enumerate() {
        quants[i] = tables.quant[usize::from(comp.quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
    }

    let first_sc = &scan.components[0];
    let fallback_dc =
        resolve_dct_huff_table(first_sc.dc_tbl_no, dc_dec, false, options.strict, warnings)?;
    let fallback_ac =
        resolve_dct_huff_table(first_sc.ac_tbl_no, ac_dec, true, options.strict, warnings)?;
    let mut scan_tbls = [(fallback_dc, fallback_ac); 4];
    for (i, sc) in scan.components.iter().enumerate().skip(1) {
        let d_tbl = resolve_dct_huff_table(sc.dc_tbl_no, dc_dec, false, options.strict, warnings)?;
        let a_tbl = resolve_dct_huff_table(sc.ac_tbl_no, ac_dec, true, options.strict, warnings)?;
        scan_tbls[i] = (d_tbl, a_tbl);
    }

    let out_cs = match jpeg_cs {
        ColorSpace::YCbCr => ColorSpace::Rgb,
        ColorSpace::Ycck => ColorSpace::Cmyk,
        other => other,
    };

    // Fast path A: 1-component non-interleaved Grayscale IDCT directly into output scanlines (T.81 §A.2.2).
    if scan.components.len() == 1 {
        let blocks_x = w.div_ceil(8);
        let blocks_y = h.div_ceil(8);
        return decode_seq_fast_gray(
            data,
            scan_start,
            w,
            h,
            blocks_x,
            blocks_y,
            ri,
            quants[scan.components[0].comp_idx],
            scan_tbls[0],
            options,
            level,
            out,
            warnings,
            resyncs,
        );
    }

    // Fast path B: 4:4:4 YCbCr / RGB (`1x1`) directly to output without upsample scratch.
    if nc == 3
        && max_h == 1
        && max_v == 1
        && matches!(jpeg_cs, ColorSpace::YCbCr | ColorSpace::Rgb)
        && scan
            .components
            .iter()
            .enumerate()
            .all(|(i, s)| s.comp_idx == i)
    {
        return decode_seq_fast_444(
            data,
            scan_start,
            w,
            h,
            jpeg_cs,
            out_cs,
            mcus_x,
            mcus_y,
            ri,
            [quants[0], quants[1], quants[2]],
            [scan_tbls[0], scan_tbls[1], scan_tbls[2]],
            options,
            level,
            fast_bufs,
            out,
            warnings,
            resyncs,
        );
    }

    // Fast path C: 4:2:0 YCbCr (fancy upsampling on).
    if nc == 3
        && jpeg_cs == ColorSpace::YCbCr
        && options.fancy_upsampling
        && max_h == 2
        && max_v == 2
        && frame.components[0].h_samp == 2
        && frame.components[0].v_samp == 2
        && frame.components[1].h_samp == 1
        && frame.components[1].v_samp == 1
        && frame.components[2].h_samp == 1
        && frame.components[2].v_samp == 1
        && scan
            .components
            .iter()
            .enumerate()
            .all(|(i, s)| s.comp_idx == i)
    {
        return decode_seq_fast_420(
            data,
            scan_start,
            w,
            h,
            mcus_x,
            mcus_y,
            ri,
            [quants[0], quants[1], quants[2]],
            [scan_tbls[0], scan_tbls[1], scan_tbls[2]],
            options,
            level,
            fast_bufs,
            out,
            warnings,
            resyncs,
        );
    }

    // Fast path D: 4:2:2 YCbCr (`2x1, 1x1, 1x1`).
    if nc == 3
        && jpeg_cs == ColorSpace::YCbCr
        && max_h == 2
        && max_v == 1
        && frame.components[0].h_samp == 2
        && frame.components[0].v_samp == 1
        && frame.components[1].h_samp == 1
        && frame.components[1].v_samp == 1
        && frame.components[2].h_samp == 1
        && frame.components[2].v_samp == 1
        && scan
            .components
            .iter()
            .enumerate()
            .all(|(i, s)| s.comp_idx == i)
    {
        return decode_seq_fast_422(
            data,
            scan_start,
            w,
            h,
            mcus_x,
            mcus_y,
            ri,
            [quants[0], quants[1], quants[2]],
            [scan_tbls[0], scan_tbls[1], scan_tbls[2]],
            options,
            level,
            fast_bufs,
            out,
            warnings,
            resyncs,
        );
    }

    let out_bytes = w * h * nc;
    out.clear();
    if out.capacity() < out_bytes {
        out.try_reserve_exact(out_bytes)
            .map_err(|_| JpegError::LimitExceeded("output image allocation failed"))?;
    }

    // General multi-component streaming MCU-row decode (handles YCbCr 4:4:4/4:2:2/4:2:0/4:4:0/4:1:1/Custom,
    // YCCK, RGB, CMYK, Unknown).
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = [0i64; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_nat = [0i32; 64];
    prepare_streaming_strip_bufs_into(
        strip_bufs,
        frame,
        w,
        h,
        mcus_x,
        max_h,
        max_v,
        options.fancy_upsampling,
        128u8,
        0u8,
        false,
    )?;
    let StreamingStripBufs {
        vh,
        vv,
        cw,
        ch,
        strip_w,
        strips,
        prev_last_rows,
        held_full_rows,
        up_scratch,
        has_vert_fancy,
    } = strip_bufs;
    let (vh, vv, cw, ch, strip_w, has_vert_fancy) = (*vh, *vv, *cw, *ch, *strip_w, *has_vert_fancy);

    let mut has_held_row = false;
    let mut held_y_abs = 0usize;
    let mut truncated = false;
    let mut cmyk_rgb_tmp = [0u8; 1024 * 3];

    let emit_single_row = |y_abs: usize,
                           row_slices: [&[u8]; 4],
                           out_vec: &mut Vec<u8>,
                           cmyk_tmp: &mut [u8; 1024 * 3]| {
        let _ = y_abs;
        match jpeg_cs {
            ColorSpace::YCbCr => {
                let start = out_vec.len();
                out_vec.resize(start + w * 3, 0);
                jpeg_ycbcr_to_rgb_planar_with_level(
                    row_slices[0],
                    row_slices[1],
                    row_slices[2],
                    &mut out_vec[start..start + w * 3],
                    level,
                );
            }
            ColorSpace::Ycck => {
                let start = out_vec.len();
                out_vec.resize(start + w * 4, 0);
                let dst = &mut out_vec[start..start + w * 4];
                let mut off = 0usize;
                while off < w {
                    let cnt = (w - off).min(1024);
                    jpeg_ycbcr_to_rgb_planar_with_level(
                        &row_slices[0][off..off + cnt],
                        &row_slices[1][off..off + cnt],
                        &row_slices[2][off..off + cnt],
                        &mut cmyk_tmp[..cnt * 3],
                        level,
                    );
                    for (j, px) in dst[off * 4..(off + cnt) * 4]
                        .chunks_exact_mut(4)
                        .enumerate()
                    {
                        px[0] = 255 - cmyk_tmp[j * 3];
                        px[1] = 255 - cmyk_tmp[j * 3 + 1];
                        px[2] = 255 - cmyk_tmp[j * 3 + 2];
                        px[3] = row_slices[3][off + j];
                    }
                    off += cnt;
                }
            }
            _ => {
                let start = out_vec.len();
                out_vec.resize(start + w * nc, 0);
                let dst = &mut out_vec[start..start + w * nc];
                for x in 0..w {
                    for c in 0..nc {
                        dst[x * nc + c] = row_slices[c][x];
                    }
                }
            }
        }
    };

    let upsample_component_row = |c: usize,
                                  y_abs: usize,
                                  cur_row: &[u8],
                                  near_row: &[u8],
                                  scratch: &mut [u8]| {
        let c_vh = vh[c];
        let c_vv = vv[c];
        let c_cw = cw[c];
        if options.fancy_upsampling && max_h == c_vh * 2 && max_v == c_vv {
            upsample_h2v1_fancy_row_with_level(cur_row, scratch, level);
        } else if options.fancy_upsampling && max_h == c_vh && max_v == c_vv * 2 {
            upsample_h1v2_fancy_row_with_level(cur_row, near_row, scratch, (y_abs & 1) != 0, level);
        } else if options.fancy_upsampling && max_h == c_vh * 2 && max_v == c_vv * 2 {
            upsample_h2v2_fancy_row_with_level(cur_row, near_row, scratch, level);
        } else {
            for (x, dst_px) in scratch.iter_mut().enumerate().take(w) {
                let cx = ((x * c_vh) / max_h).min(c_cw - 1);
                *dst_px = cur_row[cx];
            }
        }
    };

    for my in 0..mcus_y {
        if truncated {
            // Remaining MCU rows are gray (128 in Y/Cb/Cr/K).
            let y_start = my * max_v * 8;
            let rem_rows = h - y_start;
            match jpeg_cs {
                ColorSpace::YCbCr => out.resize(out.len() + rem_rows * w * 3, 128),
                ColorSpace::Ycck => {
                    let start = out.len();
                    out.resize(start + rem_rows * w * 4, 127);
                    for px in out[start..].chunks_exact_mut(4) {
                        px[3] = 128;
                    }
                }
                _ => out.resize(out.len() + rem_rows * w * nc, 128),
            }
            break;
        }

        // Step 1: decode and IDCT one MCU row into component strip buffers.
        for mx in 0..mcus_x {
            if truncated {
                for (sc_pos, sc) in scan.components.iter().enumerate() {
                    let c = sc.comp_idx;
                    let sw = strip_w[c];
                    for dy in 0..vv[c] {
                        for dx in 0..vh[c] {
                            let bx = mx * vh[c] + dx;
                            let dst = &mut strips[c][(dy * 8) * sw + bx * 8..];
                            idct_8bit_dc_only_strided(0, 1, dst, sw);
                        }
                    }
                    let _ = sc_pos;
                }
                continue;
            }

            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let c = sc.comp_idx;
                let sw = strip_w[c];
                let q = quants[c];
                let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];

                for dy in 0..vv[c] {
                    for dx in 0..vh[c] {
                        let bx = mx * vh[c] + dx;
                        let (dc_diff, last_k, oob_warn) = reader.decode_seq_block_natural(
                            dc_tbl,
                            ac_tbl,
                            &mut coeffs_nat,
                            options.strict,
                        )?;
                        if oob_warn {
                            *warnings += 1;
                        }
                        let dc_val = prev_dc[sc_pos] + i64::from(dc_diff);
                        prev_dc[sc_pos] = dc_val;
                        let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                        let dst = &mut strips[c][(dy * 8) * sw + bx * 8..];
                        if last_k > 0 {
                            idct_8bit_natural_sparse_strided(
                                &mut coeffs_nat,
                                dc_coef,
                                last_k,
                                q,
                                dst,
                                sw,
                                level,
                            );
                        } else {
                            idct_8bit_dc_only_strided(dc_coef, q.values[0], dst, sw);
                        }
                    }
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() && !truncated {
                *warnings += 1;
                truncated = true;
            }

            mcu_idx += 1;
            if !truncated && ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 4];
                match reader
                    .align_and_expect_restart(rst_num, options.strict_restart || options.strict)
                {
                    Ok(resynced) => {
                        if resynced {
                            *resyncs += 1;
                            *warnings += 1;
                            if let Some(m) = reader.seen_marker()
                                && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                            {
                                truncated = true;
                            }
                        }
                    }
                    Err(JpegError::UnexpectedEof) if !options.strict && !options.strict_restart => {
                        *warnings += 1;
                        truncated = true;
                    }
                    Err(e) => return Err(e),
                }
                rst_num = (rst_num + 1) & 7;
            }
        }

        // Step 2: Flush any held row from `my - 1` using `my`'s first chroma row `strips[c][0..cw[c]]`.
        if has_held_row {
            let mut use_up = [false; 4];
            for c in 0..nc {
                if vv[c] * 2 == max_v {
                    upsample_component_row(
                        c,
                        held_y_abs,
                        &prev_last_rows[c][..cw[c]],
                        &strips[c][..cw[c]],
                        &mut up_scratch[c],
                    );
                    use_up[c] = true;
                }
            }
            let row_slices: [&[u8]; 4] = core::array::from_fn(|c| {
                if c >= nc {
                    &[][..]
                } else if use_up[c] {
                    &up_scratch[c][..w]
                } else {
                    &held_full_rows[c][..w]
                }
            });
            emit_single_row(held_y_abs, row_slices, out, &mut cmyk_rgb_tmp);
            has_held_row = false;
        }

        // Step 3: Emit scanlines for MCU row `my` (holding last row only if `has_vert_fancy && my + 1 < mcus_y`).
        let mcu_y_start = my * max_v * 8;
        let mcu_rows = (h - mcu_y_start).min(max_v * 8);
        let hold_last = !truncated && has_vert_fancy && my + 1 < mcus_y && mcu_rows == max_v * 8;
        let emit_count = if hold_last { mcu_rows - 1 } else { mcu_rows };

        for r in 0..emit_count {
            let y_abs = mcu_y_start + r;
            let mut use_up = [false; 4];
            for c in 0..nc {
                let c_vv = vv[c];
                let c_vh = vh[c];
                let c_cw = cw[c];
                let c_sw = strip_w[c];
                let c_strip_base = my * c_vv * 8;

                if c_vv == max_v && c_vh == max_h && c_cw == w {
                    continue;
                }
                if options.fancy_upsampling && max_v == c_vv * 2 {
                    let cy = (y_abs >> 1).min(ch[c] - 1);
                    let cy_local = (cy - c_strip_base).min(c_vv * 8 - 1);
                    let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                    let near_row = if (y_abs & 1) == 0 {
                        if cy == 0 {
                            cur_row
                        } else if cy_local == 0 {
                            &prev_last_rows[c][..c_cw]
                        } else {
                            &strips[c][(cy_local - 1) * c_sw..(cy_local - 1) * c_sw + c_cw]
                        }
                    } else {
                        let ny = (cy + 1).min(ch[c] - 1);
                        let ny_local = (ny - c_strip_base).min(c_vv * 8 - 1);
                        &strips[c][ny_local * c_sw..ny_local * c_sw + c_cw]
                    };
                    upsample_component_row(c, y_abs, cur_row, near_row, &mut up_scratch[c]);
                } else {
                    let cy = ((y_abs * c_vv) / max_v).min(ch[c] - 1);
                    let cy_local = (cy - c_strip_base).min(c_vv * 8 - 1);
                    let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                    upsample_component_row(c, y_abs, cur_row, cur_row, &mut up_scratch[c]);
                }
                use_up[c] = true;
            }
            let row_slices: [&[u8]; 4] = core::array::from_fn(|c| {
                if c >= nc {
                    &[][..]
                } else if use_up[c] {
                    &up_scratch[c][..w]
                } else {
                    let c_sw = strip_w[c];
                    &strips[c][r * c_sw..r * c_sw + w]
                }
            });
            emit_single_row(y_abs, row_slices, out, &mut cmyk_rgb_tmp);
        }

        if hold_last {
            let r = mcu_rows - 1;
            held_y_abs = mcu_y_start + r;
            has_held_row = true;
            for c in 0..nc {
                let c_vv = vv[c];
                let c_sw = strip_w[c];
                let c_cw = cw[c];
                let c_strip_base = my * c_vv * 8;
                if c_vv * 2 == max_v {
                    let last_local = (held_y_abs >> 1) - c_strip_base;
                    prev_last_rows[c]
                        .copy_from_slice(&strips[c][last_local * c_sw..last_local * c_sw + c_cw]);
                } else {
                    let cy_local = ((held_y_abs * c_vv) / max_v).min(ch[c] - 1) - c_strip_base;
                    if c_vv == max_v && vh[c] == max_h && c_cw == w {
                        held_full_rows[c]
                            .copy_from_slice(&strips[c][cy_local * c_sw..cy_local * c_sw + w]);
                    } else {
                        let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                        upsample_component_row(c, held_y_abs, cur_row, cur_row, &mut up_scratch[c]);
                        debug_assert!(held_full_rows[c].len() >= w);
                        held_full_rows[c][..w].copy_from_slice(&up_scratch[c][..w]);
                    }
                }
            }
        } else if has_vert_fancy && my + 1 < mcus_y {
            for c in 0..nc {
                if vv[c] * 2 == max_v {
                    let last_local = vv[c] * 8 - 1;
                    let c_sw = strip_w[c];
                    prev_last_rows[c]
                        .copy_from_slice(&strips[c][last_local * c_sw..last_local * c_sw + cw[c]]);
                }
            }
        }
    }

    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((out_cs, reader.position(), next_m))
}

/// Fast MCU-row streaming sequential 12-bit decoder (`SOF1`) for single-scan images.
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn decode_streaming_sequential_u12(
    data: &[u8],
    scan_start: usize,
    frame: &FrameHeader,
    scan: &ScanHeader,
    tables: &Tables,
    dc_dec: &HuffDecSet,
    ac_dec: &HuffDecSet,
    jpeg_cs: ColorSpace,
    options: &DecodeOptions,
    warnings: &mut usize,
    resyncs: &mut usize,
) -> Result<(ColorSpace, Vec<u16>, usize, Option<u8>)> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = usize::from(frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1));
    let max_v = usize::from(frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1));
    let mcus_x = w.div_ceil(max_h * 8);
    let mcus_y = h.div_ceil(max_v * 8);
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(tables.restart_interval.unwrap_or(0));
    let level = SimdLevel::detect();

    for comp in &frame.components {
        if tables.quant[usize::from(comp.quant_tbl_no)].is_none() {
            return Err(JpegError::MissingTables("missing DQT quantization table"));
        }
    }
    let mut quants: [&QuantTable; 4] = [&QuantTable { values: [1; 64] }; 4];
    for (i, comp) in frame.components.iter().enumerate() {
        quants[i] = tables.quant[usize::from(comp.quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
    }

    let mut scan_tbls = Vec::with_capacity(nc);
    for sc in &scan.components {
        let d_tbl = resolve_dct_huff_table(sc.dc_tbl_no, dc_dec, false, options.strict, warnings)?;
        let a_tbl = resolve_dct_huff_table(sc.ac_tbl_no, ac_dec, true, options.strict, warnings)?;
        scan_tbls.push((d_tbl, a_tbl));
    }

    let out_cs = match jpeg_cs {
        ColorSpace::YCbCr => ColorSpace::Rgb,
        ColorSpace::Ycck => ColorSpace::Cmyk,
        other => other,
    };
    let mut out = Vec::new();
    out.try_reserve_exact(w * h * nc)
        .map_err(|_| JpegError::LimitExceeded("output image allocation failed"))?;

    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut bc = reader.cache();
    let mut prev_dc = [0i64; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut coeffs_nat = [0i32; 64];

    if scan.components.len() == 1 {
        let blocks_x = w.div_ceil(8);
        let blocks_y = h.div_ceil(8);
        let total_blocks = blocks_x * blocks_y;
        let q = quants[scan.components[0].comp_idx];
        let (dc_tbl, ac_tbl) = scan_tbls[0];
        let mut edge_blk = [0u16; 64];
        let mut truncated = false;
        for my in 0..blocks_y {
            let y_start = my * 8;
            let valid_rows = (h - y_start).min(8);
            let out_base = out.len();
            out.resize(out_base + valid_rows * w, 2048);
            if truncated {
                continue;
            }
            for mx in 0..blocks_x {
                let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                    &mut bc,
                    dc_tbl,
                    ac_tbl,
                    &mut coeffs_nat,
                    options.strict,
                )?;
                prev_dc[0] += i64::from(dc_diff);
                let dc_coef = prev_dc[0].clamp(-32768, 32767) as i32;
                let x_start = mx * 8;
                if valid_rows == 8 && x_start + 8 <= w {
                    idct_12bit_natural_sparse_strided(
                        &mut coeffs_nat,
                        dc_coef,
                        last_k,
                        q,
                        &mut out[out_base + x_start..],
                        w,
                        level,
                    );
                } else {
                    idct_12bit_natural_sparse_strided(
                        &mut coeffs_nat,
                        dc_coef,
                        last_k,
                        q,
                        &mut edge_blk,
                        8,
                        level,
                    );
                    let cols = (w - x_start).min(8);
                    for py in 0..valid_rows {
                        let dst_off = out_base + py * w + x_start;
                        out[dst_off..dst_off + cols]
                            .copy_from_slice(&edge_blk[py * 8..py * 8 + cols]);
                    }
                }
                *warnings += reader.take_bad_huff_warnings();
                if reader.hit_eof() {
                    *warnings += 1;
                    reader.commit(bc);
                    truncated = true;
                    break;
                }
                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_blocks && mcu_idx.is_multiple_of(ri) {
                    prev_dc = [0i64; 4];
                    reader.commit(bc);
                    match reader
                        .align_and_expect_restart(rst_num, options.strict_restart || options.strict)
                    {
                        Ok(resynced) => {
                            if resynced {
                                *resyncs += 1;
                                *warnings += 1;
                                if let Some(m) = reader.seen_marker()
                                    && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                                {
                                    truncated = true;
                                    break;
                                }
                            }
                        }
                        Err(JpegError::UnexpectedEof)
                            if !options.strict && !options.strict_restart =>
                        {
                            *warnings += 1;
                            truncated = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                    bc = reader.cache();
                    rst_num = (rst_num + 1) & 7;
                }
            }
        }
        if !truncated {
            reader.commit(bc);
        }
        let next_m = if truncated {
            None
        } else {
            reader.finish_scan()
        };
        return Ok((ColorSpace::Grayscale, out, reader.position(), next_m));
    }

    let StreamingStripBufs {
        vh,
        vv,
        cw,
        ch,
        strip_w,
        mut strips,
        mut prev_last_rows,
        mut held_full_rows,
        mut up_scratch,
        has_vert_fancy,
    } = alloc_streaming_strip_bufs(
        frame,
        w,
        h,
        mcus_x,
        max_h,
        max_v,
        options.fancy_upsampling,
        2048u16,
        0u16,
        true,
    )?;

    let upsample_u16_row =
        |c: usize, y_abs: usize, cur_row: &[u16], near_row: &[u16], scratch: &mut [u16]| {
            let c_vh = vh[c];
            let c_vv = vv[c];
            let c_cw = cw[c];
            if options.fancy_upsampling && c_cw > 2 && max_h == c_vh * 2 && max_v == c_vv {
                upsample_h2v1_fancy_row_u16(cur_row, scratch);
            } else if options.fancy_upsampling && max_h == c_vh && max_v == c_vv * 2 {
                upsample_h1v2_fancy_row_u16(cur_row, near_row, scratch, (y_abs & 1) != 0);
            } else if options.fancy_upsampling && c_cw > 2 && max_h == c_vh * 2 && max_v == c_vv * 2
            {
                upsample_h2v2_fancy_row_u16(cur_row, near_row, scratch);
            } else {
                for (x, dst_px) in scratch.iter_mut().enumerate().take(w) {
                    let cx = ((x * c_vh) / max_h).min(c_cw - 1);
                    *dst_px = cur_row[cx];
                }
            }
        };

    let emit_row_u16 = |row_slices: [&[u16]; 4], out_vec: &mut Vec<u16>| {
        let start = out_vec.len();
        out_vec.resize(start + w * nc, 0);
        match jpeg_cs {
            ColorSpace::YCbCr => {
                ycbcr_planes_to_rgb_12_unchecked(
                    row_slices[0],
                    row_slices[1],
                    row_slices[2],
                    &mut out_vec[start..start + w * 3],
                );
            }
            ColorSpace::Ycck => {
                ycck_planes_to_cmyk_12_unchecked(
                    row_slices[0],
                    row_slices[1],
                    row_slices[2],
                    row_slices[3],
                    &mut out_vec[start..start + w * 4],
                );
            }
            _ => {
                let dst = &mut out_vec[start..start + w * nc];
                for x in 0..w {
                    for c in 0..nc {
                        dst[x * nc + c] = row_slices[c][x];
                    }
                }
            }
        }
    };

    let mut has_held_row = false;
    let mut held_y_abs = 0usize;
    let mut truncated = false;

    for my in 0..mcus_y {
        if truncated {
            let y_start = my * max_v * 8;
            let rem_rows = h - y_start;
            let fill = if jpeg_cs == ColorSpace::Ycck {
                // Y=2048, Cb=2048, Cr=2048 -> R=G=B=2048 -> CMY=2047
                let start = out.len();
                out.resize(start + rem_rows * w * 4, 2047);
                for px in out[start..].chunks_exact_mut(4) {
                    px[3] = 2048;
                }
                false
            } else {
                true
            };
            if fill {
                out.resize(out.len() + rem_rows * w * nc, 2048);
            }
            break;
        }

        for mx in 0..mcus_x {
            if truncated {
                for sc in &scan.components {
                    let c = sc.comp_idx;
                    let sw = strip_w[c];
                    for dy in 0..vv[c] {
                        for dx in 0..vh[c] {
                            let bx = mx * vh[c] + dx;
                            idct_12bit_dc_only_strided(
                                0,
                                1,
                                &mut strips[c][(dy * 8) * sw + bx * 8..],
                                sw,
                                level,
                            );
                        }
                    }
                }
                continue;
            }
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let c = sc.comp_idx;
                let sw = strip_w[c];
                let q = quants[c];
                let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                for dy in 0..vv[c] {
                    for dx in 0..vh[c] {
                        let bx = mx * vh[c] + dx;
                        let (dc_diff, last_k) = reader.decode_seq_block_natural_cached(
                            &mut bc,
                            dc_tbl,
                            ac_tbl,
                            &mut coeffs_nat,
                            options.strict,
                        )?;
                        let dc_val = prev_dc[sc_pos] + i64::from(dc_diff);
                        prev_dc[sc_pos] = dc_val;
                        let dc_coef = dc_val.clamp(-32768, 32767) as i32;
                        let dst = &mut strips[c][(dy * 8) * sw + bx * 8..];
                        idct_12bit_natural_sparse_strided(
                            &mut coeffs_nat,
                            dc_coef,
                            last_k,
                            q,
                            dst,
                            sw,
                            level,
                        );
                    }
                }
            }
            if !options.strict && reader.hit_eof() && !truncated {
                *warnings += 1;
                reader.commit(bc);
                truncated = true;
            }
            mcu_idx += 1;
            if !truncated && ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 4];
                reader.commit(bc);
                match reader
                    .align_and_expect_restart(rst_num, options.strict_restart || options.strict)
                {
                    Ok(resynced) => {
                        if resynced {
                            *resyncs += 1;
                            *warnings += 1;
                            if let Some(m) = reader.seen_marker()
                                && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                            {
                                truncated = true;
                            }
                        }
                    }
                    Err(JpegError::UnexpectedEof) if !options.strict && !options.strict_restart => {
                        *warnings += 1;
                        truncated = true;
                    }
                    Err(e) => return Err(e),
                }
                if !truncated {
                    bc = reader.cache();
                }
                rst_num = (rst_num + 1) & 7;
            }
        }

        if has_held_row {
            let mut use_up = [false; 4];
            for c in 0..nc {
                if vv[c] * 2 == max_v && (max_h == vh[c] || cw[c] > 2) {
                    upsample_u16_row(
                        c,
                        held_y_abs,
                        &prev_last_rows[c][..cw[c]],
                        &strips[c][..cw[c]],
                        &mut up_scratch[c],
                    );
                    use_up[c] = true;
                }
            }
            let row_slices: [&[u16]; 4] = core::array::from_fn(|c| {
                if c >= nc {
                    &[][..]
                } else if use_up[c] {
                    &up_scratch[c][..w]
                } else {
                    &held_full_rows[c][..w]
                }
            });
            emit_row_u16(row_slices, &mut out);
            has_held_row = false;
        }

        let mcu_y_start = my * max_v * 8;
        let mcu_rows = (h - mcu_y_start).min(max_v * 8);
        let hold_last = !truncated && has_vert_fancy && my + 1 < mcus_y && mcu_rows == max_v * 8;
        let emit_count = if hold_last { mcu_rows - 1 } else { mcu_rows };

        for r in 0..emit_count {
            let y_abs = mcu_y_start + r;
            let mut use_up = [false; 4];
            for c in 0..nc {
                let c_vv = vv[c];
                let c_vh = vh[c];
                let c_cw = cw[c];
                let c_sw = strip_w[c];
                let c_strip_base = my * c_vv * 8;
                if c_vv == max_v && c_vh == max_h && c_cw == w {
                    continue;
                }
                if options.fancy_upsampling && max_v == c_vv * 2 && (max_h == c_vh || c_cw > 2) {
                    let cy = (y_abs >> 1).min(ch[c] - 1);
                    let cy_local = (cy - c_strip_base).min(c_vv * 8 - 1);
                    let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                    let near_row = if (y_abs & 1) == 0 {
                        if cy == 0 {
                            cur_row
                        } else if cy_local == 0 {
                            &prev_last_rows[c][..c_cw]
                        } else {
                            &strips[c][(cy_local - 1) * c_sw..(cy_local - 1) * c_sw + c_cw]
                        }
                    } else {
                        let ny = (cy + 1).min(ch[c] - 1);
                        let ny_local = (ny - c_strip_base).min(c_vv * 8 - 1);
                        &strips[c][ny_local * c_sw..ny_local * c_sw + c_cw]
                    };
                    upsample_u16_row(c, y_abs, cur_row, near_row, &mut up_scratch[c]);
                } else {
                    let cy = ((y_abs * c_vv) / max_v).min(ch[c] - 1);
                    let cy_local = (cy - c_strip_base).min(c_vv * 8 - 1);
                    let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                    upsample_u16_row(c, y_abs, cur_row, cur_row, &mut up_scratch[c]);
                }
                use_up[c] = true;
            }
            let row_slices: [&[u16]; 4] = core::array::from_fn(|c| {
                if c >= nc {
                    &[][..]
                } else if use_up[c] {
                    &up_scratch[c][..w]
                } else {
                    let c_sw = strip_w[c];
                    &strips[c][r * c_sw..r * c_sw + w]
                }
            });
            emit_row_u16(row_slices, &mut out);
        }

        if hold_last {
            let r = mcu_rows - 1;
            held_y_abs = mcu_y_start + r;
            has_held_row = true;
            for c in 0..nc {
                let c_vv = vv[c];
                let c_sw = strip_w[c];
                let c_cw = cw[c];
                let c_strip_base = my * c_vv * 8;
                if c_vv * 2 == max_v && (max_h == vh[c] || c_cw > 2) {
                    let last_local = (held_y_abs >> 1) - c_strip_base;
                    prev_last_rows[c]
                        .copy_from_slice(&strips[c][last_local * c_sw..last_local * c_sw + c_cw]);
                } else {
                    let cy_local = ((held_y_abs * c_vv) / max_v).min(ch[c] - 1) - c_strip_base;
                    if c_vv == max_v && vh[c] == max_h && c_cw == w {
                        held_full_rows[c]
                            .copy_from_slice(&strips[c][cy_local * c_sw..cy_local * c_sw + w]);
                    } else {
                        let cur_row = &strips[c][cy_local * c_sw..cy_local * c_sw + c_cw];
                        upsample_u16_row(c, held_y_abs, cur_row, cur_row, &mut up_scratch[c]);
                        held_full_rows[c][..w].copy_from_slice(&up_scratch[c][..w]);
                    }
                }
            }
        } else if has_vert_fancy && my + 1 < mcus_y {
            for c in 0..nc {
                if vv[c] * 2 == max_v && (max_h == vh[c] || cw[c] > 2) {
                    let last_local = vv[c] * 8 - 1;
                    let c_sw = strip_w[c];
                    prev_last_rows[c]
                        .copy_from_slice(&strips[c][last_local * c_sw..last_local * c_sw + cw[c]]);
                }
            }
        }
    }

    *warnings += reader.take_bad_huff_warnings();
    if !truncated {
        reader.commit(bc);
    }
    let next_m = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((out_cs, out, reader.position(), next_m))
}

struct DecodedMeta {
    width: u32,
    height: u32,
    precision: u8,
    color_space: ColorSpace,
    jpeg_color_space: ColorSpace,
    sof_kind: SofKind,
    components: Vec<ComponentSpec>,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    restart_interval: u16,
    restart_resyncs: usize,
    warnings: usize,
}

fn decode_internal(
    data: &[u8],
    external_tables: Option<&Tables>,
    options: &DecodeOptions,
) -> Result<DecodedImage> {
    let mut ws = DecodeWorkspace::new();
    let meta = decode_internal_ws(data, external_tables, options, &mut ws)?;
    let samples = if meta.precision <= 8 {
        SampleBuffer::U8(core::mem::take(&mut ws.out_u8))
    } else {
        SampleBuffer::U16(core::mem::take(&mut ws.out_u16))
    };
    Ok(DecodedImage {
        width: meta.width,
        height: meta.height,
        precision: meta.precision,
        color_space: meta.color_space,
        jpeg_color_space: meta.jpeg_color_space,
        sof_kind: meta.sof_kind,
        components: meta.components,
        jfif: meta.jfif,
        adobe: meta.adobe,
        restart_interval: meta.restart_interval,
        restart_resyncs: meta.restart_resyncs,
        warnings: meta.warnings,
        samples,
    })
}

fn decode_internal_ws(
    data: &[u8],
    external_tables: Option<&Tables>,
    options: &DecodeOptions,
    ws: &mut DecodeWorkspace,
) -> Result<DecodedMeta> {
    let prefix = parse_until_sof_or_sos(data, external_tables, options, false)?;
    let frame = prefix.frame.expect("SOS guarantees SOF");
    let tables = prefix.tables;
    let jpeg_cs = infer_color_space(&frame, prefix.jfif, prefix.adobe);
    let nc = frame.components.len();

    let first_sos_payload = prefix
        .first_sos_payload
        .expect("SOS guarantees first SOS payload");
    let first_scan_pos = prefix
        .first_sos_pos
        .expect("SOS guarantees first scan position");
    let first_scan = parse_sos(first_sos_payload, &frame)?;

    // Stream 8-bit or 12-bit single-scan baseline/extended-sequential directly to output pixels!
    if !frame.kind.is_progressive()
        && !frame.kind.is_lossless()
        && (frame.precision <= 8 || (frame.precision == 12 && nc <= 4))
        && first_scan.components.len() == nc
        && options.max_scans >= 1
    {
        ws.ensure_huff_decoders(&tables)?;
        let mut warnings = prefix.warnings;
        let mut total_resyncs = 0usize;

        let (out_cs, end_pos, next_marker) = if frame.precision <= 8 {
            let DecodeWorkspace {
                out_u8,
                strip_bufs,
                fast_bufs,
                dc_dec,
                ac_dec,
                ..
            } = ws;
            decode_streaming_sequential_u8(
                data,
                first_scan_pos,
                &frame,
                &first_scan,
                &tables,
                dc_dec,
                ac_dec,
                jpeg_cs,
                options,
                strip_bufs,
                fast_bufs,
                out_u8,
                &mut warnings,
                &mut total_resyncs,
            )?
        } else {
            let (cs, out_u16, ep, nm) = decode_streaming_sequential_u12(
                data,
                first_scan_pos,
                &frame,
                &first_scan,
                &tables,
                &ws.dc_dec,
                &ws.ac_dec,
                jpeg_cs,
                options,
                &mut warnings,
                &mut total_resyncs,
            )?;
            ws.out_u16 = out_u16;
            (cs, ep, nm)
        };

        let restart_interval = if let Some(m) = next_marker
            && m != MARKER_EOI
        {
            ws.has_huff_cache = false;
            let mut owned_tables = tables.into_owned();
            let _ = advance_to_next_scan(
                data,
                end_pos,
                Some(m),
                &mut owned_tables,
                &mut ws.dc_dec,
                &mut ws.ac_dec,
                options.strict,
                &mut warnings,
            )?;
            owned_tables.restart_interval.unwrap_or(0)
        } else {
            tables.restart_interval.unwrap_or(0)
        };

        return Ok(DecodedMeta {
            width: u32::from(frame.width),
            height: u32::from(frame.height),
            precision: frame.precision,
            color_space: out_cs,
            jpeg_color_space: jpeg_cs,
            sof_kind: frame.kind,
            components: frame.components,
            jfif: prefix.jfif,
            adobe: prefix.adobe,
            restart_interval,
            restart_resyncs: total_resyncs,
            warnings,
        });
    }

    // Fast direct-to-interleaved 8-bit `SOF3` lossless decode (`1x1`, `pt == 0`, `ri == 0`).
    if frame.kind.is_lossless()
        && frame.precision == 8
        && first_scan.al == 0
        && first_scan.components.len() == nc
        && (nc == 1 || nc == 3)
        && frame
            .components
            .iter()
            .all(|c| c.h_samp == 1 && c.v_samp == 1)
        && first_scan
            .components
            .iter()
            .enumerate()
            .all(|(i, sc)| sc.comp_idx == i)
        && tables.restart_interval.unwrap_or(0) == 0
        && !matches!(jpeg_cs, ColorSpace::YCbCr | ColorSpace::Ycck)
        && options.max_scans >= 1
    {
        ws.ensure_huff_decoders(&tables)?;
        let t0 = ws.dc_dec[usize::from(first_scan.components[0].dc_tbl_no)]
            .as_ref()
            .ok_or(JpegError::MissingTables(
                "lossless scan missing DC Huffman table",
            ))?;
        let t1 = if nc > 1 {
            ws.dc_dec[usize::from(first_scan.components[1].dc_tbl_no)]
                .as_ref()
                .ok_or(JpegError::MissingTables(
                    "lossless scan missing DC Huffman table",
                ))?
        } else {
            t0
        };
        let t2 = if nc > 2 {
            ws.dc_dec[usize::from(first_scan.components[2].dc_tbl_no)]
                .as_ref()
                .ok_or(JpegError::MissingTables(
                    "lossless scan missing DC Huffman table",
                ))?
        } else {
            t0
        };

        let w = usize::from(frame.width);
        let h = usize::from(frame.height);
        reuse_vec(&mut ws.out_u8, w * h * nc, 0u8)?;
        let mut warnings = prefix.warnings;
        let (end_pos, next_marker) = decode_lossless_u8_interleaved(
            data,
            first_scan_pos,
            w,
            h,
            nc,
            first_scan.ss,
            &[t0, t1, t2],
            options.strict,
            &mut warnings,
            &mut ws.out_u8,
        )?;
        if let Some(m) = next_marker
            && m != MARKER_EOI
        {
            ws.has_huff_cache = false;
            let mut owned_tables = tables.into_owned();
            let _ = advance_to_next_scan(
                data,
                end_pos,
                Some(m),
                &mut owned_tables,
                &mut ws.dc_dec,
                &mut ws.ac_dec,
                options.strict,
                &mut warnings,
            )?;
        }
        return Ok(DecodedMeta {
            width: u32::from(frame.width),
            height: u32::from(frame.height),
            precision: frame.precision,
            color_space: jpeg_cs,
            jpeg_color_space: jpeg_cs,
            sof_kind: frame.kind,
            components: frame.components,
            jfif: prefix.jfif,
            adobe: prefix.adobe,
            restart_interval: 0,
            restart_resyncs: 0,
            warnings,
        });
    }

    let img = if !frame.kind.is_lossless() && frame.precision <= 8 {
        let dct = decode_dct_blocks_from_prefix(
            data,
            frame,
            tables.into_owned(),
            jpeg_cs,
            prefix.jfif,
            prefix.adobe,
            first_sos_payload.to_vec(),
            first_scan_pos,
            prefix.warnings,
            options,
            false,
            false,
        )?;
        reconstruct_dct_blocks_u8(dct, options)?
    } else {
        let core = decode_planes_core_from_prefix(
            data,
            frame,
            tables.into_owned(),
            jpeg_cs,
            prefix.jfif,
            prefix.adobe,
            first_sos_payload.to_vec(),
            first_scan_pos,
            prefix.warnings,
            options,
            false,
            false,
        )?;

        let w = usize::from(core.frame.width);
        let h = usize::from(core.frame.height);
        let max_h = core
            .frame
            .components
            .iter()
            .map(|c| c.h_samp)
            .max()
            .unwrap_or(1);
        let max_v = core
            .frame
            .components
            .iter()
            .map(|c| c.v_samp)
            .max()
            .unwrap_or(1);

        let (out_cs, samples) = match core.planes {
            RawPlanes::U8(mut planes) => {
                if core.jpeg_cs == ColorSpace::Grayscale {
                    (ColorSpace::Grayscale, SampleBuffer::U8(planes.remove(0)))
                } else {
                    let cs = core.jpeg_cs;
                    upsample_and_pack_u8(
                        &core.frame,
                        cs,
                        &core.plane_dims,
                        &mut planes,
                        w,
                        h,
                        options.fancy_upsampling,
                    )?
                }
            }
            RawPlanes::U16(mut planes) => {
                if core.jpeg_cs == ColorSpace::Grayscale {
                    (ColorSpace::Grayscale, SampleBuffer::U16(planes.remove(0)))
                } else {
                    let mut up: Vec<Vec<u16>> = Vec::with_capacity(nc);
                    for (i, comp) in core.frame.components.iter().enumerate() {
                        let (cw, ch) = core.plane_dims[i];
                        if cw == w && ch == h && comp.h_samp == max_h && comp.v_samp == max_v {
                            up.push(core::mem::take(&mut planes[i]));
                        } else {
                            let upsampled = upsample_plane_u16(
                                &planes[i],
                                cw,
                                ch,
                                w,
                                h,
                                comp.h_samp,
                                comp.v_samp,
                                max_h,
                                max_v,
                                options.fancy_upsampling,
                            )?
                            .into_owned();
                            planes[i] = Vec::new();
                            up.push(upsampled);
                        }
                    }
                    drop(planes);
                    match core.jpeg_cs {
                        ColorSpace::YCbCr if core.frame.precision == 12 => {
                            let mut rgb = try_vec(w * h * 3, 0u16)?;
                            ycbcr_planes_to_rgb_12_unchecked(&up[0], &up[1], &up[2], &mut rgb);
                            (ColorSpace::Rgb, SampleBuffer::U16(rgb))
                        }
                        ColorSpace::Ycck if core.frame.precision == 12 => {
                            let mut cmyk = try_vec(w * h * 4, 0u16)?;
                            ycck_planes_to_cmyk_12_unchecked(
                                &up[0], &up[1], &up[2], &up[3], &mut cmyk,
                            );
                            (ColorSpace::Cmyk, SampleBuffer::U16(cmyk))
                        }
                        other => {
                            let mut interleaved = try_vec(w * h * nc, 0u16)?;
                            for px in 0..(w * h) {
                                for c in 0..nc {
                                    interleaved[px * nc + c] = up[c][px];
                                }
                            }
                            (other, SampleBuffer::U16(interleaved))
                        }
                    }
                }
            }
        };

        DecodedImage {
            width: u32::from(core.frame.width),
            height: u32::from(core.frame.height),
            precision: core.frame.precision,
            color_space: out_cs,
            jpeg_color_space: core.jpeg_cs,
            sof_kind: core.frame.kind,
            components: core.frame.components,
            jfif: core.jfif,
            adobe: core.adobe,
            restart_interval: core.restart_interval,
            restart_resyncs: core.resyncs,
            warnings: core.warnings,
            samples,
        }
    };
    match img.samples {
        SampleBuffer::U8(v) => ws.out_u8 = v,
        SampleBuffer::U16(v) => ws.out_u16 = v,
    }
    Ok(DecodedMeta {
        width: img.width,
        height: img.height,
        precision: img.precision,
        color_space: img.color_space,
        jpeg_color_space: img.jpeg_color_space,
        sof_kind: img.sof_kind,
        components: img.components,
        jfif: img.jfif,
        adobe: img.adobe,
        restart_interval: img.restart_interval,
        restart_resyncs: img.restart_resyncs,
        warnings: img.warnings,
    })
}

struct DecodedDctBlocks {
    frame: FrameHeader,
    tables: Tables,
    jpeg_cs: ColorSpace,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    plane_dims: Vec<(usize, usize)>,
    comp_block_dims: Vec<(usize, usize)>,
    comp_blocks: Vec<Vec<[i16; 64]>>,
    resyncs: usize,
    warnings: usize,
}

#[allow(clippy::too_many_arguments)]
fn decode_dct_blocks_from_prefix(
    data: &[u8],
    frame: FrameHeader,
    mut tables: Tables,
    jpeg_cs: ColorSpace,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    mut cur_sos_payload: Vec<u8>,
    mut scan_pos: usize,
    mut warnings: usize,
    options: &DecodeOptions,
    keep_mcu_unit_pad: bool,
    is_raw: bool,
) -> Result<DecodedDctBlocks> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);

    let mut plane_dims = Vec::with_capacity(nc);
    for (idx, c) in frame.components.iter().enumerate() {
        let mut cw = (w * usize::from(c.h_samp)).div_ceil(usize::from(max_h));
        let mut ch = (h * usize::from(c.v_samp)).div_ceil(usize::from(max_v));
        if keep_mcu_unit_pad && idx == 0 {
            let hs = usize::from(c.h_samp);
            let vs = usize::from(c.v_samp);
            cw = w.div_ceil(hs) * hs;
            ch = h.div_ceil(vs) * vs;
        }
        plane_dims.push((cw, ch));
    }

    validate_dct_decode_memory(
        &frame,
        &plane_dims,
        jpeg_cs,
        options,
        is_raw,
        keep_mcu_unit_pad,
    )?;

    let mut dc_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    let mut ac_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    rebuild_huff_decoders_prog(&tables, &mut dc_dec, &mut ac_dec)?;

    let mut scans_seen = 0usize;
    let mut total_resyncs = 0usize;

    let mcus_x = w.div_ceil(usize::from(max_h) * 8);
    let mcus_y = h.div_ceil(usize::from(max_v) * 8);
    let mut comp_block_dims = Vec::with_capacity(nc);
    let mut comp_active_dims = Vec::with_capacity(nc);
    let mut comp_blocks: Vec<Vec<[i16; 64]>> = Vec::with_capacity(nc);
    for (i, c) in frame.components.iter().enumerate() {
        let bw = mcus_x * usize::from(c.h_samp);
        let bh = mcus_y * usize::from(c.v_samp);
        comp_block_dims.push((bw, bh));
        comp_active_dims.push((plane_dims[i].0.div_ceil(8), plane_dims[i].1.div_ceil(8)));
        comp_blocks.push(try_vec(bw * bh, [0i16; 64])?);
    }
    let mut prog_bit_state = try_vec(nc, [-1i8; 64])?;

    loop {
        scans_seen += 1;
        if scans_seen > options.max_scans {
            return Err(JpegError::LimitExceeded("scan count exceeds max_scans"));
        }
        let scan = parse_sos(&cur_sos_payload, &frame)?;
        let ri = tables.restart_interval.unwrap_or(0);

        let (end_pos, next_marker, resyncs) = if frame.kind.is_progressive() {
            validate_progressive_scan_order(&scan, &mut prog_bit_state)?;
            decode_progressive_scan(
                data,
                scan_pos,
                &frame,
                &scan,
                &dc_dec,
                &ac_dec,
                ri,
                options,
                mcus_x,
                mcus_y,
                &comp_block_dims,
                &comp_active_dims,
                &mut comp_blocks,
                &mut warnings,
            )?
        } else {
            decode_sequential_scan(
                data,
                scan_pos,
                &frame,
                &scan,
                &dc_dec,
                &ac_dec,
                ri,
                options,
                mcus_x,
                mcus_y,
                &comp_block_dims,
                &comp_active_dims,
                &mut comp_blocks,
                &mut warnings,
            )?
        };
        total_resyncs += resyncs;
        warnings += resyncs;

        let Some(next_sos) = advance_to_next_scan(
            data,
            end_pos,
            next_marker,
            &mut tables,
            &mut dc_dec,
            &mut ac_dec,
            options.strict,
            &mut warnings,
        )?
        else {
            break;
        };
        cur_sos_payload = next_sos.0;
        scan_pos = next_sos.1;
    }

    for comp in &frame.components {
        if tables.quant[usize::from(comp.quant_tbl_no)].is_none() {
            return Err(JpegError::MissingTables("missing DQT quantization table"));
        }
    }

    Ok(DecodedDctBlocks {
        frame,
        tables,
        jpeg_cs,
        jfif,
        adobe,
        plane_dims,
        comp_block_dims,
        comp_blocks,
        resyncs: total_resyncs,
        warnings,
    })
}

fn dct_blocks_to_planes_u8(
    frame: &FrameHeader,
    tables: &Tables,
    plane_dims: &[(usize, usize)],
    comp_block_dims: &[(usize, usize)],
    comp_blocks: &mut [Vec<[i16; 64]>],
) -> Result<Vec<Vec<u8>>> {
    let nc = frame.components.len();
    let level = SimdLevel::detect();
    let mut out_planes = Vec::with_capacity(nc);
    for (c_idx, comp) in frame.components.iter().enumerate() {
        let q = tables.quant[usize::from(comp.quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let (cw, ch) = plane_dims[c_idx];
        let (bw, bh) = comp_block_dims[c_idx];
        let blocks = core::mem::take(&mut comp_blocks[c_idx]);
        let mut plane = try_vec(cw * ch, 0u8)?;
        dispatch_fast_ctx_with_level(
            level,
            &mut plane,
            |plane| {
                dct_blocks_to_plane_u8_inner(&blocks, q, cw, ch, bw, bh, plane, level);
            },
            |plane| {
                dct_blocks_to_plane_u8_inner(&blocks, q, cw, ch, bw, bh, plane, level);
            },
        );
        out_planes.push(plane);
    }
    Ok(out_planes)
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn dct_blocks_to_plane_u8_inner(
    blocks: &[[i16; 64]],
    q: &QuantTable,
    cw: usize,
    ch: usize,
    bw: usize,
    bh: usize,
    plane: &mut [u8],
    level: SimdLevel,
) {
    let mut block_out = [0u8; 64];
    for by in 0..bh {
        let py_base = by * 8;
        if py_base >= ch {
            break;
        }
        let full_y = py_base + 8 <= ch;
        for bx in 0..bw {
            let px_base = bx * 8;
            if px_base >= cw {
                break;
            }
            let blk = &blocks[by * bw + bx];
            if full_y && px_base + 8 <= cw {
                dequantize_idct_8bit_zigzag_strided_inlined(
                    blk,
                    q,
                    &mut plane[py_base * cw + px_base..],
                    cw,
                    level,
                );
            } else {
                dequantize_idct_8bit_zigzag_strided_inlined(blk, q, &mut block_out, 8, level);
                let rows = (ch - py_base).min(8);
                let cols = (cw - px_base).min(8);
                for py in 0..rows {
                    let dst_off = (py_base + py) * cw + px_base;
                    plane[dst_off..dst_off + cols]
                        .copy_from_slice(&block_out[py * 8..py * 8 + cols]);
                }
            }
        }
    }
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn reconstruct_444_inner(
    w: usize,
    pad_w: usize,
    h: usize,
    mcus_x: usize,
    mcus_y: usize,
    sw: usize,
    jpeg_cs: ColorSpace,
    level: SimdLevel,
    q0: &QuantTable,
    q1: &QuantTable,
    q2: &QuantTable,
    bw0: usize,
    bw1: usize,
    bw2: usize,
    b0: &[[i16; 64]],
    b1: &[[i16; 64]],
    b2: &[[i16; 64]],
    s0: &mut [u8],
    s1: &mut [u8],
    s2: &mut [u8],
    out: &mut [u8],
) {
    for my in 0..mcus_y {
        let valid_rows = (h - my * 8).min(8);
        let out_base = my * 8 * w * 3;
        for mx in 0..mcus_x {
            let bx = mx * 8;
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b0[my * bw0 + mx],
                q0,
                &mut s0[bx..],
                sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b1[my * bw1 + mx],
                q1,
                &mut s1[bx..],
                sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b2[my * bw2 + mx],
                q2,
                &mut s2[bx..],
                sw,
                level,
            );
        }
        if jpeg_cs == ColorSpace::YCbCr {
            emit_ycbcr_to_rgb_fast_rows(
                s0, sw, s1, s2, sw, w, pad_w, valid_rows, out, out_base, level,
            );
        } else {
            for r in 0..valid_rows {
                let ro = r * sw;
                let dst = &mut out[out_base + r * w * 3..out_base + (r + 1) * w * 3];
                for ((&r_v, &g_v), (&b_v, px)) in s0[ro..ro + w]
                    .iter()
                    .zip(&s1[ro..ro + w])
                    .zip(s2[ro..ro + w].iter().zip(dst.chunks_exact_mut(3)))
                {
                    px[0] = r_v;
                    px[1] = g_v;
                    px[2] = b_v;
                }
            }
        }
    }
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
fn reconstruct_420_inner(
    w: usize,
    pad_w: usize,
    h: usize,
    cw: usize,
    pad_cw: usize,
    ch: usize,
    mcus_x: usize,
    mcus_y: usize,
    y_sw: usize,
    c_sw: usize,
    level: SimdLevel,
    q0: &QuantTable,
    q1: &QuantTable,
    q2: &QuantTable,
    bw0: usize,
    bw1: usize,
    bw2: usize,
    b0: &[[i16; 64]],
    b1: &[[i16; 64]],
    b2: &[[i16; 64]],
    y_strip: &mut [u8],
    cb_strip: &mut [u8],
    cr_strip: &mut [u8],
    prev_y15: &mut [u8],
    prev_cb7: &mut [u8],
    prev_cr7: &mut [u8],
    up_cb: &mut [u8],
    up_cr: &mut [u8],
    out: &mut [u8],
) {
    let mut has_held_row = false;
    let mut out_written = 0usize;
    for my in 0..mcus_y {
        let y_r0 = my * 2 * bw0;
        let y_r1 = (my * 2 + 1) * bw0;
        let cb_r = my * bw1;
        let cr_r = my * bw2;
        for mx in 0..mcus_x {
            let yx = mx * 16;
            let cx = mx * 8;
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b0[y_r0 + mx * 2],
                q0,
                &mut y_strip[yx..],
                y_sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b0[y_r0 + mx * 2 + 1],
                q0,
                &mut y_strip[yx + 8..],
                y_sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b0[y_r1 + mx * 2],
                q0,
                &mut y_strip[8 * y_sw + yx..],
                y_sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b0[y_r1 + mx * 2 + 1],
                q0,
                &mut y_strip[8 * y_sw + yx + 8..],
                y_sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b1[cb_r + mx],
                q1,
                &mut cb_strip[cx..],
                c_sw,
                level,
            );
            dequantize_idct_8bit_zigzag_strided_inlined(
                &b2[cr_r + mx],
                q2,
                &mut cr_strip[cx..],
                c_sw,
                level,
            );
        }
        emit_420_mcu_row(
            my,
            mcus_y,
            w,
            pad_w,
            h,
            cw,
            pad_cw,
            ch,
            y_sw,
            c_sw,
            false,
            y_strip,
            cb_strip,
            cr_strip,
            prev_y15,
            prev_cb7,
            prev_cr7,
            up_cb,
            up_cr,
            out,
            &mut out_written,
            &mut has_held_row,
            level,
        );
    }
}

#[allow(clippy::many_single_char_names)]
fn reconstruct_dct_blocks_u8(
    mut dct: DecodedDctBlocks,
    options: &DecodeOptions,
) -> Result<DecodedImage> {
    let frame = &dct.frame;
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let level = SimdLevel::detect();

    let (out_cs, samples) = if dct.jpeg_cs == ColorSpace::Grayscale && nc == 1 {
        let q = dct.tables.quant[usize::from(frame.components[0].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let (bw, bh) = dct.comp_block_dims[0];
        let mut out = try_vec(w * h, 0u8)?;
        let blocks0 = &dct.comp_blocks[0];
        dispatch_fast_ctx_with_level(
            level,
            &mut out,
            |out| {
                dct_blocks_to_plane_u8_inner(blocks0, q, w, h, bw, bh, out, level);
            },
            |out| {
                dct_blocks_to_plane_u8_inner(blocks0, q, w, h, bw, bh, out, level);
            },
        );
        (ColorSpace::Grayscale, SampleBuffer::U8(out))
    } else if matches!(dct.jpeg_cs, ColorSpace::YCbCr | ColorSpace::Rgb)
        && nc == 3
        && max_h == 1
        && max_v == 1
    {
        let mcus_x = w.div_ceil(8);
        let mcus_y = h.div_ceil(8);
        let pad_w = if level == SimdLevel::Avx2 && w >= 32 {
            w.next_multiple_of(32)
        } else {
            w
        };
        let sw = (mcus_x * 8).max(pad_w);
        let mut s0 = try_vec(sw * 8, 0u8)?;
        let mut s1 = try_vec(sw * 8, 0u8)?;
        let mut s2 = try_vec(sw * 8, 0u8)?;
        let q0 = dct.tables.quant[usize::from(frame.components[0].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let q1 = dct.tables.quant[usize::from(frame.components[1].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let q2 = dct.tables.quant[usize::from(frame.components[2].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let (bw0, bw1, bw2) = (
            dct.comp_block_dims[0].0,
            dct.comp_block_dims[1].0,
            dct.comp_block_dims[2].0,
        );
        let mut out = try_vec(w * h * 3, 0u8)?;
        let b0 = &dct.comp_blocks[0];
        let b1 = &dct.comp_blocks[1];
        let b2 = &dct.comp_blocks[2];
        let jpeg_cs = dct.jpeg_cs;
        dispatch_fast_ctx_with_level(
            level,
            (&mut s0, &mut s1, &mut s2, &mut out),
            |(s0, s1, s2, out)| {
                reconstruct_444_inner(
                    w, pad_w, h, mcus_x, mcus_y, sw, jpeg_cs, level, q0, q1, q2, bw0, bw1, bw2, b0,
                    b1, b2, s0, s1, s2, out,
                );
            },
            |(s0, s1, s2, out)| {
                reconstruct_444_inner(
                    w, pad_w, h, mcus_x, mcus_y, sw, jpeg_cs, level, q0, q1, q2, bw0, bw1, bw2, b0,
                    b1, b2, s0, s1, s2, out,
                );
            },
        );
        (ColorSpace::Rgb, SampleBuffer::U8(out))
    } else if dct.jpeg_cs == ColorSpace::YCbCr
        && nc == 3
        && options.fancy_upsampling
        && max_h == 2
        && max_v == 2
        && frame.components[0].h_samp == 2
        && frame.components[0].v_samp == 2
        && frame.components[1].h_samp == 1
        && frame.components[1].v_samp == 1
        && frame.components[2].h_samp == 1
        && frame.components[2].v_samp == 1
    {
        let cw = dct.plane_dims[1].0;
        let ch = dct.plane_dims[1].1;
        let mcus_x = w.div_ceil(16);
        let mcus_y = h.div_ceil(16);
        let pad_cw = if level == SimdLevel::Avx2 && cw >= 3 {
            (cw - 2).next_multiple_of(32) + 2
        } else {
            cw
        };
        let pad_w = if level == SimdLevel::Avx2 && w >= 32 {
            w.next_multiple_of(32)
        } else {
            w
        };
        let y_sw = (mcus_x * 16).max(pad_w);
        let c_sw = (mcus_x * 8).max(pad_cw);
        let mut y_strip = try_vec(y_sw * 16, 0u8)?;
        let mut cb_strip = try_vec(c_sw * 8, 0u8)?;
        let mut cr_strip = try_vec(c_sw * 8, 0u8)?;
        let mut prev_y15 = try_vec(pad_w, 0u8)?;
        let mut prev_cb7 = try_vec(pad_cw, 128u8)?;
        let mut prev_cr7 = try_vec(pad_cw, 128u8)?;
        let up_stride = (pad_cw * 2).max(pad_w);
        let up_rows = if level == SimdLevel::Avx2 {
            (262_144 / up_stride.max(1)).clamp(1, h.min(16))
        } else {
            1
        };
        let mut up_cb = try_vec(up_stride * up_rows, 0u8)?;
        let mut up_cr = try_vec(up_stride * up_rows, 0u8)?;
        let q0 = dct.tables.quant[usize::from(frame.components[0].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let q1 = dct.tables.quant[usize::from(frame.components[1].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let q2 = dct.tables.quant[usize::from(frame.components[2].quant_tbl_no)]
            .as_ref()
            .expect("DQT verified");
        let (bw0, bw1, bw2) = (
            dct.comp_block_dims[0].0,
            dct.comp_block_dims[1].0,
            dct.comp_block_dims[2].0,
        );
        let mut out = try_vec(w * h * 3, 0u8)?;
        let b0 = &dct.comp_blocks[0];
        let b1 = &dct.comp_blocks[1];
        let b2 = &dct.comp_blocks[2];
        dispatch_fast_ctx_with_level(
            level,
            (
                &mut y_strip,
                &mut cb_strip,
                &mut cr_strip,
                &mut prev_y15,
                &mut prev_cb7,
                &mut prev_cr7,
                &mut up_cb,
                &mut up_cr,
                &mut out,
            ),
            |(y_strip, cb_strip, cr_strip, prev_y15, prev_cb7, prev_cr7, up_cb, up_cr, out)| {
                reconstruct_420_inner(
                    w, pad_w, h, cw, pad_cw, ch, mcus_x, mcus_y, y_sw, c_sw, level, q0, q1, q2,
                    bw0, bw1, bw2, b0, b1, b2, y_strip, cb_strip, cr_strip, prev_y15, prev_cb7,
                    prev_cr7, up_cb, up_cr, out,
                );
            },
            |(y_strip, cb_strip, cr_strip, prev_y15, prev_cb7, prev_cr7, up_cb, up_cr, out)| {
                reconstruct_420_inner(
                    w, pad_w, h, cw, pad_cw, ch, mcus_x, mcus_y, y_sw, c_sw, level, q0, q1, q2,
                    bw0, bw1, bw2, b0, b1, b2, y_strip, cb_strip, cr_strip, prev_y15, prev_cb7,
                    prev_cr7, up_cb, up_cr, out,
                );
            },
        );
        (ColorSpace::Rgb, SampleBuffer::U8(out))
    } else {
        let mut comp_blocks = core::mem::take(&mut dct.comp_blocks);
        let mut planes = dct_blocks_to_planes_u8(
            frame,
            &dct.tables,
            &dct.plane_dims,
            &dct.comp_block_dims,
            &mut comp_blocks,
        )?;
        drop(comp_blocks);
        upsample_and_pack_u8(
            frame,
            dct.jpeg_cs,
            &dct.plane_dims,
            &mut planes,
            w,
            h,
            options.fancy_upsampling,
        )?
    };

    Ok(DecodedImage {
        width: u32::from(dct.frame.width),
        height: u32::from(dct.frame.height),
        precision: dct.frame.precision,
        color_space: out_cs,
        jpeg_color_space: dct.jpeg_cs,
        sof_kind: dct.frame.kind,
        components: dct.frame.components,
        jfif: dct.jfif,
        adobe: dct.adobe,
        restart_interval: dct.tables.restart_interval.unwrap_or(0),
        restart_resyncs: dct.resyncs,
        warnings: dct.warnings,
        samples,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_planes_core_from_prefix(
    data: &[u8],
    frame: FrameHeader,
    mut tables: Tables,
    jpeg_cs: ColorSpace,
    jfif: Option<JfifInfo>,
    adobe: Option<AdobeInfo>,
    mut cur_sos_payload: Vec<u8>,
    mut scan_pos: usize,
    mut warnings: usize,
    options: &DecodeOptions,
    keep_mcu_unit_pad: bool,
    is_raw: bool,
) -> Result<DecodedPlanesCore> {
    let w = usize::from(frame.width);
    let h = usize::from(frame.height);
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);

    let mut plane_dims = Vec::with_capacity(nc);
    for (idx, c) in frame.components.iter().enumerate() {
        let mut cw = (w * usize::from(c.h_samp)).div_ceil(usize::from(max_h));
        let mut ch = (h * usize::from(c.v_samp)).div_ceil(usize::from(max_v));
        if keep_mcu_unit_pad && idx == 0 {
            let hs = usize::from(c.h_samp);
            let vs = usize::from(c.v_samp);
            cw = w.div_ceil(hs) * hs;
            ch = h.div_ceil(vs) * vs;
        }
        plane_dims.push((cw, ch));
    }

    let mut dc_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    let mut ac_dec: [Option<HuffDecodeTable>; 4] = [None, None, None, None];
    rebuild_huff_decoders_prog(&tables, &mut dc_dec, &mut ac_dec)?;

    let mut scans_seen = 0usize;
    let mut total_resyncs = 0usize;

    if frame.kind.is_lossless() {
        let first_scan = parse_sos(&cur_sos_payload, &frame)?;
        let planes_u16_bytes: usize = plane_dims
            .iter()
            .try_fold(0usize, |acc, &(cw, ch)| {
                cw.checked_mul(ch)
                    .and_then(|v| v.checked_mul(2))
                    .and_then(|v| acc.checked_add(v))
            })
            .ok_or(JpegError::LimitExceeded("lossless plane size overflow"))?;
        let mut initial_padded_bytes = 0usize;
        if first_scan.components.len() > 1 {
            let l_mcus_x = w.div_ceil(usize::from(max_h));
            let l_mcus_y = h.div_ceil(usize::from(max_v));
            for sc in &first_scan.components {
                let comp = &frame.components[sc.comp_idx];
                let pw = l_mcus_x * usize::from(comp.h_samp);
                let ph = l_mcus_y * usize::from(comp.v_samp);
                let (cw, ch) = plane_dims[sc.comp_idx];
                if pw != cw || ph != ch {
                    let b = pw
                        .checked_mul(ph)
                        .and_then(|v| v.checked_mul(2))
                        .ok_or(JpegError::LimitExceeded("lossless padded buffer overflow"))?;
                    initial_padded_bytes = initial_padded_bytes
                        .checked_add(b)
                        .ok_or(JpegError::LimitExceeded("lossless padded buffer overflow"))?;
                }
            }
        }
        let scan_peak = planes_u16_bytes
            .checked_add(initial_padded_bytes)
            .ok_or(JpegError::LimitExceeded("lossless decode buffer overflow"))?;
        let mut u16_to_u8_peak = 0usize;
        if frame.precision <= 8 {
            let mut u8_done = 0usize;
            let mut u16_rem = planes_u16_bytes;
            for &(cw, ch) in &plane_dims {
                let u8_b = lim_mul(cw, ch, "lossless plane size overflow")?;
                let u16_b = lim_mul(u8_b, 2, "lossless plane size overflow")?;
                let step = u8_done.saturating_add(u16_rem).saturating_add(u8_b);
                u16_to_u8_peak = u16_to_u8_peak.max(step);
                u8_done = u8_done.saturating_add(u8_b);
                u16_rem = u16_rem.saturating_sub(u16_b);
            }
        }
        let sample_bytes = if frame.precision <= 8 { 1usize } else { 2usize };
        let final_planes_bytes = if frame.precision <= 8 {
            planes_u16_bytes / 2
        } else {
            planes_u16_bytes
        };
        let post_peak = if is_raw && keep_mcu_unit_pad && nc >= 1 {
            let mcu_n = crate::color::raw_mcu_buffer_len(
                w,
                h,
                frame.components[0].h_samp,
                frame.components[0].v_samp,
            )
            .ok_or(JpegError::LimitExceeded("raw MCU buffer overflow"))?;
            let mcu_out_bytes = lim_mul(mcu_n, sample_bytes, "raw MCU buffer overflow")?;
            final_planes_bytes
                .checked_add(mcu_out_bytes)
                .ok_or(JpegError::LimitExceeded("raw MCU buffer overflow"))?
        } else if !is_raw && jpeg_cs != ColorSpace::Grayscale {
            let single_up_bytes = lim_mul3(w, h, sample_bytes, "upsample buffer overflow")?;
            let out_bytes = lim_mul(single_up_bytes, nc, "output buffer overflow")?;
            let mut up_peak = out_bytes.saturating_mul(2);
            let mut cur_planes = final_planes_bytes;
            let mut cur_up = 0usize;
            for (i, comp) in frame.components.iter().enumerate() {
                let (cw, ch) = plane_dims[i];
                let pb = cw.saturating_mul(ch).saturating_mul(sample_bytes);
                if cw == w && ch == h && comp.h_samp == max_h && comp.v_samp == max_v {
                    cur_up = cur_up.saturating_add(pb);
                    cur_planes = cur_planes.saturating_sub(pb);
                } else {
                    up_peak = up_peak.max(
                        cur_up
                            .saturating_add(cur_planes)
                            .saturating_add(single_up_bytes),
                    );
                    cur_up = cur_up.saturating_add(single_up_bytes);
                    cur_planes = cur_planes.saturating_sub(pb);
                }
            }
            up_peak
        } else {
            final_planes_bytes
        };
        let lossless_peak = scan_peak.max(u16_to_u8_peak).max(post_peak);
        if lossless_peak > options.max_memory_bytes {
            return Err(JpegError::LimitExceeded(
                "lossless decode buffers exceed DecodeOptions::max_memory_bytes",
            ));
        }
        let max_extra_bytes = options.max_memory_bytes.saturating_sub(planes_u16_bytes);
        let mut planes_u16: Vec<Vec<u16>> = plane_dims
            .iter()
            .map(|&(cw, ch)| try_vec(cw * ch, 0u16))
            .collect::<Result<Vec<_>>>()?;
        loop {
            scans_seen += 1;
            if scans_seen > options.max_scans {
                return Err(JpegError::LimitExceeded("scan count exceeds max_scans"));
            }
            let scan = if scans_seen == 1 {
                first_scan.clone()
            } else {
                parse_sos(&cur_sos_payload, &frame)?
            };
            let ri = tables.restart_interval.unwrap_or(0);
            let strict_res = options.strict_restart || options.strict;
            let (end_pos, next_m, resyncs) = decode_lossless_scan(
                data,
                scan_pos,
                &frame,
                &scan,
                &dc_dec,
                ri,
                strict_res,
                options.strict,
                max_extra_bytes,
                &mut planes_u16,
                &plane_dims,
                &mut warnings,
            )?;
            total_resyncs += resyncs;
            warnings += resyncs;

            let Some(next_sos) = advance_to_next_scan(
                data,
                end_pos,
                next_m,
                &mut tables,
                &mut dc_dec,
                &mut ac_dec,
                options.strict,
                &mut warnings,
            )?
            else {
                break;
            };
            cur_sos_payload = next_sos.0;
            scan_pos = next_sos.1;
        }
        let planes = if frame.precision <= 8 {
            let mut u8_planes = Vec::with_capacity(nc);
            for p in planes_u16 {
                let mut dst = Vec::new();
                dst.try_reserve_exact(p.len())
                    .map_err(|_| JpegError::LimitExceeded("buffer allocation failed"))?;
                dst.extend(p.into_iter().map(|v| v as u8));
                u8_planes.push(dst);
            }
            RawPlanes::U8(u8_planes)
        } else {
            RawPlanes::U16(planes_u16)
        };
        return Ok(DecodedPlanesCore {
            frame,
            jfif,
            adobe,
            jpeg_cs,
            restart_interval: tables.restart_interval.unwrap_or(0),
            resyncs: total_resyncs,
            warnings,
            plane_dims,
            planes,
        });
    }

    let mut dct = decode_dct_blocks_from_prefix(
        data,
        frame,
        tables,
        jpeg_cs,
        jfif,
        adobe,
        cur_sos_payload,
        scan_pos,
        warnings,
        options,
        keep_mcu_unit_pad,
        is_raw,
    )?;

    let planes = if dct.frame.precision <= 8 {
        RawPlanes::U8(dct_blocks_to_planes_u8(
            &dct.frame,
            &dct.tables,
            &dct.plane_dims,
            &dct.comp_block_dims,
            &mut dct.comp_blocks,
        )?)
    } else {
        let level = SimdLevel::detect();
        let mut out_planes = Vec::with_capacity(nc);
        for (c_idx, comp) in dct.frame.components.iter().enumerate() {
            let q = dct.tables.quant[usize::from(comp.quant_tbl_no)]
                .as_ref()
                .expect("DQT verified");
            let (cw, ch) = dct.plane_dims[c_idx];
            let (bw, bh) = dct.comp_block_dims[c_idx];
            let blocks = core::mem::take(&mut dct.comp_blocks[c_idx]);
            let mut plane = try_vec(cw * ch, 0u16)?;
            let mut block_out = [0u16; 64];
            for by in 0..bh {
                if by * 8 >= ch {
                    break;
                }
                for bx in 0..bw {
                    if bx * 8 >= cw {
                        break;
                    }
                    dequantize_idct_12bit_zigzag(&blocks[by * bw + bx], q, &mut block_out, level);
                    let rows = (ch - by * 8).min(8);
                    let cols = (cw - bx * 8).min(8);
                    for py in 0..rows {
                        let dst_off = (by * 8 + py) * cw + bx * 8;
                        plane[dst_off..dst_off + cols]
                            .copy_from_slice(&block_out[py * 8..py * 8 + cols]);
                    }
                }
            }
            out_planes.push(plane);
        }
        RawPlanes::U16(out_planes)
    };

    Ok(DecodedPlanesCore {
        frame: dct.frame,
        jfif: dct.jfif,
        adobe: dct.adobe,
        jpeg_cs: dct.jpeg_cs,
        restart_interval: dct.tables.restart_interval.unwrap_or(0),
        resyncs: dct.resyncs,
        warnings: dct.warnings,
        plane_dims: dct.plane_dims,
        planes,
    })
}

fn validate_progressive_scan_order(scan: &ScanHeader, coef_bits: &mut [[i8; 64]]) -> Result<()> {
    for sc in &scan.components {
        let bits = &mut coef_bits[sc.comp_idx];
        for slot in &mut bits[usize::from(scan.ss)..=usize::from(scan.se)] {
            if scan.ah == 0 {
                if *slot != -1 {
                    return Err(JpegError::InvalidSos(
                        "duplicate progressive first scan for coefficient band",
                    ));
                }
                *slot = scan.al as i8;
            } else {
                if *slot != scan.ah as i8 {
                    return Err(JpegError::InvalidSos(
                        "out-of-order progressive refinement scan bit position",
                    ));
                }
                *slot = scan.al as i8;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn advance_to_next_scan(
    data: &[u8],
    end_pos: usize,
    next_marker: Option<u8>,
    tables: &mut Tables,
    dc_dec: &mut HuffDecSet,
    ac_dec: &mut HuffDecSet,
    strict: bool,
    warnings: &mut usize,
) -> Result<Option<(Vec<u8>, usize)>> {
    let Some(mut marker) = next_marker else {
        return Ok(None);
    };
    if marker == MARKER_EOI {
        return Ok(None);
    }
    let mut cursor = end_pos;
    macro_rules! or_eof_none {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(JpegError::UnexpectedEof) if !strict => {
                    *warnings += 1;
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
        };
    }
    loop {
        match marker {
            MARKER_EOI => return Ok(None),
            MARKER_DQT => {
                let (payload, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                *warnings += parse_dqt_with_strict(payload, tables, strict)?;
                cursor = next_pos;
            }
            MARKER_DHT => {
                let (payload, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                parse_dht(payload, tables)?;
                rebuild_huff_decoders_prog(tables, dc_dec, ac_dec)?;
                cursor = next_pos;
            }
            MARKER_DRI => {
                let (payload, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                tables.restart_interval = Some(parse_dri(payload)?);
                cursor = next_pos;
            }
            MARKER_DNL => {
                let (payload, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                if payload.len() != 2 {
                    return Err(JpegError::InvalidMarker {
                        offset: cursor,
                        marker,
                    });
                }
                cursor = next_pos;
            }
            MARKER_APP0..=MARKER_APP15 | MARKER_COM => {
                let (_, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                cursor = next_pos;
            }
            MARKER_SOS => {
                let (payload, next_pos) = or_eof_none!(read_payload_at(data, cursor));
                return Ok(Some((payload.to_vec(), next_pos)));
            }
            MARKER_TEM | MARKER_RST0..=MARKER_RST7 => {}
            _ => {
                return Err(JpegError::InvalidMarker {
                    offset: cursor.saturating_sub(1),
                    marker,
                });
            }
        }
        if cursor >= data.len() {
            return Ok(None);
        }
        let (m, next_c) = or_eof_none!(read_marker_at(data, cursor));
        marker = m;
        cursor = next_c;
    }
}

fn rebuild_huff_decoders(
    tables: &Tables,
    dc_dec: &mut [Option<HuffDecodeTable>; 4],
    ac_dec: &mut [Option<HuffDecodeTable>; 4],
) -> Result<()> {
    rebuild_huff_decoders_mode(tables, dc_dec, ac_dec, false)
}

fn rebuild_huff_decoders_prog(
    tables: &Tables,
    dc_dec: &mut [Option<HuffDecodeTable>; 4],
    ac_dec: &mut [Option<HuffDecodeTable>; 4],
) -> Result<()> {
    rebuild_huff_decoders_mode(tables, dc_dec, ac_dec, true)
}

fn rebuild_huff_decoders_mode(
    tables: &Tables,
    dc_dec: &mut [Option<HuffDecodeTable>; 4],
    ac_dec: &mut [Option<HuffDecodeTable>; 4],
    progressive: bool,
) -> Result<()> {
    for i in 0..4 {
        dc_dec[i] = match &tables.dc_huff[i] {
            Some(spec) => Some(HuffDecodeTable::from_spec_dc(spec)?),
            None => None,
        };
        ac_dec[i] = match &tables.ac_huff[i] {
            Some(spec) => Some(if progressive {
                HuffDecodeTable::from_spec_prog(spec)?
            } else if i == 0 {
                HuffDecodeTable::from_spec(spec)?
            } else {
                HuffDecodeTable::from_spec_chroma(spec)?
            }),
            None => None,
        };
    }
    Ok(())
}

fn read_payload_at(data: &[u8], pos: usize) -> Result<(&[u8], usize)> {
    if pos + 2 > data.len() {
        return Err(JpegError::UnexpectedEof);
    }
    let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
    if len < 2 {
        return Err(JpegError::InvalidMarker {
            offset: pos,
            marker: 0,
        });
    }
    let end = pos + len;
    let payload = data.get(pos + 2..end).ok_or(JpegError::UnexpectedEof)?;
    Ok((payload, end))
}

fn read_marker_at(data: &[u8], mut pos: usize) -> Result<(u8, usize)> {
    let b = *data.get(pos).ok_or(JpegError::UnexpectedEof)?;
    if b != 0xFF {
        return Err(JpegError::InvalidMarker {
            offset: pos,
            marker: b,
        });
    }
    pos += 1;
    while pos < data.len() && data[pos] == 0xFF {
        pos += 1;
    }
    let m = *data.get(pos).ok_or(JpegError::UnexpectedEof)?;
    if m == 0x00 {
        return Err(JpegError::InvalidMarker {
            offset: pos,
            marker: m,
        });
    }
    Ok((m, pos + 1))
}

#[allow(clippy::too_many_arguments)]
fn decode_sequential_scan(
    data: &[u8],
    scan_start: usize,
    frame: &FrameHeader,
    scan: &ScanHeader,
    dc_dec: &[Option<HuffDecodeTable>; 4],
    ac_dec: &[Option<HuffDecodeTable>; 4],
    restart_interval: u16,
    options: &DecodeOptions,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    comp_block_dims: &[(usize, usize)],
    comp_active_dims: &[(usize, usize)],
    comp_blocks: &mut [Vec<[i16; 64]>],
    warnings: &mut usize,
) -> Result<(usize, Option<u8>, usize)> {
    let ns = scan.components.len();
    let mut scan_tbls = Vec::with_capacity(ns);
    for sc in &scan.components {
        let d_tbl = resolve_dct_huff_table(sc.dc_tbl_no, dc_dec, false, options.strict, warnings)?;
        let a_tbl = resolve_dct_huff_table(sc.ac_tbl_no, ac_dec, true, options.strict, warnings)?;
        scan_tbls.push((d_tbl, a_tbl));
    }

    let (mcus_x, mcus_y) = if ns == 1 {
        comp_active_dims[scan.components[0].comp_idx]
    } else {
        (interleaved_mcus_x, interleaved_mcus_y)
    };
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);

    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut prev_dc = [0i64; 4];
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut resyncs = 0usize;
    let mut coeffs_nat = [0i32; 64];

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            for (sc_pos, sc) in scan.components.iter().enumerate() {
                let comp = &frame.components[sc.comp_idx];
                let bw = comp_block_dims[sc.comp_idx].0;
                let (dc_tbl, ac_tbl) = scan_tbls[sc_pos];
                let (vh, vv) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };

                for dy in 0..vv {
                    let by = my * vv + dy;
                    for dx in 0..vh {
                        let bx = mx * vh + dx;
                        let (dc_diff, nat_or, oob_warn) = reader.decode_seq_block_natural(
                            dc_tbl,
                            ac_tbl,
                            &mut coeffs_nat,
                            options.strict,
                        )?;
                        if oob_warn {
                            *warnings += 1;
                        }
                        let dc_val = prev_dc[sc_pos] + i64::from(dc_diff);
                        prev_dc[sc_pos] = dc_val;
                        let block = &mut comp_blocks[sc.comp_idx][by * bw + bx];
                        block[0] = dc_val.clamp(-32768, 32767) as i16;
                        if nat_or > 0 {
                            for (zz_idx, &nat_idx) in ZIGZAG_TO_NATURAL.iter().enumerate().skip(1) {
                                block[zz_idx] = coeffs_nat[nat_idx].clamp(-32768, 32767) as i16;
                            }
                        }
                    }
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                *warnings += 1;
                return Ok((reader.position(), None, resyncs));
            }

            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                prev_dc = [0i64; 4];
                let strict_res = options.strict_restart || options.strict;
                match reader.align_and_expect_restart(rst_num, strict_res) {
                    Ok(resynced) => {
                        if resynced {
                            resyncs += 1;
                            if let Some(m) = reader.seen_marker()
                                && !(MARKER_RST0..=MARKER_RST7).contains(&m)
                            {
                                let next_m = reader.finish_scan();
                                return Ok((reader.position(), next_m, resyncs));
                            }
                        }
                    }
                    Err(JpegError::UnexpectedEof) if !strict_res => {
                        *warnings += 1;
                        return Ok((reader.position(), None, resyncs));
                    }
                    Err(e) => return Err(e),
                }
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    let next_m = reader.finish_scan();
    Ok((reader.position(), next_m, resyncs))
}

#[allow(clippy::too_many_arguments)]
fn decode_progressive_scan(
    data: &[u8],
    scan_start: usize,
    frame: &FrameHeader,
    scan: &ScanHeader,
    dc_dec: &[Option<HuffDecodeTable>; 4],
    ac_dec: &[Option<HuffDecodeTable>; 4],
    restart_interval: u16,
    options: &DecodeOptions,
    interleaved_mcus_x: usize,
    interleaved_mcus_y: usize,
    comp_block_dims: &[(usize, usize)],
    comp_active_dims: &[(usize, usize)],
    comp_blocks: &mut [Vec<[i16; 64]>],
    warnings: &mut usize,
) -> Result<(usize, Option<u8>, usize)> {
    let ns = scan.components.len();
    let ri = usize::from(restart_interval);
    let mut reader = BitReader::new(data, scan_start).with_conceal(!options.strict);
    let mut resyncs = 0usize;
    let strict_res = options.strict_restart || options.strict;

    if scan.ss == 0 {
        let (mcus_x, mcus_y) = if ns == 1 {
            comp_active_dims[scan.components[0].comp_idx]
        } else {
            (interleaved_mcus_x, interleaved_mcus_y)
        };
        let total_mcus = mcus_x * mcus_y;
        let al = scan.al;

        if scan.ah == 0 {
            let mut dc_tbls = Vec::with_capacity(ns);
            for sc in &scan.components {
                dc_tbls.push(resolve_dct_huff_table(
                    sc.dc_tbl_no,
                    dc_dec,
                    false,
                    options.strict,
                    warnings,
                )?);
            }
            let mut prev_dc = [0i64; 4];
            let mut mcu_idx = 0usize;
            let mut rst_num = 0u8;
            let mut bc = reader.cache();

            for my in 0..mcus_y {
                for mx in 0..mcus_x {
                    for (sc_pos, sc) in scan.components.iter().enumerate() {
                        let comp = &frame.components[sc.comp_idx];
                        let bw = comp_block_dims[sc.comp_idx].0;
                        let dc_tbl = dc_tbls[sc_pos];
                        let (vh, vv) = if ns == 1 {
                            (1usize, 1usize)
                        } else {
                            (usize::from(comp.h_samp), usize::from(comp.v_samp))
                        };
                        for dy in 0..vv {
                            let by = my * vv + dy;
                            for dx in 0..vh {
                                let bx = mx * vh + dx;
                                let diff = reader.decode_dct_diff_cached(&mut bc, dc_tbl)?;
                                let dc_val = prev_dc[sc_pos] + i64::from(diff);
                                prev_dc[sc_pos] = dc_val;
                                comp_blocks[sc.comp_idx][by * bw + bx][0] =
                                    ((dc_val << al).clamp(-32768, 32767)) as i16;
                            }
                        }
                    }
                    *warnings += reader.take_bad_huff_warnings();
                    if reader.hit_eof() {
                        *warnings += 1;
                        reader.commit(bc);
                        return Ok((reader.position(), None, resyncs));
                    }
                    mcu_idx += 1;
                    if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                        prev_dc = [0i64; 4];
                        reader.commit(bc);
                        match reader.align_and_expect_restart(rst_num, strict_res) {
                            Ok(true) => resyncs += 1,
                            Ok(false) => {}
                            Err(JpegError::UnexpectedEof) if !strict_res => {
                                *warnings += 1;
                                return Ok((reader.position(), None, resyncs));
                            }
                            Err(e) => return Err(e),
                        }
                        bc = reader.cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
            reader.commit(bc);
        } else {
            // DC refinement scan.
            let p1 = 1i16 << al;
            let mut mcu_idx = 0usize;
            let mut rst_num = 0u8;
            let mut bc = reader.cache();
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
                                if reader.read_bits_cached(&mut bc, 1)? != 0 {
                                    comp_blocks[sc.comp_idx][by * bw + bx][0] |= p1;
                                }
                            }
                        }
                    }
                    *warnings += reader.take_bad_huff_warnings();
                    if reader.hit_eof() {
                        *warnings += 1;
                        reader.commit(bc);
                        return Ok((reader.position(), None, resyncs));
                    }
                    mcu_idx += 1;
                    if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                        reader.commit(bc);
                        match reader.align_and_expect_restart(rst_num, strict_res) {
                            Ok(true) => resyncs += 1,
                            Ok(false) => {}
                            Err(JpegError::UnexpectedEof) if !strict_res => {
                                *warnings += 1;
                                return Ok((reader.position(), None, resyncs));
                            }
                            Err(e) => return Err(e),
                        }
                        bc = reader.cache();
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
            reader.commit(bc);
        }
        let next_m = reader.finish_scan();
        return Ok((reader.position(), next_m, resyncs));
    }

    // Progressive AC scan (guaranteed Ns == 1 by parse_sos).
    let sc = &scan.components[0];
    let ac_tbl = resolve_dct_huff_table(sc.ac_tbl_no, ac_dec, true, options.strict, warnings)?;
    let (active_bw, active_bh) = comp_active_dims[sc.comp_idx];
    let stride_bw = comp_block_dims[sc.comp_idx].0;
    let ss = usize::from(scan.ss);
    let se = usize::from(scan.se);
    let al = scan.al;

    if scan.ah == 0 {
        let level = SimdLevel::detect();
        let blocks = &mut comp_blocks[sc.comp_idx];
        dispatch_fast_ctx_with_level(
            level,
            (&mut reader, blocks, &mut resyncs, warnings),
            |(reader, blocks, resyncs, warnings)| {
                decode_prog_ac_first_inner(
                    reader, blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, ac_tbl,
                    options, strict_res, resyncs, warnings,
                )
            },
            |(reader, blocks, resyncs, warnings)| {
                decode_prog_ac_first_inner(
                    reader, blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, ac_tbl,
                    options, strict_res, resyncs, warnings,
                )
            },
        )?;
    } else {
        let level = SimdLevel::detect();
        let blocks = &mut comp_blocks[sc.comp_idx];
        dispatch_fast_ctx_with_level(
            level,
            (&mut reader, blocks, &mut resyncs, warnings),
            |(reader, blocks, resyncs, warnings)| {
                decode_prog_ac_refine_inner(
                    reader, blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, ac_tbl,
                    options, strict_res, resyncs, warnings,
                )
            },
            |(reader, blocks, resyncs, warnings)| {
                decode_prog_ac_refine_inner(
                    reader, blocks, stride_bw, active_bw, active_bh, ss, se, al, ri, ac_tbl,
                    options, strict_res, resyncs, warnings,
                )
            },
        )?;
    }

    let next_m = reader.finish_scan();
    Ok((reader.position(), next_m, resyncs))
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn decode_prog_ac_first_inner(
    reader: &mut BitReader<'_>,
    blocks: &mut [[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    ss: usize,
    se: usize,
    al: u8,
    ri: usize,
    ac_tbl: &HuffDecodeTable,
    options: &DecodeOptions,
    strict_res: bool,
    resyncs: &mut usize,
    warnings: &mut usize,
) -> Result<()> {
    let total_mcus = active_bw * active_bh;
    let fast_lut = BitReader::fast_lut_entries(ac_tbl);
    let fast_shift = BitReader::fast_shift(ac_tbl);
    let mut eobrun = 0usize;
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let bc = reader.cache();
    let mut buf = bc.buf;
    let mut bits = bc.bits;

    for by in 0..active_bh {
        for bx in 0..active_bw {
            let block = &mut blocks[by * stride_bw + bx];
            if eobrun > 0 {
                eobrun -= 1;
            } else {
                let mut k = ss;
                while k <= se {
                    if reader.refill_regs(&mut buf, &mut bits, 27) {
                        let entry = fast_lut[(buf >> fast_shift) as usize];
                        if (entry & 0x20) != 0 {
                            let cbits = (entry & 0x1F) as u8;
                            buf <<= cbits;
                            bits -= cbits;
                            k += ((entry >> 8) & 0x0F) as usize;
                            if k > se {
                                if options.strict {
                                    reader.commit_bits(buf, bits);
                                    return Err(JpegError::CorruptData(
                                        "progressive AC coefficient past Se",
                                    ));
                                }
                                *warnings += 1;
                                break;
                            }
                            let val = entry >> 12;
                            block[k] = ((i64::from(val) << al).clamp(-32768, 32767)) as i16;
                            k += 1;
                            continue;
                        }
                        if (entry & 0x40) != 0 {
                            let cbits = (entry & 0x1F) as u8;
                            buf <<= cbits;
                            bits -= cbits;
                            break;
                        }
                        if entry != 0 {
                            let len = (entry & 0x1F) as u8;
                            let rs = ((entry >> 8) & 0xFF) as u8;
                            buf <<= len;
                            bits -= len;
                            let r = usize::from(rs >> 4);
                            let s = rs & 0x0F;
                            if s == 0 {
                                if r == 15 {
                                    k += 16;
                                } else {
                                    let v = (buf >> (64 - r)) as usize;
                                    buf <<= r;
                                    bits -= r as u8;
                                    eobrun = (1usize << r) + v - 1;
                                    break;
                                }
                            } else {
                                k += r;
                                if k > se {
                                    if options.strict {
                                        reader.commit_bits(buf, bits);
                                        return Err(JpegError::CorruptData(
                                            "progressive AC coefficient past Se",
                                        ));
                                    }
                                    *warnings += 1;
                                    buf <<= s;
                                    bits -= s;
                                    break;
                                }
                                let raw = (buf >> (64 - s)) as i32;
                                buf <<= s;
                                bits -= s;
                                let m = (raw - (1i32 << (s - 1))) >> 31;
                                let val = raw + (m & ((-1i32 << s) + 1));
                                block[k] = ((i64::from(val) << al).clamp(-32768, 32767)) as i16;
                                k += 1;
                            }
                            continue;
                        }
                    }

                    let mut tbc = reader.cache_with(buf, bits);
                    let rs = reader.decode_huff_cached(&mut tbc, ac_tbl)?;
                    let r = usize::from(rs >> 4);
                    let s = rs & 0x0F;
                    if s == 0 {
                        if r == 15 {
                            reader.commit(tbc);
                            buf = tbc.buf;
                            bits = tbc.bits;
                            k += 16;
                        } else {
                            let extra = usize::from(reader.read_bits_cached(&mut tbc, r as u8)?);
                            reader.commit(tbc);
                            buf = tbc.buf;
                            bits = tbc.bits;
                            eobrun = (1usize << r) + extra - 1;
                            break;
                        }
                    } else {
                        k += r;
                        if k > se {
                            if options.strict {
                                reader.commit(tbc);
                                return Err(JpegError::CorruptData(
                                    "progressive AC coefficient past Se",
                                ));
                            }
                            *warnings += 1;
                            let _ = reader.read_bits_cached(&mut tbc, s)?;
                            reader.commit(tbc);
                            buf = tbc.buf;
                            bits = tbc.bits;
                            break;
                        }
                        let raw = i32::from(reader.read_bits_cached(&mut tbc, s)?);
                        reader.commit(tbc);
                        buf = tbc.buf;
                        bits = tbc.bits;
                        let m = (raw - (1i32 << (s - 1))) >> 31;
                        let val = raw + (m & ((-1i32 << s) + 1));
                        block[k] = ((i64::from(val) << al).clamp(-32768, 32767)) as i16;
                        k += 1;
                    }
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                *warnings += 1;
                reader.commit_bits(buf, bits);
                return Ok(());
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                eobrun = 0;
                reader.commit_bits(buf, bits);
                match reader.align_and_expect_restart(rst_num, strict_res) {
                    Ok(true) => *resyncs += 1,
                    Ok(false) => {}
                    Err(JpegError::UnexpectedEof) if !strict_res => {
                        *warnings += 1;
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                }
                let nbc = reader.cache();
                buf = nbc.buf;
                bits = nbc.bits;
                rst_num = (rst_num + 1) & 7;
            }
        }
    }
    reader.commit_bits(buf, bits);
    Ok(())
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn decode_prog_ac_refine_inner(
    reader: &mut BitReader<'_>,
    blocks: &mut [[i16; 64]],
    stride_bw: usize,
    active_bw: usize,
    active_bh: usize,
    ss: usize,
    se: usize,
    al: u8,
    ri: usize,
    ac_tbl: &HuffDecodeTable,
    options: &DecodeOptions,
    strict_res: bool,
    resyncs: &mut usize,
    warnings: &mut usize,
) -> Result<()> {
    let total_mcus = active_bw * active_bh;
    let hi_mask = if se == 63 {
        !0u64
    } else {
        (1u64 << (se + 1)) - 1
    };
    let band_mask = hi_mask ^ ((1u64 << ss) - 1);
    let p1 = 1i16 << al;
    let p1_u = p1 as u16;
    let m1 = -p1;
    let lut = BitReader::lut_entries(ac_tbl);
    let lut_mask = lut.len() - 1;
    let mut eobrun = 0usize;
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let bc = reader.cache();
    let mut buf = bc.buf;
    let mut bits = bc.bits;

    macro_rules! read_bit_fast {
        () => {{
            if bits == 0 && !reader.refill_regs(&mut buf, &mut bits, 1) {
                if reader.conceal() {
                    reader.mark_hit_eof();
                    buf = 0;
                    false
                } else {
                    reader.commit_bits(buf, bits);
                    return Err(JpegError::UnexpectedEof);
                }
            } else {
                let b = (buf >> 63) != 0;
                buf <<= 1;
                bits -= 1;
                b
            }
        }};
    }

    macro_rules! read_bits_fast {
        ($n:expr) => {{
            let n: u8 = $n;
            if n == 0 {
                0usize
            } else if bits < n && !reader.refill_regs(&mut buf, &mut bits, n) {
                if reader.conceal() {
                    reader.mark_hit_eof();
                    let val = (buf >> (64 - n)) as usize;
                    buf = 0;
                    bits = 0;
                    val
                } else {
                    reader.commit_bits(buf, bits);
                    return Err(JpegError::UnexpectedEof);
                }
            } else {
                let val = (buf >> (64 - n)) as usize;
                buf <<= n;
                bits -= n;
                val
            }
        }};
    }

    macro_rules! refine_nonzero_mask {
        ($block:expr, $sub_nz:expr) => {{
            let mut sub = $sub_nz;
            let need = sub.count_ones() as u8;
            if need != 0 {
                if bits < need {
                    let _ = reader.refill_regs(&mut buf, &mut bits, need.min(56));
                }
                if bits >= need {
                    while sub != 0 {
                        let j = sub.trailing_zeros() as usize;
                        sub &= sub - 1;
                        let b = (buf >> 63) != 0;
                        buf <<= 1;
                        bits -= 1;
                        if b && ($block[j].unsigned_abs() & p1_u) == 0 {
                            $block[j] =
                                $block[j].saturating_add(if $block[j] >= 0 { p1 } else { m1 });
                        }
                    }
                } else {
                    while sub != 0 {
                        let j = sub.trailing_zeros() as usize;
                        sub &= sub - 1;
                        if read_bit_fast!() && ($block[j].unsigned_abs() & p1_u) == 0 {
                            $block[j] =
                                $block[j].saturating_add(if $block[j] >= 0 { p1 } else { m1 });
                        }
                    }
                }
            }
        }};
    }

    for by in 0..active_bh {
        for bx in 0..active_bw {
            let block = &mut blocks[by * stride_bw + bx];
            if eobrun > 0 {
                let nz = nz_mask_64(block) & band_mask;
                refine_nonzero_mask!(block, nz);
                eobrun -= 1;
            } else {
                let mut k = ss;
                while k <= se {
                    let rs = if bits >= BitReader::LUT_BITS
                        || reader.refill_regs(&mut buf, &mut bits, BitReader::LUT_BITS)
                    {
                        let peek = ((buf >> (64 - BitReader::LUT_BITS)) as usize) & lut_mask;
                        let entry = lut[peek];
                        if entry != 0 {
                            let len = (entry >> 8) as u8;
                            buf <<= len;
                            bits -= len;
                            entry as u8
                        } else {
                            let mut tbc = reader.cache_with(buf, bits);
                            let v = reader.decode_huff_cached(&mut tbc, ac_tbl)?;
                            reader.commit(tbc);
                            buf = tbc.buf;
                            bits = tbc.bits;
                            v
                        }
                    } else {
                        let mut tbc = reader.cache_with(buf, bits);
                        let v = reader.decode_huff_cached(&mut tbc, ac_tbl)?;
                        reader.commit(tbc);
                        buf = tbc.buf;
                        bits = tbc.bits;
                        v
                    };

                    let mut r = rs >> 4;
                    let s = rs & 0x0F;
                    if s != 0 {
                        if s != 1 {
                            reader.commit_bits(buf, bits);
                            return Err(JpegError::CorruptData(
                                "progressive AC refinement symbol size must be 1",
                            ));
                        }
                        let new_val = if read_bit_fast!() { p1 } else { m1 };
                        loop {
                            if k > se {
                                if options.strict {
                                    reader.commit_bits(buf, bits);
                                    return Err(JpegError::CorruptData(
                                        "progressive AC refinement exceeded Se",
                                    ));
                                }
                                *warnings += 1;
                                break;
                            }
                            if block[k] != 0 {
                                if read_bit_fast!() && (block[k].unsigned_abs() & p1_u) == 0 {
                                    block[k] = block[k].saturating_add(if block[k] >= 0 {
                                        p1
                                    } else {
                                        m1
                                    });
                                }
                            } else {
                                if r == 0 {
                                    break;
                                }
                                r -= 1;
                            }
                            k += 1;
                        }
                        if k <= se {
                            block[k] = new_val;
                            k += 1;
                        }
                    } else if r == 15 {
                        let mut zeros = 15u8;
                        loop {
                            if k > se {
                                if options.strict {
                                    reader.commit_bits(buf, bits);
                                    return Err(JpegError::CorruptData(
                                        "progressive AC refinement ZRL exceeded Se",
                                    ));
                                }
                                *warnings += 1;
                                break;
                            }
                            if block[k] != 0 {
                                if read_bit_fast!() && (block[k].unsigned_abs() & p1_u) == 0 {
                                    block[k] = block[k].saturating_add(if block[k] >= 0 {
                                        p1
                                    } else {
                                        m1
                                    });
                                }
                            } else {
                                if zeros == 0 {
                                    break;
                                }
                                zeros -= 1;
                            }
                            k += 1;
                        }
                        k += 1;
                    } else {
                        let extra = read_bits_fast!(r);
                        eobrun = (1usize << r) + extra;
                        let sub_nz = nz_mask_64(block) & band_mask & (!0u64 << k);
                        refine_nonzero_mask!(block, sub_nz);
                        eobrun -= 1;
                        break;
                    }
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                *warnings += 1;
                reader.commit_bits(buf, bits);
                return Ok(());
            }
            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                eobrun = 0;
                reader.commit_bits(buf, bits);
                match reader.align_and_expect_restart(rst_num, strict_res) {
                    Ok(true) => *resyncs += 1,
                    Ok(false) => {}
                    Err(JpegError::UnexpectedEof) if !strict_res => {
                        *warnings += 1;
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                }
                let nbc = reader.cache();
                buf = nbc.buf;
                bits = nbc.bits;
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    reader.commit_bits(buf, bits);
    Ok(())
}

struct StreamingStripBufs<T> {
    vh: [usize; 4],
    vv: [usize; 4],
    cw: [usize; 4],
    ch: [usize; 4],
    strip_w: [usize; 4],
    strips: [Vec<T>; 4],
    prev_last_rows: [Vec<T>; 4],
    held_full_rows: [Vec<T>; 4],
    up_scratch: [Vec<T>; 4],
    has_vert_fancy: bool,
}

impl<T> Default for StreamingStripBufs<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> StreamingStripBufs<T> {
    const fn new() -> Self {
        Self {
            vh: [1; 4],
            vv: [1; 4],
            cw: [0; 4],
            ch: [0; 4],
            strip_w: [0; 4],
            strips: [const { Vec::new() }; 4],
            prev_last_rows: [const { Vec::new() }; 4],
            held_full_rows: [const { Vec::new() }; 4],
            up_scratch: [const { Vec::new() }; 4],
            has_vert_fancy: false,
        }
    }

    fn clear(&mut self) {
        for v in self
            .strips
            .iter_mut()
            .chain(self.prev_last_rows.iter_mut())
            .chain(self.held_full_rows.iter_mut())
            .chain(self.up_scratch.iter_mut())
        {
            v.clear();
            v.shrink_to_fit();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_streaming_strip_bufs_into<T: Copy>(
    bufs: &mut StreamingStripBufs<T>,
    frame: &FrameHeader,
    w: usize,
    h: usize,
    mcus_x: usize,
    max_h: usize,
    max_v: usize,
    fancy_upsampling: bool,
    mid_fill: T,
    zero_fill: T,
    check_c2_width: bool,
) -> Result<()> {
    let nc = frame.components.len();
    bufs.vh = [1usize; 4];
    bufs.vv = [1usize; 4];
    bufs.cw = [0usize; 4];
    bufs.ch = [0usize; 4];
    bufs.strip_w = [0usize; 4];
    bufs.has_vert_fancy = false;
    for i in 0..4 {
        bufs.prev_last_rows[i].clear();
        bufs.held_full_rows[i].clear();
    }
    for (i, comp) in frame.components.iter().enumerate() {
        bufs.vh[i] = usize::from(comp.h_samp);
        bufs.vv[i] = usize::from(comp.v_samp);
        bufs.cw[i] = (w * bufs.vh[i]).div_ceil(max_h);
        bufs.ch[i] = (h * bufs.vv[i]).div_ceil(max_v);
        bufs.strip_w[i] = mcus_x * bufs.vh[i] * 8;
        let strip_h = bufs.vv[i] * 8;
        reuse_vec(&mut bufs.strips[i], bufs.strip_w[i] * strip_h, mid_fill)?;
        if bufs.vh[i] != max_h || bufs.vv[i] != max_v || bufs.cw[i] != w {
            reuse_vec(&mut bufs.up_scratch[i], w, zero_fill)?;
        }
        if fancy_upsampling
            && bufs.vv[i] * 2 == max_v
            && (!check_c2_width || max_h == bufs.vh[i] || bufs.cw[i] > 2)
        {
            bufs.has_vert_fancy = true;
            reuse_vec(&mut bufs.prev_last_rows[i], bufs.cw[i], mid_fill)?;
        }
    }
    if bufs.has_vert_fancy {
        for (held, prev) in bufs
            .held_full_rows
            .iter_mut()
            .zip(&bufs.prev_last_rows)
            .take(nc)
        {
            if prev.is_empty() {
                reuse_vec(held, w, zero_fill)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn alloc_streaming_strip_bufs<T: Copy>(
    frame: &FrameHeader,
    w: usize,
    h: usize,
    mcus_x: usize,
    max_h: usize,
    max_v: usize,
    fancy_upsampling: bool,
    mid_fill: T,
    zero_fill: T,
    check_c2_width: bool,
) -> Result<StreamingStripBufs<T>> {
    let mut bufs = StreamingStripBufs::default();
    prepare_streaming_strip_bufs_into(
        &mut bufs,
        frame,
        w,
        h,
        mcus_x,
        max_h,
        max_v,
        fancy_upsampling,
        mid_fill,
        zero_fill,
        check_c2_width,
    )?;
    Ok(bufs)
}

#[allow(clippy::too_many_arguments)]
fn upsample_and_pack_u8(
    frame: &FrameHeader,
    jpeg_cs: ColorSpace,
    plane_dims: &[(usize, usize)],
    planes: &mut Vec<Vec<u8>>,
    w: usize,
    h: usize,
    fancy_upsampling: bool,
) -> Result<(ColorSpace, SampleBuffer)> {
    let nc = frame.components.len();
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mut up: Vec<Vec<u8>> = Vec::with_capacity(nc);
    for (i, comp) in frame.components.iter().enumerate() {
        let (cw, ch) = plane_dims[i];
        if cw == w && ch == h && comp.h_samp == max_h && comp.v_samp == max_v {
            up.push(core::mem::take(&mut planes[i]));
        } else {
            let upsampled = upsample_plane_u8(
                &planes[i],
                cw,
                ch,
                w,
                h,
                comp.h_samp,
                comp.v_samp,
                max_h,
                max_v,
                fancy_upsampling,
            )?
            .into_owned();
            planes[i] = Vec::new();
            up.push(upsampled);
        }
    }
    planes.clear();
    Ok(match jpeg_cs {
        ColorSpace::YCbCr => {
            let mut rgb = try_vec(w * h * 3, 0u8)?;
            jpeg_ycbcr_to_rgb_planar_with_level(
                &up[0],
                &up[1],
                &up[2],
                &mut rgb,
                SimdLevel::detect(),
            );
            (ColorSpace::Rgb, SampleBuffer::U8(rgb))
        }
        ColorSpace::Ycck => {
            let mut cmyk = try_vec(w * h * 4, 0u8)?;
            ycck_planes_to_cmyk_8_unchecked(&up[0], &up[1], &up[2], &up[3], &mut cmyk);
            (ColorSpace::Cmyk, SampleBuffer::U8(cmyk))
        }
        other => {
            let mut interleaved = try_vec(w * h * nc, 0u8)?;
            for px in 0..(w * h) {
                for c in 0..nc {
                    interleaved[px * nc + c] = up[c][px];
                }
            }
            (other, SampleBuffer::U8(interleaved))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_math_helpers_detect_overflow() {
        assert!(lim_mul(usize::MAX, 2, "mul").is_err());
        assert!(lim_mul3(usize::MAX, 2, 1, "mul3").is_err());
        assert!(lim_add(usize::MAX, 1, "add").is_err());
    }

    #[test]
    fn decode_workspace_reuses_tables_and_buffers_across_strips() {
        use crate::encode::{
            EncodeConfig, EncodingMode, encode_tables_only, encode_u8, encode_with_tables_u8,
        };
        use crate::markers::{TablesMode, parse_tables_stream};

        let mut cfg = EncodeConfig::new(16, 16, ColorSpace::YCbCr);
        cfg.optimize_huffman = false;
        let rgb: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 19) & 0xFF) as u8).collect();
        let tables_blob = encode_tables_only(&cfg, TablesMode::BOTH).unwrap();
        let tables = parse_tables_stream(&tables_blob).unwrap();
        let strip = encode_with_tables_u8(&rgb, &cfg, Some(&tables), TablesMode::NONE).unwrap();
        let opts = DecodeOptions::default();

        let mut ws = DecodeWorkspace::new();
        {
            let v1 = decode_with_workspace_view(&strip, Some(&tables), &opts, &mut ws).unwrap();
            assert_eq!(
                (v1.width, v1.height, v1.precision, v1.component_count),
                (16, 16, 8, 3)
            );
            assert_eq!(v1.samples_u8.len(), 16 * 16 * 3);
        }
        // Second abbreviated strip hits cached Huffman decoders & strip buffers with zero table rebuild.
        let v2 = decode_with_workspace_view(&strip, Some(&tables), &opts, &mut ws).unwrap();
        assert_eq!(v2.samples_u8.len(), 16 * 16 * 3);

        // Also cover progressive fallback, lossless 16-bit view, and clear().
        let mut prog_cfg = EncodeConfig::new(16, 16, ColorSpace::Grayscale);
        prog_cfg.mode = EncodingMode::Progressive;
        let prog_bytes = encode_u8(&vec![100u8; 256], &prog_cfg).unwrap();
        let vp = decode_with_workspace_view(&prog_bytes, None, &opts, &mut ws).unwrap();
        assert_eq!(vp.samples_u8.len(), 256);

        let mut ll_cfg = EncodeConfig::new(8, 8, ColorSpace::Grayscale);
        ll_cfg.precision = 12;
        ll_cfg.mode = EncodingMode::Lossless {
            predictor: 1,
            point_transform: 0,
        };
        let ll_bytes = crate::encode::encode_u16(&[512u16; 64], &ll_cfg).unwrap();
        let vl = decode_with_workspace_view(&ll_bytes, None, &opts, &mut ws).unwrap();
        assert_eq!(vl.samples_u16.len(), 64);

        ws.clear();
        assert!(!ws.has_huff_cache);
    }

    #[test]
    fn decode_workspace_invalidates_huff_cache_on_invalid_dht_error() {
        use crate::encode::{EncodeConfig, encode_tables_only, encode_with_tables_u8};
        use crate::markers::{TablesMode, parse_tables_stream};

        let mut cfg = EncodeConfig::new(16, 16, ColorSpace::YCbCr);
        cfg.optimize_huffman = false;
        let rgb: Vec<u8> = (0..16 * 16 * 3)
            .map(|i| ((i * 37 + (i / 17) * 11) & 0xFF) as u8)
            .collect();
        let tables_blob = encode_tables_only(&cfg, TablesMode::BOTH).unwrap();
        let t1 = parse_tables_stream(&tables_blob).unwrap();
        let strip = encode_with_tables_u8(&rgb, &cfg, Some(&t1), TablesMode::NONE).unwrap();
        let strict_opts = DecodeOptions {
            strict: true,
            ..Default::default()
        };

        let mut ws = DecodeWorkspace::new();
        let expected = {
            let v = decode_with_workspace_view(&strip, Some(&t1), &strict_opts, &mut ws).unwrap();
            v.samples_u8.to_vec()
        };
        assert!(ws.has_huff_cache);

        // Invalid spec (> 256 codes sum at bit length 1) triggers InvalidDht inside rebuild_huff_decoders.
        let invalid_huff = HuffTableSpec {
            bits: [17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            values: vec![0; 17],
        };

        // Case 1: MissingTables corruption if has_huff_cache remained true across partial failure.
        let mut t_clear_slot0 = t1.clone();
        t_clear_slot0.dc_huff[0] = None;
        t_clear_slot0.ac_huff[0] = None;
        t_clear_slot0.dc_huff[1] = Some(invalid_huff.clone());
        let Err(err1) =
            decode_with_workspace_view(&strip, Some(&t_clear_slot0), &strict_opts, &mut ws)
        else {
            panic!("expected InvalidDht error for invalid slot 1");
        };
        assert!(matches!(err1, JpegError::InvalidDht(_)));
        assert!(!ws.has_huff_cache);
        {
            let v = decode_with_workspace_view(&strip, Some(&t1), &strict_opts, &mut ws).unwrap();
            assert_eq!(v.samples_u8, expected.as_slice());
        }

        // Case 2: Swapped-symbol overwrite in slot 0 followed by InvalidDht in slot 1.
        let mut t_swapped = t1.clone();
        let mut swapped_dc0 = t_swapped.dc_huff[0].clone().unwrap();
        swapped_dc0.values.swap(0, 1);
        t_swapped.dc_huff[0] = Some(swapped_dc0);
        t_swapped.ac_huff[1] = Some(invalid_huff);
        let Err(err2) = decode_with_workspace_view(&strip, Some(&t_swapped), &strict_opts, &mut ws)
        else {
            panic!("expected InvalidDht error for invalid AC slot 1");
        };
        assert!(matches!(err2, JpegError::InvalidDht(_)));
        assert!(!ws.has_huff_cache);
        {
            let v = decode_with_workspace_view(&strip, Some(&t1), &strict_opts, &mut ws).unwrap();
            assert_eq!(v.samples_u8, expected.as_slice());
        }
    }
}
