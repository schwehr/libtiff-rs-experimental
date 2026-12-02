// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `PixarLog` (`COMPRESSION_PIXARLOG = 32909`) 11-bit log-luminance codec using
//! horizontal sample differencing and zlib compression via `deflate-rs`.

use std::sync::LazyLock;

use crate::common::{ByteOrder, Result, TiffError};
use deflate_rs::{StreamStatus, ZlibDecoder};

/// `TIFFTAG_PIXARLOGDATAFMT` (`65549`) pixel sample formats.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PixarLogDataFmt {
    /// 8-bit unsigned integer per sample (`PIXARLOGDATAFMT_8BIT = 0`).
    #[default]
    EightBit = 0,
    /// 8-bit ABGR packed pixel format (`PIXARLOGDATAFMT_8BITABGR = 1`, 4 bytes/pixel).
    EightBitAbgr = 1,
    /// 11-bit raw log code stored in `u16` (`PIXARLOGDATAFMT_11BITLOG = 2`).
    ElevenBitLog = 2,
    /// 12-bit Pixar `PICIO` fixed-point `u16` (`PIXARLOGDATAFMT_12BITPICIO = 3`, `2048 == 1.0`).
    TwelveBitPicio = 3,
    /// 16-bit unsigned integer per sample (`PIXARLOGDATAFMT_16BIT = 4`).
    SixteenBit = 4,
    /// 32-bit IEEE `f32` per sample (`PIXARLOGDATAFMT_FLOAT = 5`).
    Float = 5,
}

impl PixarLogDataFmt {
    /// Parses a numeric `TIFFTAG_PIXARLOGDATAFMT` code.
    pub fn from_i32(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(Self::EightBit),
            1 => Ok(Self::EightBitAbgr),
            2 => Ok(Self::ElevenBitLog),
            3 => Ok(Self::TwelveBitPicio),
            4 => Ok(Self::SixteenBit),
            5 => Ok(Self::Float),
            _ => Err(TiffError::InvalidParameter(format!(
                "invalid PixarLogDataFmt value {raw}"
            ))),
        }
    }

    /// Returns the numeric `TIFFTAG_PIXARLOGDATAFMT` constant.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Returns the number of bytes per pixel for a given `samples_per_pixel`.
    #[must_use]
    pub const fn pixel_bytes(self, samples_per_pixel: usize) -> Option<usize> {
        match self {
            Self::EightBit => Some(samples_per_pixel),
            Self::EightBitAbgr => Some(4),
            Self::ElevenBitLog | Self::TwelveBitPicio | Self::SixteenBit => {
                samples_per_pixel.checked_mul(2)
            }
            Self::Float => samples_per_pixel.checked_mul(4),
        }
    }
}

/// Configuration for [`PixarLogCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixarLogOptions {
    /// Image/tile width in pixels.
    pub width: u32,
    /// Number of scanlines in the strip or tile.
    pub rows: u32,
    /// Samples per pixel (`stride` for horizontal differencing in contiguous mode, or `1` in separate mode).
    pub samples_per_pixel: u16,
    /// Differencing stride (normally `samples_per_pixel` for `Contig`, `1` for `Separate`).
    pub stride: u16,
    /// File byte order (`Little` or `Big`) for serialized 16-bit log stream and multi-byte user samples.
    pub file_byte_order: ByteOrder,
    /// Caller buffer byte order (`Little` or `Big`), normally [`ByteOrder::native`].
    pub user_byte_order: ByteOrder,
    /// Active pixel format (`TIFFTAG_PIXARLOGDATAFMT`).
    pub data_fmt: PixarLogDataFmt,
    /// Zlib compression quality (`-1` = default `6`, or `0..=9`, `TIFFTAG_PIXARLOGQUALITY`).
    pub quality: i32,
}

impl PixarLogOptions {
    /// Creates default `PixarLogOptions` (`quality = -1`, native user byte order).
    #[must_use]
    pub const fn new(
        width: u32,
        rows: u32,
        samples_per_pixel: u16,
        data_fmt: PixarLogDataFmt,
    ) -> Self {
        Self {
            width,
            rows,
            samples_per_pixel,
            stride: samples_per_pixel,
            file_byte_order: ByteOrder::native(),
            user_byte_order: ByteOrder::native(),
            data_fmt,
            quality: -1,
        }
    }

    fn validate(&self) -> Result<(usize, usize, usize, usize)> {
        if self.width == 0 || self.rows == 0 || self.samples_per_pixel == 0 {
            return Err(TiffError::InvalidDimensions(format!(
                "PixarLog requires non-zero width/rows/spp, got {}x{}x{}",
                self.width, self.rows, self.samples_per_pixel
            )));
        }
        #[cfg(target_pointer_width = "64")]
        let (width, rows) = (self.width as usize, self.rows as usize);
        #[cfg(not(target_pointer_width = "64"))]
        let (width, rows) = (
            usize::try_from(self.width).map_err(|_| TiffError::Overflow("width"))?,
            usize::try_from(self.rows).map_err(|_| TiffError::Overflow("rows"))?,
        );
        let spp = usize::from(self.samples_per_pixel);
        let stride = usize::from(self.stride.max(1));
        if stride > width.saturating_mul(spp) {
            return Err(TiffError::InvalidParameter(
                "PixarLog stride exceeds scanline sample count".to_owned(),
            ));
        }
        if self.data_fmt == PixarLogDataFmt::EightBitAbgr && (spp != 3 && spp != 4) {
            return Err(TiffError::InvalidParameter(format!(
                "PixarLog 8BITABGR requires 3 or 4 samples per pixel, got {spp}"
            )));
        }
        let row_samples = width * spp;
        let total_samples = row_samples
            .checked_mul(rows)
            .ok_or(TiffError::Overflow("PixarLog total_samples"))?;
        total_samples
            .checked_mul(2)
            .ok_or(TiffError::Overflow("PixarLog raw buffer bytes"))?;
        Ok((width, rows, row_samples, total_samples))
    }
}

const LOG_SIZE: usize = 2048;
const LOG_MASK: u16 = 0x07FF;
const LINEAR_CUTOFF: usize = 250;
const UNIT_INDEX: f64 = 1250.0;
const LOG_SCALE: f64 = 250.0;
const F32_EXP_MIN_BIN: usize = 0x3C96;
const F32_EXP_MAX_BIN: usize = 0x41C2;
const F32_BIN_COUNT: usize = F32_EXP_MAX_BIN - F32_EXP_MIN_BIN + 1;

struct PixarLogTables {
    to_linear_f: [f32; LOG_SIZE],
    to_linear_16: [u16; LOG_SIZE],
    to_linear_12: [u16; LOG_SIZE],
    to_linear_8: [u8; LOG_SIZE],
    from_8: [u16; 256],
    from_12: Box<[u16; 4096]>,
    from_16: Box<[u16; 65536]>,
    f32_bin_start: Box<[u16; F32_BIN_COUNT]>,
}

static TABLES: LazyLock<PixarLogTables> = LazyLock::new(PixarLogTables::build);

impl PixarLogTables {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn build() -> Self {
        let mut to_linear_f = [0.0f32; LOG_SIZE];
        let mut to_linear_16 = [0u16; LOG_SIZE];
        let mut to_linear_12 = [0u16; LOG_SIZE];
        let mut to_linear_8 = [0u8; LOG_SIZE];

        let flt_cutoff = (-4.0_f64).exp();
        let linear_step = flt_cutoff / (LINEAR_CUTOFF as f64);

        for i in 0..LOG_SIZE {
            let val = if i < LINEAR_CUTOFF {
                (i as f64) * linear_step
            } else {
                (((i as f64) - UNIT_INDEX) / LOG_SCALE).exp()
            };
            let vf = val as f32;
            to_linear_f[i] = vf;

            let v16 = (f64::from(vf) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            to_linear_16[i] = v16;

            let v12 = (f64::from(vf) * 2048.0).clamp(0.0, 3071.0) as u16;
            to_linear_12[i] = v12;

            let v8 = (f64::from(vf) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            to_linear_8[i] = v8;
        }

        let mut f32_bin_start: Box<[u16; F32_BIN_COUNT]> =
            vec![(LOG_SIZE - 1) as u16; F32_BIN_COUNT]
                .into_boxed_slice()
                .try_into()
                .unwrap();
        let mut cur_idx = LINEAR_CUTOFF;
        for (bin_off, slot) in f32_bin_start.iter_mut().enumerate() {
            let bin = F32_EXP_MIN_BIN + bin_off;
            while cur_idx + 1 < LOG_SIZE && ((to_linear_f[cur_idx].to_bits() >> 16) as usize) < bin
            {
                cur_idx += 1;
            }
            *slot = cur_idx.saturating_sub(1) as u16;
        }

        let mut from_8 = [0u16; 256];
        for (i, slot) in from_8.iter_mut().enumerate() {
            *slot = float_to_11bit_binary((i as f32) / 255.0, &to_linear_f);
        }

        let mut from_12: Box<[u16; 4096]> = vec![0u16; 4096].into_boxed_slice().try_into().unwrap();
        for (i, slot) in from_12.iter_mut().enumerate() {
            *slot = float_to_11bit_binary((i as f32) / 2048.0, &to_linear_f);
        }

        let mut from_16: Box<[u16; 65536]> =
            vec![0u16; 65536].into_boxed_slice().try_into().unwrap();
        for (i, slot) in from_16.iter_mut().enumerate() {
            *slot = float_to_11bit_binary((i as f32) / 65535.0, &to_linear_f);
        }

        Self {
            to_linear_f,
            to_linear_16,
            to_linear_12,
            to_linear_8,
            from_8,
            from_12,
            from_16,
            f32_bin_start,
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn float_to_11bit_binary(val: f32, table: &[f32; LOG_SIZE]) -> u16 {
    debug_assert!(val.is_finite() && val < table[LOG_SIZE - 1]);
    if val <= 0.0 {
        return 0;
    }
    let idx = table.partition_point(|&t| t <= val);
    let lo = table[idx - 1];
    let hi = table[idx];
    if (val - lo) < (hi - val) {
        (idx - 1) as u16
    } else {
        idx as u16
    }
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn float_to_11bit_fast(val: f32, tbl: &PixarLogTables) -> u16 {
    let table = &tbl.to_linear_f;
    if !val.is_finite() {
        return if val.is_sign_positive() && val.is_infinite() {
            2047
        } else {
            0
        };
    }
    if val <= 0.0 {
        return 0;
    }
    if val >= table[LOG_SIZE - 1] {
        return (LOG_SIZE - 1) as u16;
    }
    let idx = if val < table[LINEAR_CUTOFF] {
        let step = table[1];
        let mut i = ((val / step) as usize).clamp(1, LINEAR_CUTOFF);
        while i < LINEAR_CUTOFF && table[i] <= val {
            i += 1;
        }
        i
    } else {
        let bin = (val.to_bits() >> 16) as usize;
        let off = bin.saturating_sub(F32_EXP_MIN_BIN).min(F32_BIN_COUNT - 1);
        let mut i = usize::from(tbl.f32_bin_start[off]).max(LINEAR_CUTOFF);
        while i < LOG_SIZE && table[i] <= val {
            i += 1;
        }
        i
    };
    debug_assert!(idx > 0);
    let lo = table[idx - 1];
    let hi = table[idx];
    if (val - lo) < (hi - val) {
        (idx - 1) as u16
    } else {
        idx as u16
    }
}

/// Converts a linear floating-point sample to an 11-bit `PixarLog` code (`0..=2047`).
#[must_use]
pub fn float_to_11bit(val: f32) -> u16 {
    float_to_11bit_fast(val, &TABLES)
}

/// Converts an 11-bit `PixarLog` code (`0..=2047`, masked mod 2048) to a linear `f32`.
#[must_use]
pub fn eleven_bit_to_float(code: u16) -> f32 {
    TABLES.to_linear_f[usize::from(code & LOG_MASK)]
}

/// Converts a 16-bit unsigned linear sample (`0..=65535`) to an 11-bit `PixarLog` code (`0..=2047`).
#[must_use]
pub fn u16_to_11bit(val: u16) -> u16 {
    TABLES.from_16[usize::from(val)]
}

/// Converts an 8-bit unsigned linear sample (`0..=255`) to an 11-bit `PixarLog` code (`0..=2047`).
#[must_use]
pub fn u8_to_11bit(val: u8) -> u16 {
    TABLES.from_8[usize::from(val)]
}

/// Reusable scratch state for [`PixarLogCodec`] across multiple strips/tiles.
pub struct PixarLogState {
    zlib: ZlibDecoder,
    raw_bytes: Vec<u8>,
    row_codes: Vec<u16>,
    raw_res: crate::codec_bridge::TrackedSlot,
    row_codes_res: crate::codec_bridge::TrackedSlot,
}

impl Default for PixarLogState {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for PixarLogState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PixarLogState")
            .field("raw_cap", &self.raw_bytes.capacity())
            .field("row_codes_cap", &self.row_codes.capacity())
            .finish_non_exhaustive()
    }
}

impl PixarLogState {
    /// Allocates empty reusable `PixarLog` scratch state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            zlib: ZlibDecoder::new(),
            raw_bytes: Vec::new(),
            row_codes: Vec::new(),
            raw_res: crate::codec_bridge::TrackedSlot::new(),
            row_codes_res: crate::codec_bridge::TrackedSlot::new(),
        }
    }

    /// Releases buffered heap allocations.
    pub fn clear(&mut self) {
        self.raw_bytes.clear();
        self.raw_bytes.shrink_to_fit();
        self.row_codes.clear();
        self.row_codes.shrink_to_fit();
        self.raw_res.release();
        self.row_codes_res.release();
    }
}

fn reserve_pixarlog_scratch(
    state: &mut PixarLogState,
    raw_len: usize,
    row_samples: usize,
    tracker: Option<&std::sync::Arc<crate::common::AllocTracker>>,
) -> Result<()> {
    if let Some(tracker) = tracker {
        state
            .raw_res
            .reserve_vec_for_len(tracker, &mut state.raw_bytes, raw_len)?;
        state
            .row_codes_res
            .reserve_vec_for_len(tracker, &mut state.row_codes, row_samples)?;
    } else {
        if state.raw_bytes.len() < raw_len {
            state
                .raw_bytes
                .try_reserve_exact(raw_len - state.raw_bytes.len())
                .map_err(|_| TiffError::Overflow("PixarLog raw_bytes"))?;
        }
        if state.row_codes.len() < row_samples {
            state
                .row_codes
                .try_reserve_exact(row_samples - state.row_codes.len())
                .map_err(|_| TiffError::Overflow("PixarLog row_codes"))?;
        }
    }
    state.raw_bytes.resize(raw_len, 0);
    state.row_codes.resize(row_samples, 0);
    Ok(())
}

/// `PixarLog` (`COMPRESSION_PIXARLOG = 32909`) encoder and decoder.
#[derive(Debug, Clone, Copy)]
pub struct PixarLogCodec {
    options: PixarLogOptions,
}

impl PixarLogCodec {
    /// Creates a [`PixarLogCodec`] configured with `options`.
    #[must_use]
    pub const fn new(options: PixarLogOptions) -> Self {
        Self { options }
    }

    /// Computes the exact expected user buffer byte length for the configured format and dimensions.
    pub fn expected_user_bytes(&self) -> Result<usize> {
        let (width, rows, _, _) = self.options.validate()?;
        let spp = usize::from(self.options.samples_per_pixel);
        let px_bytes = match self.options.data_fmt {
            PixarLogDataFmt::EightBit => spp,
            PixarLogDataFmt::EightBitAbgr => 4,
            PixarLogDataFmt::ElevenBitLog
            | PixarLogDataFmt::TwelveBitPicio
            | PixarLogDataFmt::SixteenBit => spp * 2,
            PixarLogDataFmt::Float => spp * 4,
        };
        width
            .checked_mul(rows)
            .and_then(|px| px.checked_mul(px_bytes))
            .ok_or(TiffError::Overflow("PixarLog user buffer size"))
    }

    /// Returns the internal raw uncompressed byte length (`total_samples * 2`) needed for `encode`/`decode`.
    pub fn expected_raw_bytes(&self) -> Result<usize> {
        let (_, _, _, total_samples) = self.options.validate()?;
        Ok(total_samples * 2)
    }

    /// Encodes user raster bytes into a zlib-compressed `PixarLog` strip/tile, reusing `state`.
    pub fn encode_with_state(&self, input: &[u8], state: &mut PixarLogState) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into_with_state(input, &mut out, state)?;
        Ok(out)
    }

    /// Encodes user raster bytes into `output`, reusing `state`.
    pub fn encode_into_with_state(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut PixarLogState,
    ) -> Result<()> {
        self.encode_into_with_state_impl(input, output, state, None)
    }

    /// Encodes user raster bytes into `output`, enforcing `tracker` limits across state and output.
    pub(crate) fn encode_into_with_state_tracked(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut PixarLogState,
        tracker: Option<(&std::sync::Arc<crate::common::AllocTracker>, bool)>,
    ) -> Result<()> {
        self.encode_into_with_state_impl(input, output, state, tracker)
    }

    fn encode_into_with_state_impl(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut PixarLogState,
        budget: Option<(&std::sync::Arc<crate::common::AllocTracker>, bool)>,
    ) -> Result<()> {
        let (width, rows, row_samples, total_samples) = self.options.validate()?;
        let expected_in = self.expected_user_bytes()?;
        if input.len() < expected_in {
            return Err(TiffError::InvalidParameter(format!(
                "PixarLog input buffer too small: need {expected_in} bytes, got {}",
                input.len()
            )));
        }
        let spp = usize::from(self.options.samples_per_pixel);
        let stride = usize::from(self.options.stride.max(1));
        let tbl = &*TABLES;
        let ubo = self.options.user_byte_order;
        let fbo = self.options.file_byte_order;

        let raw_len = total_samples * 2;
        let mut output_guard = match budget {
            Some((tracker, has_external)) => Some(crate::codec_bridge::OutputBudgetGuard::new(
                std::sync::Arc::clone(tracker),
                has_external,
                output,
            )?),
            None => None,
        };
        reserve_pixarlog_scratch(state, raw_len, row_samples, budget.map(|(t, _)| t))?;
        let row_codes = &mut state.row_codes[..row_samples];

        for row in 0..rows {
            let row_sample_off = row * row_samples;
            match self.options.data_fmt {
                PixarLogDataFmt::EightBit => {
                    let slice = &input[row_sample_off..row_sample_off + row_samples];
                    for (dst, &src) in row_codes.iter_mut().zip(slice) {
                        *dst = tbl.from_8[usize::from(src)];
                    }
                }
                PixarLogDataFmt::EightBitAbgr => {
                    let row_px_off = row * width;
                    for px in 0..width {
                        let s = &input[(row_px_off + px) * 4..(row_px_off + px + 1) * 4];
                        let base = px * spp;
                        row_codes[base] = tbl.from_8[usize::from(s[3])];
                        row_codes[base + 1] = tbl.from_8[usize::from(s[2])];
                        row_codes[base + 2] = tbl.from_8[usize::from(s[1])];
                        if spp == 4 {
                            row_codes[base + 3] = tbl.from_8[usize::from(s[0])];
                        }
                    }
                }
                PixarLogDataFmt::ElevenBitLog => {
                    for (i, dst) in row_codes.iter_mut().enumerate() {
                        let off = (row_sample_off + i) * 2;
                        *dst = ubo.read_u16([input[off], input[off + 1]]) & LOG_MASK;
                    }
                }
                PixarLogDataFmt::TwelveBitPicio => {
                    for (i, dst) in row_codes.iter_mut().enumerate() {
                        let off = (row_sample_off + i) * 2;
                        let raw_u16 = ubo.read_u16([input[off], input[off + 1]]);
                        let v = usize::from(raw_u16);
                        *dst = if v < 4096 {
                            tbl.from_12[v]
                        } else {
                            float_to_11bit_fast(f32::from(raw_u16) / 2048.0, tbl)
                        };
                    }
                }
                PixarLogDataFmt::SixteenBit => {
                    for (i, dst) in row_codes.iter_mut().enumerate() {
                        let off = (row_sample_off + i) * 2;
                        let v = ubo.read_u16([input[off], input[off + 1]]);
                        *dst = tbl.from_16[usize::from(v)];
                    }
                }
                PixarLogDataFmt::Float => {
                    for (i, dst) in row_codes.iter_mut().enumerate() {
                        let off = (row_sample_off + i) * 4;
                        let v = ubo.read_f32([
                            input[off],
                            input[off + 1],
                            input[off + 2],
                            input[off + 3],
                        ]);
                        *dst = float_to_11bit_fast(v, tbl);
                    }
                }
            }

            // Horizontal differencing mod 2048 and serialize row into `state.raw_bytes`.
            for i in (stride..row_samples).rev() {
                row_codes[i] = row_codes[i].wrapping_sub(row_codes[i - stride]) & LOG_MASK;
            }
            let out_row =
                &mut state.raw_bytes[row_sample_off * 2..(row_sample_off + row_samples) * 2];
            for (i, &code) in row_codes.iter().enumerate() {
                out_row[i * 2..i * 2 + 2].copy_from_slice(&fbo.write_u16(code));
            }
        }

        if self.options.quality == 0 {
            return write_stored_zlib(&state.raw_bytes[..raw_len], output, &mut output_guard);
        }
        let zlib_out_guard = match budget {
            Some((tracker, _)) if tracker.is_capped() => {
                let bound = raw_len.saturating_add(raw_len / 128).saturating_add(64);
                Some(tracker.try_alloc(u64::try_from(bound).unwrap_or(u64::MAX))?)
            }
            _ => None,
        };
        match deflate_rs::zlib_compress(&state.raw_bytes[..raw_len], self.options.quality) {
            Ok(z) => {
                if output.is_empty() && output.capacity() < z.len() {
                    let new_cap = z.capacity();
                    drop(zlib_out_guard);
                    if let Some(guard) = output_guard.as_mut() {
                        guard.reserve_for_cap(new_cap)?;
                    }
                    *output = z;
                    return Ok(());
                }
                if let Some(guard) = output_guard.as_mut() {
                    guard.reserve_exact(output, z.len())?;
                }
                output.extend_from_slice(&z);
                drop(z);
                drop(zlib_out_guard);
                Ok(())
            }
            Err(e) => Err(TiffError::CodecError(format!(
                "PixarLog zlib encode error: {e}"
            ))),
        }
    }
}

fn stored_zlib_len(raw_len: usize) -> Result<usize> {
    let blocks = raw_len.max(1).div_ceil(65535);
    raw_len
        .checked_add(blocks.saturating_mul(5).saturating_add(6))
        .ok_or(TiffError::Overflow("PixarLog stored zlib length"))
}

fn write_stored_zlib(
    raw: &[u8],
    output: &mut Vec<u8>,
    output_guard: &mut Option<crate::codec_bridge::OutputBudgetGuard>,
) -> Result<()> {
    let stored_len = stored_zlib_len(raw.len())?;
    if let Some(guard) = output_guard.as_mut() {
        guard.reserve_exact(output, stored_len)?;
    } else {
        crate::codecs::try_reserve_codec(output, stored_len, true, "PixarLog stored zlib output")?;
    }
    output.extend_from_slice(&deflate_rs::zlib::encode_zlib_header(
        15,
        0,
        deflate_rs::Strategy::Default,
        false,
    ));
    let num_chunks = raw.chunks(65535).len();
    for (idx, chunk) in raw.chunks(65535).enumerate() {
        let bfinal = u8::from(idx + 1 == num_chunks);
        #[allow(clippy::cast_possible_truncation)]
        let len = chunk.len() as u16;
        output.push(bfinal);
        output.extend_from_slice(&len.to_le_bytes());
        output.extend_from_slice(&(!len).to_le_bytes());
        output.extend_from_slice(chunk);
    }
    output.extend_from_slice(&deflate_rs::adler32(1, raw).to_be_bytes());
    Ok(())
}

impl PixarLogCodec {
    /// Encodes user raster bytes into a zlib-compressed `PixarLog` strip/tile.
    pub fn encode(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut state = PixarLogState::new();
        self.encode_with_state(input, &mut state)
    }

    /// Decodes a zlib-compressed `PixarLog` strip/tile into `output`, reusing `state`.
    pub fn decode_with_state(
        &self,
        input: &[u8],
        output: &mut [u8],
        state: &mut PixarLogState,
    ) -> Result<usize> {
        self.decode_with_state_tracked(input, output, state, None)
    }

    /// Decodes a zlib-compressed `PixarLog` strip/tile into `output`, enforcing `tracker` limits.
    pub(crate) fn decode_with_state_tracked(
        &self,
        input: &[u8],
        output: &mut [u8],
        state: &mut PixarLogState,
        tracker: Option<&std::sync::Arc<crate::common::AllocTracker>>,
    ) -> Result<usize> {
        let (width, rows, row_samples, total_samples) = self.options.validate()?;
        let expected_out = self.expected_user_bytes()?;
        if output.len() < expected_out {
            return Err(TiffError::InvalidParameter(format!(
                "PixarLog output buffer too small: need {expected_out} bytes, got {}",
                output.len()
            )));
        }

        let expected_raw_bytes = total_samples * 2;
        reserve_pixarlog_scratch(state, expected_raw_bytes, row_samples, tracker)?;

        state.zlib.reset();
        let progress = match state
            .zlib
            .decompress(input, &mut state.raw_bytes[..expected_raw_bytes])
        {
            Ok(p) => p,
            Err(e) => {
                return Err(TiffError::CodecError(format!(
                    "PixarLog zlib decode error: {e}"
                )));
            }
        };

        let accepted_eof = progress.produced == expected_raw_bytes
            && (progress.status == StreamStatus::StreamEnd || progress.status == StreamStatus::Ok);
        if !accepted_eof {
            return Err(TiffError::CodecError(format!(
                "PixarLog decoded length mismatch: expected {expected_raw_bytes} bytes, got {}",
                progress.produced
            )));
        }

        let fbo = self.options.file_byte_order;
        let ubo = self.options.user_byte_order;
        let stride = usize::from(self.options.stride.max(1));
        let spp = usize::from(self.options.samples_per_pixel);
        let tbl = &*TABLES;
        let row_codes = &mut state.row_codes[..row_samples];
        let raw_bytes = &state.raw_bytes[..expected_raw_bytes];

        for row in 0..rows {
            let row_sample_off = row * row_samples;
            let raw_row = &raw_bytes[row_sample_off * 2..(row_sample_off + row_samples) * 2];
            for (i, dst) in row_codes.iter_mut().enumerate() {
                *dst = fbo.read_u16([raw_row[i * 2], raw_row[i * 2 + 1]]) & LOG_MASK;
            }
            for i in stride..row_samples {
                row_codes[i] = row_codes[i].wrapping_add(row_codes[i - stride]) & LOG_MASK;
            }

            match self.options.data_fmt {
                PixarLogDataFmt::EightBit => {
                    let dst_slice = &mut output[row_sample_off..row_sample_off + row_samples];
                    for (dst, &code) in dst_slice.iter_mut().zip(row_codes.iter()) {
                        *dst = tbl.to_linear_8[usize::from(code)];
                    }
                }
                PixarLogDataFmt::EightBitAbgr => {
                    let row_px_off = row * width;
                    for px in 0..width {
                        let base = px * spp;
                        let r = tbl.to_linear_8[usize::from(row_codes[base])];
                        let g = tbl.to_linear_8[usize::from(row_codes[base + 1])];
                        let b = tbl.to_linear_8[usize::from(row_codes[base + 2])];
                        let a = if spp == 4 {
                            tbl.to_linear_8[usize::from(row_codes[base + 3])]
                        } else {
                            255
                        };
                        let out_off = (row_px_off + px) * 4;
                        output[out_off..out_off + 4].copy_from_slice(&[a, b, g, r]);
                    }
                }
                PixarLogDataFmt::ElevenBitLog => {
                    for (i, &code) in row_codes.iter().enumerate() {
                        let out_off = (row_sample_off + i) * 2;
                        output[out_off..out_off + 2].copy_from_slice(&ubo.write_u16(code));
                    }
                }
                PixarLogDataFmt::TwelveBitPicio => {
                    for (i, &code) in row_codes.iter().enumerate() {
                        let v = tbl.to_linear_12[usize::from(code)];
                        let out_off = (row_sample_off + i) * 2;
                        output[out_off..out_off + 2].copy_from_slice(&ubo.write_u16(v));
                    }
                }
                PixarLogDataFmt::SixteenBit => {
                    for (i, &code) in row_codes.iter().enumerate() {
                        let v = tbl.to_linear_16[usize::from(code)];
                        let out_off = (row_sample_off + i) * 2;
                        output[out_off..out_off + 2].copy_from_slice(&ubo.write_u16(v));
                    }
                }
                PixarLogDataFmt::Float => {
                    for (i, &code) in row_codes.iter().enumerate() {
                        let v = tbl.to_linear_f[usize::from(code)];
                        let out_off = (row_sample_off + i) * 4;
                        output[out_off..out_off + 4].copy_from_slice(&ubo.write_u32(v.to_bits()));
                    }
                }
            }
        }

        Ok(expected_out)
    }

    /// Decodes a zlib-compressed `PixarLog` strip/tile into `output` using `options.data_fmt`.
    pub fn decode(&self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let mut state = PixarLogState::new();
        self.decode_with_state(input, output, &mut state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixarlog_output_budget_guard_rejects_oversized_prealloc_and_lookup_roundtrips() {
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        let opts = PixarLogOptions::new(4, 1, 1, PixarLogDataFmt::EightBit);
        let codec = PixarLogCodec::new(opts);
        let mut state = PixarLogState::new();
        let tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        let mut oversized_out = Vec::with_capacity(64);
        crate::codecs::test_asserts::assert_alloc_limit(codec.encode_into_with_state_tracked(
            &[1, 2, 3, 4],
            &mut oversized_out,
            &mut state,
            Some((&tracker, false)),
        ));

        // Exercise linear and log LUT helpers across boundary values.
        assert_eq!(float_to_11bit(0.0), 0);
        assert_eq!(float_to_11bit(f32::INFINITY), 2047);
        assert_eq!(float_to_11bit(f32::NAN), 0);
        assert!(eleven_bit_to_float(float_to_11bit(0.5)) > 0.0);
        assert_eq!(u8_to_11bit(0), 0);
        assert!(u16_to_11bit(65535) > 0);
    }

    #[test]
    fn pixarlog_scratch_output_budget_and_truncated_trailer_paths() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_overflow};
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        // 1. expected_raw_bytes() + PixarLogState Default/Debug paths.
        let st_def = PixarLogState::default();
        assert!(!format!("{st_def:?}").is_empty());
        let bad_codec =
            PixarLogCodec::new(PixarLogOptions::new(0, 1, 1, PixarLogDataFmt::EightBit));
        assert!(bad_codec.expected_raw_bytes().is_err());

        // 2. Tracked raw_bytes & row_codes failures on encode and decode, plus CapacityOverflow untracked.
        let opts = PixarLogOptions::new(16, 1, 1, PixarLogDataFmt::EightBit);
        let codec = PixarLogCodec::new(opts);
        assert_eq!(codec.expected_raw_bytes().unwrap(), 32);
        let raw_in = vec![0x42u8; 16];
        let enc_valid = codec.encode(&raw_in).unwrap();

        let cap16 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(codec.encode_into_with_state_tracked(
            &raw_in,
            &mut Vec::new(),
            &mut PixarLogState::new(),
            Some((&cap16, false)),
        ));
        assert_alloc_limit(codec.decode_with_state_tracked(
            &enc_valid,
            &mut [0u8; 16],
            &mut PixarLogState::new(),
            Some(&cap16),
        ));

        // raw_bytes (32) succeeds, then row_codes (32) fails cumulated cap=40.
        let cap40 = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(40),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(codec.encode_into_with_state_tracked(
            &raw_in,
            &mut Vec::new(),
            &mut PixarLogState::new(),
            Some((&cap40, false)),
        ));

        // Untracked try_reserve_exact CapacityOverflow (> isize::MAX bytes, 0 bytes allocated).
        let mut st_oom = PixarLogState::new();
        assert_overflow(reserve_pixarlog_scratch(
            &mut st_oom,
            (isize::MAX as usize) + 1,
            16,
            None,
        ));
        assert_overflow(reserve_pixarlog_scratch(
            &mut st_oom,
            16,
            (isize::MAX as usize) / 2 + 1,
            None,
        ));

        // 3. zlib_out_guard try_alloc fail (`cap=80` fits 16+16 scratch=32, then bound=80 overflows).
        let opts8 = PixarLogOptions::new(8, 1, 1, PixarLogDataFmt::EightBit);
        let codec8 = PixarLogCodec::new(opts8);
        let raw8 = vec![0x33u8; 8];
        let enc8 = codec8.encode(&raw8).unwrap();
        let cap80_cum = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(80),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(codec8.encode_into_with_state_tracked(
            &raw8,
            &mut Vec::new(),
            &mut PixarLogState::new(),
            Some((&cap80_cum, false)),
        ));

        // 4. guard.reserve_exact(output, z.len())? failure with pre-filled output and single cap=84.
        let cap84_single = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(84),
            ..OpenOptions::default()
        }));
        let mut prefilled = vec![0u8; 76];
        prefilled.shrink_to_fit();
        assert_alloc_limit(codec8.encode_into_with_state_tracked(
            &raw8,
            &mut prefilled,
            &mut PixarLogState::new(),
            Some((&cap84_single, false)),
        ));

        // 5. Truncated zlib Adler32 trailer triggers BufError && consumed == input.len() acceptance.
        let mut dec8 = [0u8; 8];
        let no_trailer = &enc8[..enc8.len() - 1];
        assert_eq!(
            codec8
                .decode_with_state(no_trailer, &mut dec8, &mut PixarLogState::new())
                .unwrap(),
            8
        );
        assert_eq!(dec8[..], raw8[..]);
    }

    #[test]
    fn pixarlog_all_data_formats_validation_uncapped_q0_and_prefilled_guard() {
        use crate::codecs::test_asserts::assert_overflow;
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        // Exercise `PixarLogDataFmt::from_i32` valid & invalid variants, `pixel_bytes`, and `validate`.
        for raw_fmt in 0..=5 {
            assert!(PixarLogDataFmt::from_i32(raw_fmt).is_ok());
        }
        assert!(PixarLogDataFmt::from_i32(99).is_err());
        let mut bad_stride = PixarLogOptions::new(4, 1, 1, PixarLogDataFmt::EightBit);
        bad_stride.stride = 5;
        assert!(bad_stride.validate().is_err());
        assert!(
            PixarLogOptions::new(4, 1, 1, PixarLogDataFmt::EightBitAbgr)
                .validate()
                .is_err()
        );

        // Exercise `quality == 0` untracked encode (`budget == None` -> `try_reserve_codec`) & overflow check.
        let mut q0_opts = PixarLogOptions::new(8, 1, 1, PixarLogDataFmt::EightBit);
        q0_opts.quality = 0;
        let q0_codec = PixarLogCodec::new(q0_opts);
        let q0_raw = vec![0x5Au8; 8];
        let q0_enc = q0_codec.encode(&q0_raw).unwrap();
        let mut q0_dec = [0u8; 8];
        assert_eq!(q0_codec.decode(&q0_enc, &mut q0_dec).unwrap(), 8);
        assert_eq!(&q0_dec[..], &q0_raw[..]);
        assert_overflow(stored_zlib_len(usize::MAX));

        // Exercise prefilled non-empty output buffer with active `OutputBudgetGuard` succeeding.
        let ok_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        let ok_codec = PixarLogCodec::new(PixarLogOptions::new(8, 1, 1, PixarLogDataFmt::EightBit));
        let mut ok_state = PixarLogState::new();
        let mut prefilled_ok = vec![0xAAu8; 4];
        ok_codec
            .encode_into_with_state_tracked(
                &q0_raw,
                &mut prefilled_ok,
                &mut ok_state,
                Some((&ok_tracker, false)),
            )
            .unwrap();
        assert!(prefilled_ok.len() > 4);
        assert_eq!(ok_codec.decode(&prefilled_ok[4..], &mut q0_dec).unwrap(), 8);
        assert_eq!(&q0_dec[..], &q0_raw[..]);

        // Reuse larger `ok_state` with smaller dimensions (`reserve_pixarlog_scratch` no-grow path) & `encode_with_state`.
        let small_codec =
            PixarLogCodec::new(PixarLogOptions::new(2, 1, 1, PixarLogDataFmt::EightBit));
        let small_enc = small_codec
            .encode_with_state(&[10, 20], &mut ok_state)
            .unwrap();
        let mut small_dec = [0u8; 2];
        assert_eq!(
            small_codec
                .decode_with_state(&small_enc, &mut small_dec, &mut ok_state)
                .unwrap(),
            2
        );
        assert_eq!(small_dec, [10, 20]);

        // Exercise all `PixarLogDataFmt` encode/decode paths plus input/output/zlib error edges.
        let abgr_codec =
            PixarLogCodec::new(PixarLogOptions::new(2, 1, 4, PixarLogDataFmt::EightBitAbgr));
        let abgr_in = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let abgr_enc = abgr_codec.encode(&abgr_in).unwrap();
        let mut abgr_dec = [0u8; 8];
        assert_eq!(abgr_codec.decode(&abgr_enc, &mut abgr_dec).unwrap(), 8);
        let abgr3_codec =
            PixarLogCodec::new(PixarLogOptions::new(2, 1, 3, PixarLogDataFmt::EightBitAbgr));
        let abgr3_enc = abgr3_codec.encode(&abgr_in).unwrap();
        let mut abgr3_dec = [0u8; 8];
        assert_eq!(abgr3_codec.decode(&abgr3_enc, &mut abgr3_dec).unwrap(), 8);

        for fmt in [
            PixarLogDataFmt::ElevenBitLog,
            PixarLogDataFmt::TwelveBitPicio,
            PixarLogDataFmt::SixteenBit,
            PixarLogDataFmt::Float,
        ] {
            let c = PixarLogCodec::new(PixarLogOptions::new(4, 1, 1, fmt));
            let need = c.expected_user_bytes().unwrap();
            let input = match fmt {
                PixarLogDataFmt::Float => [0.0f32, 1e-6, 0.25, 200.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<u8>>(),
                _ => (0..need)
                    .map(|i| u8::try_from((i * 17) & 0xFF).unwrap())
                    .collect::<Vec<u8>>(),
            };
            let enc = c.encode(&input).unwrap();
            let mut dec = vec![0u8; need];
            assert_eq!(c.decode(&enc, &mut dec).unwrap(), need);
        }

        // Lookup boundary & encode/decode validation errors.
        assert_eq!(float_to_11bit(1e-6), 0);
        assert!(float_to_11bit(0.01) > 0);
        assert!(float_to_11bit(f32::MAX) > 0);
        assert!(ok_codec.encode(&[1u8; 2]).is_err());
        assert!(ok_codec.decode(&q0_enc, &mut [0u8; 2]).is_err());
        assert!(ok_codec.decode(&[0x00, 0xFF, 0x00], &mut q0_dec).is_err());
        let short_enc = small_codec.encode(&[10, 20]).unwrap();
        assert!(ok_codec.decode(&short_enc, &mut q0_dec).is_err());
    }

    #[test]
    fn pixarlog_quality_zero_tight_cumulated_budget_and_nonempty_output_guard() {
        use crate::codecs::test_asserts::assert_alloc_limit;
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        // SAFE-S1T18-W3R-001: EightBit 1024x512 quality=0 under tight max_cumulated_mem_alloc
        // (`raw=1,048,576 + row_codes=2,048 + bound=1,056,832 <= 2,129,920`) moves `z` into
        // an empty `output` without allocating a second ~1 MiB buffer.
        let mut opts = PixarLogOptions::new(1024, 512, 1, PixarLogDataFmt::EightBit);
        opts.quality = 0;
        let codec = PixarLogCodec::new(opts);
        let raw_in = vec![0x5Au8; 1024 * 512];
        let cap_tight = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(2_129_920),
            ..OpenOptions::default()
        }));
        let mut state = PixarLogState::new();
        let mut out_empty = Vec::new();
        codec
            .encode_into_with_state_tracked(
                &raw_in,
                &mut out_empty,
                &mut state,
                Some((&cap_tight, true)),
            )
            .unwrap();
        assert!(out_empty.len() > 1024 * 512);
        let mut dec = vec![0u8; raw_in.len()];
        assert_eq!(codec.decode(&out_empty, &mut dec).unwrap(), raw_in.len());
        assert_eq!(dec, raw_in);

        // Uncapped quality=0 stored-zlib exercises >1 block (65535 chunking) + untrack try_reserve path.
        let enc_untracked = codec.encode(&raw_in).unwrap();
        assert_eq!(enc_untracked, out_empty);

        // When `output` is non-empty and `output.capacity() < existing + stored_len`, reserve_exact
        // catches the budget overflow cleanly.
        let mut non_empty = vec![0xAAu8; 40 * 1024];
        non_empty.shrink_to_fit();
        let cap_nonempty = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(2_129_920),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(codec.encode_into_with_state_tracked(
            &raw_in,
            &mut non_empty,
            &mut PixarLogState::new(),
            Some((&cap_nonempty, false)),
        ));

        // Quality=1 exercises zlib_compress empty-output zero-copy transfer, pre-sized extend,
        // non-empty budget guard, and `reserve_for_cap` when `z.capacity()` exceeds single cap.
        let mut opts_q1 = PixarLogOptions::new(256, 256, 1, PixarLogDataFmt::EightBit);
        opts_q1.quality = 1;
        let codec_q1 = PixarLogCodec::new(opts_q1);
        let q1_in: Vec<u8> = (0usize..256 * 256)
            .map(|i| (i * 37 + 13).to_le_bytes()[0])
            .collect();
        let mut q1_empty = Vec::new();
        let q1_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(1024 * 1024),
            ..OpenOptions::default()
        }));
        codec_q1
            .encode_into_with_state_tracked(
                &q1_in,
                &mut q1_empty,
                &mut PixarLogState::new(),
                Some((&q1_tracker, false)),
            )
            .unwrap();
        let mut q1_dec = vec![0u8; q1_in.len()];
        assert_eq!(
            codec_q1.decode(&q1_empty, &mut q1_dec).unwrap(),
            q1_in.len()
        );
        assert_eq!(q1_dec, q1_in);

        let mut pre_cap = Vec::with_capacity(q1_empty.len() + 64);
        codec_q1
            .encode_into_with_state_tracked(
                &q1_in,
                &mut pre_cap,
                &mut PixarLogState::new(),
                Some((&q1_tracker, false)),
            )
            .unwrap();
        assert_eq!(pre_cap, q1_empty);

        let mut opts_big = PixarLogOptions::new(1400, 1000, 1, PixarLogDataFmt::ElevenBitLog);
        opts_big.quality = 1;
        let codec_big = PixarLogCodec::new(opts_big);
        let mut raw_big = Vec::with_capacity(1_400_000 * 2);
        let mut rng = 0x9E37_79B9_u32;
        for _ in 0..1_400_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let v = u16::try_from(rng & 0x7FF).unwrap();
            raw_big.extend_from_slice(&v.to_ne_bytes());
        }
        // `raw_len = 2,800,000` -> `z` doubles past 2 MiB to ~4 MiB > `3,000,000` single cap.
        let cap_big_single = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(3_000_000),
            ..OpenOptions::default()
        }));
        let mut out_big = Vec::new();
        assert_alloc_limit(codec_big.encode_into_with_state_tracked(
            &raw_big,
            &mut out_big,
            &mut PixarLogState::new(),
            Some((&cap_big_single, false)),
        ));
        assert!(out_big.is_empty());
    }
}
