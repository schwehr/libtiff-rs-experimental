// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! TIFF `Predictor` (`317`) pipeline:
//! - `Predictor = 1` (`None`)
//! - `Predictor = 2` (`Horizontal` integer differencing across `8/16/32/64`-bit samples and
//!   optional sub-byte `1/2/4`-bit packed samples)
//! - `Predictor = 3` (Adobe TIFF Tech Note 3 floating-point big-endian byte-plane transposition +
//!   byte delta across `fp16` [2B], `fp24` [3B], `f32` [4B], and `f64` [8B])

use crate::common::{ByteOrder, PlanarConfig, PredictorKind, Result, SampleFormat, TiffError};
use tiff_simd::SimdLevel;

use crate::samples::{c_post_decode_swab_elem_bytes, swab_elem_bytes_with_level};

/// Configuration describing a TIFF raster row for [`PredictorKind`] encode/decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredictorSpec {
    /// Active predictor (`None`, `Horizontal`, or `FloatingPoint`).
    pub predictor: PredictorKind,
    /// Bits per sample (`8, 16, 32, 64` for standard `Horizontal`, `16, 24, 32, 64` for
    /// `FloatingPoint`, or `1, 2, 4` when `allow_subbyte_horizontal` is enabled).
    pub bits_per_sample: u16,
    /// Number of samples per pixel (`SamplesPerPixel`, `>= 1`).
    pub samples_per_pixel: usize,
    /// Planar layout (`Contig` uses `stride = samples_per_pixel`; `Separate` uses `stride = 1`).
    pub planar_config: PlanarConfig,
    /// Sample interpretation (`Uint`, `Int`, `IeeeFp`, `Void`, `ComplexInt`, `ComplexIeeeFp`).
    pub sample_format: SampleFormat,
    /// TIFF file byte order (`II` = `Little`, `MM` = `Big`).
    pub byte_order: ByteOrder,
    /// Allow sub-byte `1, 2, 4`-bit packed horizontal differencing when `Predictor = 2`.
    /// Standard C `libtiff` rejects `BitsPerSample` outside `{8, 16, 32, 64}`.
    pub allow_subbyte_horizontal: bool,
}

impl PredictorSpec {
    /// Constructs a standard LibTIFF-compatible [`PredictorSpec`].
    #[must_use]
    pub const fn new(
        predictor: PredictorKind,
        bits_per_sample: u16,
        samples_per_pixel: usize,
        planar_config: PlanarConfig,
        sample_format: SampleFormat,
        byte_order: ByteOrder,
    ) -> Self {
        Self {
            predictor,
            bits_per_sample,
            samples_per_pixel,
            planar_config,
            sample_format,
            byte_order,
            allow_subbyte_horizontal: false,
        }
    }

    /// Enables or disables packed sub-byte (`1, 2, 4`-bit) `Predictor = 2` support.
    #[must_use]
    pub const fn with_subbyte_horizontal(mut self, allow: bool) -> Self {
        self.allow_subbyte_horizontal = allow;
        self
    }

    /// Returns the horizontal differencing stride in samples/bytes per pixel for a single plane.
    #[must_use]
    pub const fn effective_stride(self) -> usize {
        match self.planar_config {
            PlanarConfig::Contig => self.samples_per_pixel,
            PlanarConfig::Separate => 1,
        }
    }

    /// Validates parameter compatibility with TIFF 6.0 / Tech Note 3 predictor rules.
    pub fn validate(self) -> Result<()> {
        if self.samples_per_pixel == 0 {
            return Err(TiffError::InvalidParameter(
                "PredictorSpec: samples_per_pixel must be >= 1".to_owned(),
            ));
        }
        match self.predictor {
            PredictorKind::None => {
                let max_bits = match self.sample_format {
                    SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => 128,
                    _ => 64,
                };
                if self.bits_per_sample == 0 || self.bits_per_sample > max_bits {
                    return Err(TiffError::InvalidParameter(format!(
                        "Predictor = 1 requires BitsPerSample in 1..={max_bits}, got {}",
                        self.bits_per_sample
                    )));
                }
            }
            PredictorKind::Horizontal => {
                let standard_ok = matches!(self.bits_per_sample, 8 | 16 | 32 | 64);
                let subbyte_ok =
                    self.allow_subbyte_horizontal && matches!(self.bits_per_sample, 1 | 2 | 4);
                if !standard_ok && !subbyte_ok {
                    return Err(TiffError::InvalidParameter(format!(
                        "Horizontal predictor (Predictor = 2) unsupported for {}-bit samples",
                        self.bits_per_sample
                    )));
                }
            }
            PredictorKind::FloatingPoint => {
                if self.sample_format != SampleFormat::IeeeFp {
                    return Err(TiffError::InvalidParameter(format!(
                        "FloatingPoint predictor (Predictor = 3) requires IeeeFp SampleFormat, got {:?}",
                        self.sample_format
                    )));
                }
                if !matches!(self.bits_per_sample, 16 | 24 | 32 | 64) {
                    return Err(TiffError::InvalidParameter(format!(
                        "FloatingPoint predictor (Predictor = 3) requires BitsPerSample in {{16, 24, 32, 64}}, got {}",
                        self.bits_per_sample
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Applies horizontal differencing encode (`Predictor = 2`) to an 8-bit sample row.
#[inline]
pub fn encode_horizontal_u8(row: &mut [u8], stride: usize) {
    tiff_simd::predictor::encode_horizontal_u8(row, stride);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to an 8-bit row using explicit [`SimdLevel`].
#[inline]
pub fn encode_horizontal_u8_with_level(row: &mut [u8], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::encode_horizontal_u8_with_level(row, stride, level);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on an 8-bit sample row.
#[inline]
pub fn decode_horizontal_u8(row: &mut [u8], stride: usize) {
    tiff_simd::predictor::decode_horizontal_u8(row, stride);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on an 8-bit row using explicit [`SimdLevel`].
#[inline]
pub fn decode_horizontal_u8_with_level(row: &mut [u8], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::decode_horizontal_u8_with_level(row, stride, level);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 16-bit sample row.
#[inline]
pub fn encode_horizontal_u16(row: &mut [u16], stride: usize) {
    tiff_simd::predictor::encode_horizontal_u16(row, stride);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 16-bit row using explicit [`SimdLevel`].
#[inline]
pub fn encode_horizontal_u16_with_level(row: &mut [u16], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::encode_horizontal_u16_with_level(row, stride, level);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 16-bit sample row.
#[inline]
pub fn decode_horizontal_u16(row: &mut [u16], stride: usize) {
    tiff_simd::predictor::decode_horizontal_u16(row, stride);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 16-bit row using explicit [`SimdLevel`].
#[inline]
pub fn decode_horizontal_u16_with_level(row: &mut [u16], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::decode_horizontal_u16_with_level(row, stride, level);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 32-bit sample row.
#[inline]
pub fn encode_horizontal_u32(row: &mut [u32], stride: usize) {
    tiff_simd::predictor::encode_horizontal_u32(row, stride);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 32-bit row using explicit [`SimdLevel`].
#[inline]
pub fn encode_horizontal_u32_with_level(row: &mut [u32], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::encode_horizontal_u32_with_level(row, stride, level);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 32-bit sample row.
#[inline]
pub fn decode_horizontal_u32(row: &mut [u32], stride: usize) {
    tiff_simd::predictor::decode_horizontal_u32(row, stride);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 32-bit row using explicit [`SimdLevel`].
#[inline]
pub fn decode_horizontal_u32_with_level(row: &mut [u32], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::decode_horizontal_u32_with_level(row, stride, level);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 64-bit sample row.
#[inline]
pub fn encode_horizontal_u64(row: &mut [u64], stride: usize) {
    tiff_simd::predictor::encode_horizontal_u64(row, stride);
}

/// Applies horizontal differencing encode (`Predictor = 2`) to a 64-bit row using explicit [`SimdLevel`].
#[inline]
pub fn encode_horizontal_u64_with_level(row: &mut [u64], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::encode_horizontal_u64_with_level(row, stride, level);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 64-bit sample row.
#[inline]
pub fn decode_horizontal_u64(row: &mut [u64], stride: usize) {
    tiff_simd::predictor::decode_horizontal_u64(row, stride);
}

/// Undoes horizontal differencing decode (`Predictor = 2`) on a 64-bit row using explicit [`SimdLevel`].
#[inline]
pub fn decode_horizontal_u64_with_level(row: &mut [u64], stride: usize, level: SimdLevel) {
    tiff_simd::predictor::decode_horizontal_u64_with_level(row, stride, level);
}

/// Applies packed sub-byte horizontal differencing (`1`, `2`, or `4` bits per sample) in place
/// across `samples_in_row` samples (`MSB2LSB` packed).
pub fn encode_horizontal_subbyte(
    row: &mut [u8],
    bits_per_sample: u16,
    samples_in_row: usize,
    stride: usize,
) -> Result<()> {
    subbyte_horizontal_impl(row, bits_per_sample, samples_in_row, stride, true)
}

/// Undoes packed sub-byte horizontal differencing (`1`, `2`, or `4` bits per sample) in place
/// across `samples_in_row` samples (`MSB2LSB` packed).
pub fn decode_horizontal_subbyte(
    row: &mut [u8],
    bits_per_sample: u16,
    samples_in_row: usize,
    stride: usize,
) -> Result<()> {
    subbyte_horizontal_impl(row, bits_per_sample, samples_in_row, stride, false)
}

fn try_reserve_u8_exact(buf: &mut Vec<u8>, len: usize) -> Result<()> {
    buf.try_reserve_exact(len)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: len as u64,
            limit: 0,
        })
}

fn subbyte_horizontal_impl(
    row: &mut [u8],
    bits_per_sample: u16,
    samples_in_row: usize,
    stride: usize,
    encode: bool,
) -> Result<()> {
    const STACK_SUBBYTE_SAMPLES: usize = 4096;
    if !matches!(bits_per_sample, 1 | 2 | 4) {
        return Err(TiffError::InvalidParameter(format!(
            "subbyte horizontal predictor requires BitsPerSample in {{1, 2, 4}}, got {bits_per_sample}"
        )));
    }
    if stride == 0 {
        return Err(TiffError::InvalidParameter(
            "subbyte horizontal predictor requires stride >= 1".to_owned(),
        ));
    }
    let needed = crate::samples::row_byte_len(samples_in_row, bits_per_sample)?;
    if row.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "subbyte horizontal predictor: need {needed} bytes, got {}",
            row.len()
        )));
    }
    let mut stack = [0u8; STACK_SUBBYTE_SAMPLES];
    let mut heap = Vec::new();
    let unpacked: &mut [u8] = if samples_in_row <= STACK_SUBBYTE_SAMPLES {
        &mut stack[..samples_in_row]
    } else {
        try_reserve_u8_exact(&mut heap, samples_in_row)?;
        heap.resize(samples_in_row, 0);
        &mut heap
    };
    let used = crate::samples::unpack_row_u8_unchecked(
        row,
        unpacked,
        needed,
        bits_per_sample,
        ByteOrder::Big,
        crate::common::FillOrder::Msb2Lsb,
        SimdLevel::Scalar,
    );
    if samples_in_row > stride {
        let mask = (1u8 << bits_per_sample) - 1;
        if encode {
            for i in (stride..samples_in_row).rev() {
                unpacked[i] = unpacked[i].wrapping_sub(unpacked[i - stride]) & mask;
            }
        } else {
            for i in stride..samples_in_row {
                unpacked[i] = unpacked[i].wrapping_add(unpacked[i - stride]) & mask;
            }
        }
    }
    crate::samples::pack_row_u8_unchecked(
        unpacked,
        &mut row[..used],
        used,
        bits_per_sample,
        ByteOrder::Big,
        crate::common::FillOrder::Msb2Lsb,
        SimdLevel::Scalar,
    );
    Ok(())
}

/// Encodes a row using Adobe TIFF Tech Note 3 floating-point predictor (`Predictor = 3`).
#[inline]
pub fn encode_fp_predictor(
    src_native: &[u8],
    dst: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
) -> Result<()> {
    encode_fp_predictor_with_level(
        src_native,
        dst,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        SimdLevel::detect(),
    )
}

/// Encodes a row using Tech Note 3 floating-point predictor with an explicit [`SimdLevel`].
pub fn encode_fp_predictor_with_level(
    src_native: &[u8],
    dst: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
    level: SimdLevel,
) -> Result<()> {
    tiff_simd::predictor::encode_fp_predictor_with_level(
        src_native,
        dst,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        level,
    )
    .map_err(|msg| TiffError::InvalidParameter(msg.to_owned()))
}

/// Decodes a row compressed with Adobe TIFF Tech Note 3 floating-point predictor (`Predictor = 3`).
#[inline]
pub fn decode_fp_predictor(
    src: &mut [u8],
    dst_native: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
) -> Result<()> {
    decode_fp_predictor_with_level(
        src,
        dst_native,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        SimdLevel::detect(),
    )
}

/// Decodes a Tech Note 3 floating-point predictor row with an explicit [`SimdLevel`].
pub fn decode_fp_predictor_with_level(
    src: &mut [u8],
    dst_native: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
    level: SimdLevel,
) -> Result<()> {
    tiff_simd::predictor::decode_fp_predictor_with_level(
        src,
        dst_native,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        level,
    )
    .map_err(|msg| TiffError::InvalidParameter(msg.to_owned()))
}

#[inline]
fn horizontal_u16_bytes(
    src: &[u8],
    dst: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    encode: bool,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    let swap_src = src_order != native;
    let swap_dst = dst_order != native;
    if encode {
        tiff_simd::predictor::encode_horizontal_u16_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    } else {
        tiff_simd::predictor::decode_horizontal_u16_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    }
}

#[inline]
fn horizontal_u16_inplace(
    buf: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    tiff_simd::predictor::decode_horizontal_u16_bytes_inplace_with_level(
        buf,
        src_order != native,
        dst_order != native,
        stride,
        level,
    );
}

#[inline]
fn horizontal_u32_bytes(
    src: &[u8],
    dst: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    encode: bool,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    let swap_src = src_order != native;
    let swap_dst = dst_order != native;
    if encode {
        tiff_simd::predictor::encode_horizontal_u32_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    } else {
        tiff_simd::predictor::decode_horizontal_u32_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    }
}

#[inline]
fn horizontal_u32_inplace(
    buf: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    tiff_simd::predictor::decode_horizontal_u32_bytes_inplace_with_level(
        buf,
        src_order != native,
        dst_order != native,
        stride,
        level,
    );
}

#[inline]
fn horizontal_u64_bytes(
    src: &[u8],
    dst: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    encode: bool,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    let swap_src = src_order != native;
    let swap_dst = dst_order != native;
    if encode {
        tiff_simd::predictor::encode_horizontal_u64_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    } else {
        tiff_simd::predictor::decode_horizontal_u64_bytes_with_level(
            src, dst, swap_src, swap_dst, stride, level,
        );
    }
}

#[inline]
fn horizontal_u64_inplace(
    buf: &mut [u8],
    src_order: ByteOrder,
    dst_order: ByteOrder,
    stride: usize,
    level: SimdLevel,
) {
    let native = ByteOrder::native();
    tiff_simd::predictor::decode_horizontal_u64_bytes_inplace_with_level(
        buf,
        src_order != native,
        dst_order != native,
        stride,
        level,
    );
}

fn check_row_buffers(src_len: usize, dst_len: usize, spec: PredictorSpec) -> Result<()> {
    spec.validate()?;
    if src_len != dst_len {
        return Err(TiffError::InvalidParameter(format!(
            "predictor row buffer length mismatch: src={src_len}, dst={dst_len}"
        )));
    }
    if spec.predictor == PredictorKind::None || !spec.bits_per_sample.is_multiple_of(8) {
        return Ok(());
    }
    let bps_bytes = usize::from(spec.bits_per_sample / 8);
    if !src_len.is_multiple_of(bps_bytes) {
        return Err(TiffError::InvalidParameter(format!(
            "predictor row length {src_len} is not a multiple of sample byte width {bps_bytes}"
        )));
    }
    Ok(())
}

fn copy_and_optional_swab(
    src: &[u8],
    dst: &mut [u8],
    spec: PredictorSpec,
    from_order: ByteOrder,
    to_order: ByteOrder,
    level: SimdLevel,
) {
    dst.copy_from_slice(src);
    if from_order != to_order {
        let elem_bytes = c_post_decode_swab_elem_bytes(spec.bits_per_sample, spec.sample_format);
        swab_elem_bytes_with_level(dst, elem_bytes, level);
    }
}

fn encode_row_unchecked(
    src: &[u8],
    dst: &mut [u8],
    spec: PredictorSpec,
    input_order: ByteOrder,
    output_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    let stride = spec.effective_stride();
    match spec.predictor {
        PredictorKind::None => {
            copy_and_optional_swab(src, dst, spec, input_order, output_order, level);
            Ok(())
        }
        PredictorKind::Horizontal => match spec.bits_per_sample {
            1 | 2 | 4 => {
                dst.copy_from_slice(src);
                let samples_in_row = dst.len() * (8 / usize::from(spec.bits_per_sample));
                encode_horizontal_subbyte(dst, spec.bits_per_sample, samples_in_row, stride)
            }
            8 => {
                dst.copy_from_slice(src);
                encode_horizontal_u8_with_level(dst, stride, level);
                Ok(())
            }
            16 => {
                horizontal_u16_bytes(src, dst, input_order, output_order, stride, true, level);
                Ok(())
            }
            32 => {
                horizontal_u32_bytes(src, dst, input_order, output_order, stride, true, level);
                Ok(())
            }
            _ => {
                horizontal_u64_bytes(src, dst, input_order, output_order, stride, true, level);
                Ok(())
            }
        },
        PredictorKind::FloatingPoint => encode_fp_predictor_with_level(
            src,
            dst,
            usize::from(spec.bits_per_sample / 8),
            stride,
            input_order == ByteOrder::Little,
            level,
        ),
    }
}

fn decode_row_unchecked(
    src: &mut [u8],
    dst: &mut [u8],
    spec: PredictorSpec,
    stream_order: ByteOrder,
    output_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    let stride = spec.effective_stride();
    match spec.predictor {
        PredictorKind::None => {
            copy_and_optional_swab(src, dst, spec, stream_order, output_order, level);
            Ok(())
        }
        PredictorKind::Horizontal => match spec.bits_per_sample {
            1 | 2 | 4 => {
                dst.copy_from_slice(src);
                let samples_in_row = dst.len() * (8 / usize::from(spec.bits_per_sample));
                decode_horizontal_subbyte(dst, spec.bits_per_sample, samples_in_row, stride)
            }
            8 => {
                dst.copy_from_slice(src);
                decode_horizontal_u8_with_level(dst, stride, level);
                Ok(())
            }
            16 => {
                horizontal_u16_bytes(src, dst, stream_order, output_order, stride, false, level);
                Ok(())
            }
            32 => {
                horizontal_u32_bytes(src, dst, stream_order, output_order, stride, false, level);
                Ok(())
            }
            _ => {
                horizontal_u64_bytes(src, dst, stream_order, output_order, stride, false, level);
                Ok(())
            }
        },
        PredictorKind::FloatingPoint => decode_fp_predictor_with_level(
            src,
            dst,
            usize::from(spec.bits_per_sample / 8),
            stride,
            output_order == ByteOrder::Little,
            level,
        ),
    }
}

fn encode_row_with_orders(
    src: &[u8],
    dst: &mut [u8],
    spec: PredictorSpec,
    input_order: ByteOrder,
    output_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    check_row_buffers(src.len(), dst.len(), spec)?;
    encode_row_unchecked(src, dst, spec, input_order, output_order, level)
}

fn decode_row_with_orders(
    src: &mut [u8],
    dst: &mut [u8],
    spec: PredictorSpec,
    stream_order: ByteOrder,
    output_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    check_row_buffers(src.len(), dst.len(), spec)?;
    decode_row_unchecked(src, dst, spec, stream_order, output_order, level)
}

/// Encodes one host-native raster row into compressed-stream predictor byte order (`spec.byte_order`
/// for `Predictor = 1, 2`; Tech Note 3 big-endian byte planes for `Predictor = 3`).
pub fn encode_row_host_to_stream(
    host_row: &[u8],
    stream_row: &mut [u8],
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    encode_row_with_orders(
        host_row,
        stream_row,
        spec,
        ByteOrder::native(),
        spec.byte_order,
        level,
    )
}

/// Decodes one predictor-encoded stream row into host-native raster byte order.
pub fn decode_stream_to_host_row(
    stream_row: &mut [u8],
    host_row: &mut [u8],
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    decode_row_with_orders(
        stream_row,
        host_row,
        spec,
        spec.byte_order,
        ByteOrder::native(),
        level,
    )
}

/// Encodes one row whose input samples are already serialized in `spec.byte_order`.
pub fn encode_row_file_order(
    file_row: &[u8],
    stream_row: &mut [u8],
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    encode_row_with_orders(
        file_row,
        stream_row,
        spec,
        spec.byte_order,
        spec.byte_order,
        level,
    )
}

/// Decodes one predictor-encoded stream row into `spec.byte_order` serialized samples.
pub fn decode_row_file_order(
    stream_row: &mut [u8],
    file_row: &mut [u8],
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    decode_row_with_orders(
        stream_row,
        file_row,
        spec,
        spec.byte_order,
        spec.byte_order,
        level,
    )
}

fn check_strip_len(total_len: usize, row_bytes: usize, rows: usize, dst_len: usize) -> Result<()> {
    let expected = row_bytes
        .checked_mul(rows)
        .ok_or(TiffError::Overflow("strip byte count"))?;
    if total_len != expected || dst_len != expected {
        return Err(TiffError::InvalidParameter(format!(
            "strip buffer length mismatch: expected {expected} ({rows} x {row_bytes}), got src={total_len}, dst={dst_len}"
        )));
    }
    Ok(())
}

fn encode_strip_with_orders(
    src_buf: &[u8],
    dst_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    input_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    check_row_buffers(row_bytes, row_bytes, spec)?;
    check_strip_len(src_buf.len(), row_bytes, rows, dst_buf.len())?;
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    for (src_row, dst_row) in src_buf
        .chunks_exact(row_bytes)
        .zip(dst_buf.chunks_exact_mut(row_bytes))
    {
        encode_row_unchecked(src_row, dst_row, spec, input_order, spec.byte_order, level)?;
    }
    Ok(())
}

fn decode_strip_with_orders(
    src_buf: &mut [u8],
    dst_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    output_order: ByteOrder,
    level: SimdLevel,
) -> Result<()> {
    check_row_buffers(row_bytes, row_bytes, spec)?;
    check_strip_len(src_buf.len(), row_bytes, rows, dst_buf.len())?;
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    for (src_row, dst_row) in src_buf
        .chunks_exact_mut(row_bytes)
        .zip(dst_buf.chunks_exact_mut(row_bytes))
    {
        decode_row_unchecked(src_row, dst_row, spec, spec.byte_order, output_order, level)?;
    }
    Ok(())
}

/// Decodes a multi-row strip or tile in place from predictor stream order into host-native byte
/// order for `Predictor = 1` or `Predictor = 2`.
pub fn decode_strip_host_inplace(
    buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    check_row_buffers(row_bytes, row_bytes, spec)?;
    check_strip_len(buf.len(), row_bytes, rows, buf.len())?;
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    let output_order = ByteOrder::native();
    let stride = spec.effective_stride();
    match spec.predictor {
        PredictorKind::None => {
            if spec.byte_order != output_order {
                let elem_bytes =
                    c_post_decode_swab_elem_bytes(spec.bits_per_sample, spec.sample_format);
                swab_elem_bytes_with_level(buf, elem_bytes, level);
            }
            Ok(())
        }
        PredictorKind::Horizontal => match spec.bits_per_sample {
            1 | 2 | 4 => {
                let samples_in_row = row_bytes * (8 / usize::from(spec.bits_per_sample));
                for row in buf.chunks_exact_mut(row_bytes) {
                    decode_horizontal_subbyte(row, spec.bits_per_sample, samples_in_row, stride)?;
                }
                Ok(())
            }
            8 => {
                for row in buf.chunks_exact_mut(row_bytes) {
                    decode_horizontal_u8_with_level(row, stride, level);
                }
                Ok(())
            }
            16 => {
                for row in buf.chunks_exact_mut(row_bytes) {
                    horizontal_u16_inplace(row, spec.byte_order, output_order, stride, level);
                }
                Ok(())
            }
            32 => {
                for row in buf.chunks_exact_mut(row_bytes) {
                    horizontal_u32_inplace(row, spec.byte_order, output_order, stride, level);
                }
                Ok(())
            }
            _ => {
                for row in buf.chunks_exact_mut(row_bytes) {
                    horizontal_u64_inplace(row, spec.byte_order, output_order, stride, level);
                }
                Ok(())
            }
        },
        PredictorKind::FloatingPoint => Err(TiffError::InvalidParameter(String::from(
            "Predictor = 3 cannot decode in-place",
        ))),
    }
}

/// Encodes a multi-row strip or tile from host-native byte order into predictor stream order.
pub fn encode_strip_host_to_stream(
    host_buf: &[u8],
    stream_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    encode_strip_with_orders(
        host_buf,
        stream_buf,
        row_bytes,
        rows,
        spec,
        ByteOrder::native(),
        level,
    )
}

/// Decodes a multi-row strip or tile from predictor stream order into host-native byte order.
pub fn decode_stream_to_host_strip(
    stream_buf: &mut [u8],
    host_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    decode_strip_with_orders(
        stream_buf,
        host_buf,
        row_bytes,
        rows,
        spec,
        ByteOrder::native(),
        level,
    )
}

/// Encodes a multi-row strip or tile whose samples are serialized in `spec.byte_order`.
pub fn encode_strip_file_order(
    file_buf: &[u8],
    stream_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    encode_strip_with_orders(
        file_buf,
        stream_buf,
        row_bytes,
        rows,
        spec,
        spec.byte_order,
        level,
    )
}

/// Decodes a multi-row strip or tile into `spec.byte_order` serialized samples.
pub fn decode_strip_file_order(
    stream_buf: &mut [u8],
    file_buf: &mut [u8],
    row_bytes: usize,
    rows: usize,
    spec: PredictorSpec,
    level: SimdLevel,
) -> Result<()> {
    decode_strip_with_orders(
        stream_buf,
        file_buf,
        row_bytes,
        rows,
        spec,
        spec.byte_order,
        level,
    )
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
mod tests {
    use super::*;

    const ALL_LEVELS: [SimdLevel; 4] = [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ];

    #[test]
    fn predictor_spec_validation_and_helpers() {
        let spec = PredictorSpec::new(
            PredictorKind::Horizontal,
            16,
            3,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        );
        assert_eq!(spec.clone(), spec);
        assert!(!format!("{spec:?}").is_empty());
        assert_eq!(spec.effective_stride(), 3);
        assert!(spec.validate().is_ok());

        let sep = PredictorSpec::new(
            PredictorKind::Horizontal,
            16,
            3,
            PlanarConfig::Separate,
            SampleFormat::Uint,
            ByteOrder::Big,
        );
        assert_eq!(sep.effective_stride(), 1);
        assert!(sep.validate().is_ok());

        // Validation errors
        assert!(
            PredictorSpec::new(
                PredictorKind::None,
                8,
                0,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::None,
                0,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::None,
                65,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::None,
                128,
                1,
                PlanarConfig::Contig,
                SampleFormat::ComplexIeeeFp,
                ByteOrder::Little,
            )
            .validate()
            .is_ok()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::None,
                129,
                1,
                PlanarConfig::Contig,
                SampleFormat::ComplexInt,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::Horizontal,
                4,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
        for sub_bps in [1u16, 2, 4] {
            assert!(
                PredictorSpec::new(
                    PredictorKind::Horizontal,
                    sub_bps,
                    1,
                    PlanarConfig::Contig,
                    SampleFormat::Uint,
                    ByteOrder::Little,
                )
                .with_subbyte_horizontal(true)
                .validate()
                .is_ok()
            );
        }
        for fp_bps in [16u16, 24, 32, 64] {
            assert!(
                PredictorSpec::new(
                    PredictorKind::FloatingPoint,
                    fp_bps,
                    1,
                    PlanarConfig::Contig,
                    SampleFormat::IeeeFp,
                    ByteOrder::Little,
                )
                .validate()
                .is_ok()
            );
        }
        assert!(
            PredictorSpec::new(
                PredictorKind::Horizontal,
                12,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Little,
            )
            .with_subbyte_horizontal(true)
            .validate()
            .is_err()
        );
        assert!(
            PredictorSpec::new(
                PredictorKind::FloatingPoint,
                8,
                1,
                PlanarConfig::Contig,
                SampleFormat::IeeeFp,
                ByteOrder::Little,
            )
            .validate()
            .is_err()
        );
    }

    #[test]
    fn horizontal_typed_u8_u16_u32_u64_and_subbyte() {
        for stride in [1usize, 2, 3, 4, 5] {
            let orig8: Vec<u8> = (0..75).map(|i| ((i * 29 + 5) & 0xFF) as u8).collect();
            let mut d8 = orig8.clone();
            encode_horizontal_u8(&mut d8, stride);
            decode_horizontal_u8(&mut d8, stride);
            assert_eq!(d8, orig8);
            for level in ALL_LEVELS {
                let mut b = orig8.clone();
                encode_horizontal_u8_with_level(&mut b, stride, level);
                decode_horizontal_u8_with_level(&mut b, stride, level);
                assert_eq!(b, orig8);
            }

            let orig16: Vec<u16> = (0..37).map(|i| (i * 513 + 7) as u16).collect();
            let mut d16 = orig16.clone();
            encode_horizontal_u16(&mut d16, stride);
            decode_horizontal_u16(&mut d16, stride);
            assert_eq!(d16, orig16);

            let orig32: Vec<u32> = (0..29)
                .map(|i| (i as u32).wrapping_mul(0x0102_0304))
                .collect();
            let mut d32 = orig32.clone();
            encode_horizontal_u32(&mut d32, stride);
            decode_horizontal_u32(&mut d32, stride);
            assert_eq!(d32, orig32);

            let orig64: Vec<u64> = (0..23)
                .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_0709))
                .collect();
            let mut d64 = orig64.clone();
            encode_horizontal_u64(&mut d64, stride);
            decode_horizontal_u64(&mut d64, stride);
            assert_eq!(d64, orig64);
        }

        // u64 edge cases (stride 0, short slice, even-length stride 2)
        let mut short64 = vec![42u64];
        encode_horizontal_u64(&mut short64, 0);
        decode_horizontal_u64(&mut short64, 2);
        assert_eq!(short64, [42]);
        let orig64_even: Vec<u64> = (0..24)
            .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_0709))
            .collect();
        let mut d64_even = orig64_even.clone();
        encode_horizontal_u64(&mut d64_even, 2);
        decode_horizontal_u64(&mut d64_even, 2);
        assert_eq!(d64_even, orig64_even);

        // Subbyte 1, 2, 4-bit packed horizontal differencing
        for bps in [1u16, 2, 4] {
            for stride in [1usize, 2, 3] {
                for count in [1usize, 3, 5, 11, 17] {
                    let bytes_len = crate::samples::row_byte_len(count, bps).unwrap();
                    let orig: Vec<u8> = (0..bytes_len)
                        .map(|i| ((i * 53 + 17) & 0xFF) as u8)
                        .collect();
                    let mut buf = orig.clone();
                    encode_horizontal_subbyte(&mut buf, bps, count, stride).unwrap();
                    decode_horizontal_subbyte(&mut buf, bps, count, stride).unwrap();
                    // Check logical sample preservation (trailing padding bits are zeroed)
                    let mut u_orig = vec![0u8; count];
                    let mut u_dec = vec![0u8; count];
                    crate::samples::unpack_row_u8(
                        &orig,
                        &mut u_orig,
                        bps,
                        ByteOrder::Big,
                        crate::common::FillOrder::Msb2Lsb,
                        SimdLevel::Scalar,
                    )
                    .unwrap();
                    crate::samples::unpack_row_u8(
                        &buf,
                        &mut u_dec,
                        bps,
                        ByteOrder::Big,
                        crate::common::FillOrder::Msb2Lsb,
                        SimdLevel::Scalar,
                    )
                    .unwrap();
                    assert_eq!(u_dec, u_orig);
                }
            }
        }
        assert!(encode_horizontal_subbyte(&mut [0; 4], 8, 4, 1).is_err());
        assert!(encode_horizontal_subbyte(&mut [0; 4], 4, usize::MAX, 1).is_err());
        assert!(decode_horizontal_subbyte(&mut [0; 4], 4, 4, 0).is_err());
        assert!(try_reserve_u8_exact(&mut Vec::new(), usize::MAX).is_err());
    }

    #[test]
    fn row_and_strip_pipeline_all_predictors_endians_and_levels() {
        // Test Predictor = 1, 2 across 1..=64 and heap-fallback widths (>1024 samples)
        for level in ALL_LEVELS {
            for order in [ByteOrder::Little, ByteOrder::Big] {
                for planar in [PlanarConfig::Contig, PlanarConfig::Separate] {
                    let spp = 3;
                    for bps in [8u16, 16, 32, 64] {
                        let width = if bps == 16 { 420 } else { 190 }; // >1024 u16, >512 u32, >256 u64
                        let row_bytes = width
                            * if planar == PlanarConfig::Contig {
                                spp
                            } else {
                                1
                            }
                            * usize::from(bps / 8);
                        for pred in [PredictorKind::None, PredictorKind::Horizontal] {
                            let spec = PredictorSpec::new(
                                pred,
                                bps,
                                spp,
                                planar,
                                SampleFormat::Uint,
                                order,
                            );
                            let host: Vec<u8> = (0..row_bytes)
                                .map(|i| ((i * 17 + 9) & 0xFF) as u8)
                                .collect();
                            let mut stream = vec![0u8; row_bytes];
                            let mut rt = vec![0u8; row_bytes];
                            encode_row_host_to_stream(&host, &mut stream, spec, level).unwrap();
                            decode_stream_to_host_row(&mut stream, &mut rt, spec, level).unwrap();
                            assert_eq!(rt, host);

                            let mut stream2 = vec![0u8; row_bytes];
                            let mut rt2 = vec![0u8; row_bytes];
                            encode_row_file_order(&host, &mut stream2, spec, level).unwrap();
                            decode_row_file_order(&mut stream2, &mut rt2, spec, level).unwrap();
                            assert_eq!(rt2, host);
                        }
                    }

                    // Sub-byte Predictor = 2 through row API
                    for bps in [1u16, 2, 4] {
                        let spec = PredictorSpec::new(
                            PredictorKind::Horizontal,
                            bps,
                            spp,
                            planar,
                            SampleFormat::Uint,
                            order,
                        )
                        .with_subbyte_horizontal(true);
                        let row = vec![0x5Au8; 12];
                        let mut stream = vec![0u8; 12];
                        let mut rt = vec![0u8; 12];
                        encode_row_host_to_stream(&row, &mut stream, spec, level).unwrap();
                        decode_stream_to_host_row(&mut stream, &mut rt, spec, level).unwrap();
                        assert_eq!(rt, row);
                    }

                    // Predictor = 3 across fp16 (2B), fp24 (3B), f32 (4B), f64 (8B)
                    for bps in [16u16, 24, 32, 64] {
                        let spec = PredictorSpec::new(
                            PredictorKind::FloatingPoint,
                            bps,
                            spp,
                            planar,
                            SampleFormat::IeeeFp,
                            order,
                        );
                        let count = if planar == PlanarConfig::Contig {
                            21 * spp
                        } else {
                            21
                        };
                        let row_bytes = count * usize::from(bps / 8);
                        let host: Vec<u8> = (0..row_bytes)
                            .map(|i| ((i * 37 + 1) & 0xFF) as u8)
                            .collect();
                        let mut stream = vec![0u8; row_bytes];
                        let mut rt = vec![0u8; row_bytes];
                        encode_row_host_to_stream(&host, &mut stream, spec, level).unwrap();
                        decode_stream_to_host_row(&mut stream, &mut rt, spec, level).unwrap();
                        assert_eq!(rt, host);

                        // Also test strip wrappers (multi-row and zero-row/zero-byte)
                        let rows = 3usize;
                        let strip_host = host.repeat(rows);
                        let mut strip_stream = vec![0u8; row_bytes * rows];
                        let mut strip_rt = vec![0u8; row_bytes * rows];
                        encode_strip_host_to_stream(
                            &strip_host,
                            &mut strip_stream,
                            row_bytes,
                            rows,
                            spec,
                            level,
                        )
                        .unwrap();
                        decode_stream_to_host_strip(
                            &mut strip_stream,
                            &mut strip_rt,
                            row_bytes,
                            rows,
                            spec,
                            level,
                        )
                        .unwrap();
                        assert_eq!(strip_rt, strip_host);

                        let mut strip_f_stream = vec![0u8; row_bytes * rows];
                        let mut strip_f_rt = vec![0u8; row_bytes * rows];
                        encode_strip_file_order(
                            &strip_host,
                            &mut strip_f_stream,
                            row_bytes,
                            rows,
                            spec,
                            level,
                        )
                        .unwrap();
                        decode_strip_file_order(
                            &mut strip_f_stream,
                            &mut strip_f_rt,
                            row_bytes,
                            rows,
                            spec,
                            level,
                        )
                        .unwrap();
                        assert_eq!(strip_f_rt, strip_host);
                    }
                }
            }
        }

        // Complex sample swab under Predictor = 1
        let cspec = PredictorSpec::new(
            PredictorKind::None,
            64,
            1,
            PlanarConfig::Contig,
            SampleFormat::ComplexIeeeFp,
            ByteOrder::Big,
        );
        let c_host = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut c_stream = [0u8; 8];
        let mut c_rt = [0u8; 8];
        encode_row_host_to_stream(&c_host, &mut c_stream, cspec, SimdLevel::Scalar).unwrap();
        decode_stream_to_host_row(&mut c_stream, &mut c_rt, cspec, SimdLevel::Scalar).unwrap();
        assert_eq!(c_rt, c_host);

        // Direct FP helpers + empty strip + error cases
        let fp_src = [0u8, 1, 2, 3, 4, 5, 6, 7];
        let mut fp_enc = [0u8; 8];
        let mut fp_dec = [0u8; 8];
        encode_fp_predictor(&fp_src, &mut fp_enc, 4, 1, true).unwrap();
        decode_fp_predictor(&mut fp_enc, &mut fp_dec, 4, 1, true).unwrap();
        assert_eq!(fp_dec, fp_src);
        assert!(encode_fp_predictor(&fp_src, &mut fp_enc, 1, 1, true).is_err());
        assert!(decode_fp_predictor(&mut fp_enc, &mut fp_dec, 1, 1, true).is_err());

        let spec8 = PredictorSpec::new(
            PredictorKind::Horizontal,
            8,
            1,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        );
        encode_strip_host_to_stream(&[], &mut [], 0, 2, spec8, SimdLevel::Scalar).unwrap();
        decode_stream_to_host_strip(&mut [], &mut [], 4, 0, spec8, SimdLevel::Scalar).unwrap();
        encode_strip_file_order(&[], &mut [], 0, 2, spec8, SimdLevel::Scalar).unwrap();
        decode_strip_file_order(&mut [], &mut [], 4, 0, spec8, SimdLevel::Scalar).unwrap();

        let spec16 = PredictorSpec::new(
            PredictorKind::Horizontal,
            16,
            1,
            PlanarConfig::Contig,
            SampleFormat::Uint,
            ByteOrder::Little,
        );
        let bad_spec = PredictorSpec::new(
            PredictorKind::FloatingPoint,
            8,
            1,
            PlanarConfig::Contig,
            SampleFormat::IeeeFp,
            ByteOrder::Little,
        );
        assert!(
            encode_row_host_to_stream(&[0; 2], &mut [0; 2], bad_spec, SimdLevel::Scalar).is_err()
        );
        assert!(
            decode_stream_to_host_row(&mut [0; 2], &mut [0; 2], bad_spec, SimdLevel::Scalar)
                .is_err()
        );
        assert!(
            encode_strip_host_to_stream(&[0; 2], &mut [0; 2], 2, 1, bad_spec, SimdLevel::Scalar)
                .is_err()
        );
        assert!(
            decode_stream_to_host_strip(
                &mut [0; 2],
                &mut [0; 2],
                2,
                1,
                bad_spec,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            decode_stream_to_host_strip(&mut [0; 4], &mut [0; 4], 4, 2, spec16, SimdLevel::Scalar)
                .is_err()
        );
        assert!(
            encode_row_host_to_stream(&[0; 4], &mut [0; 3], spec16, SimdLevel::Scalar).is_err()
        );
        assert!(
            encode_row_host_to_stream(&[0; 3], &mut [0; 3], spec16, SimdLevel::Scalar).is_err()
        );
        assert!(
            encode_strip_host_to_stream(&[0; 4], &mut [0; 4], 4, 2, spec16, SimdLevel::Scalar)
                .is_err()
        );
        assert!(
            encode_strip_host_to_stream(&[0; 4], &mut [0; 2], 2, 2, spec16, SimdLevel::Scalar)
                .is_err()
        );
        assert!(
            encode_strip_host_to_stream(&[], &mut [], usize::MAX, 2, spec16, SimdLevel::Scalar)
                .is_err()
        );
    }

    #[test]
    fn non_byte_multiple_none_and_c_swab_parity_and_simd_bytes() {
        // S1-T13-CONF-R2-001: PredictorKind::None accepts non-byte-multiple bit depths >= 17.
        for &bps in &[17u16, 20, 33, 63] {
            let row_bytes = crate::samples::row_byte_len(1, bps).unwrap();
            let spec = PredictorSpec::new(
                PredictorKind::None,
                bps,
                1,
                PlanarConfig::Contig,
                SampleFormat::Uint,
                ByteOrder::Big,
            );
            let src: Vec<u8> = (0..row_bytes).map(|i| (i as u8).wrapping_add(1)).collect();
            let mut enc = vec![0u8; row_bytes];
            encode_row_host_to_stream(&src, &mut enc, spec, SimdLevel::Avx2).unwrap();
            assert_eq!(enc, src);
            let mut dec = vec![0u8; row_bytes];
            decode_stream_to_host_row(&mut enc.clone(), &mut dec, spec, SimdLevel::Avx2).unwrap();
            assert_eq!(dec, src);
        }

        // S1-T13-CONF-R2-002: PredictorKind::None swab parity across Big/Little for Complex/Uint48.
        let non_native = match ByteOrder::native() {
            ByteOrder::Little => ByteOrder::Big,
            ByteOrder::Big => ByteOrder::Little,
        };
        let cases: &[(u16, SampleFormat, usize)] = &[
            (16, SampleFormat::ComplexInt, 2),
            (32, SampleFormat::ComplexInt, 2),
            (32, SampleFormat::ComplexIeeeFp, 4),
            (48, SampleFormat::Uint, 0),
            (48, SampleFormat::ComplexInt, 0),
            (48, SampleFormat::ComplexIeeeFp, 0),
            (64, SampleFormat::ComplexInt, 4),
            (64, SampleFormat::ComplexIeeeFp, 4),
        ];
        for &(bps, fmt, swab_w) in cases {
            let row_bytes = usize::from(bps / 8) * 3;
            let spec = PredictorSpec::new(
                PredictorKind::None,
                bps,
                1,
                PlanarConfig::Contig,
                fmt,
                non_native,
            );
            let src: Vec<u8> = (0..row_bytes).map(|i| (i as u8).wrapping_add(10)).collect();
            let mut exp = src.clone();
            if swab_w > 1 {
                for ch in exp.chunks_exact_mut(swab_w) {
                    ch.reverse();
                }
            }
            let mut enc = vec![0u8; row_bytes];
            encode_row_host_to_stream(&src, &mut enc, spec, SimdLevel::Avx2).unwrap();
            assert_eq!(enc, exp, "encode bps={bps} fmt={fmt:?}");

            let mut dec = vec![0u8; row_bytes];
            decode_stream_to_host_row(&mut exp.clone(), &mut dec, spec, SimdLevel::Avx2).unwrap();
            assert_eq!(dec, src, "decode bps={bps} fmt={fmt:?}");

            let mut inp = exp.clone();
            decode_strip_host_inplace(&mut inp, row_bytes, 1, spec, SimdLevel::Avx2).unwrap();
            assert_eq!(inp, src, "inplace bps={bps} fmt={fmt:?}");
        }

        // Direct u64_with_level + u16/u32/u64 byte-slice SIMD horizontal encode/decode/inplace.
        for stride in [1usize, 2, 3, 4, 5] {
            let mut u64_row: Vec<u64> = (0..25u64)
                .map(|i| i.wrapping_mul(0x0001_0203_0405))
                .collect();
            let orig_u64 = u64_row.clone();
            encode_horizontal_u64_with_level(&mut u64_row, stride, SimdLevel::Avx2);
            decode_horizontal_u64_with_level(&mut u64_row, stride, SimdLevel::Avx2);
            assert_eq!(u64_row, orig_u64);

            for &bps in &[16u16, 32, 64] {
                let row_bytes = 25 * usize::from(bps / 8);
                for &order in &[ByteOrder::Little, ByteOrder::Big] {
                    let spec = PredictorSpec::new(
                        PredictorKind::Horizontal,
                        bps,
                        stride,
                        PlanarConfig::Contig,
                        SampleFormat::Uint,
                        order,
                    );
                    let src: Vec<u8> = (0..row_bytes)
                        .map(|i| ((i * 19 + 5) & 0xFF) as u8)
                        .collect();
                    let mut stream = vec![0u8; row_bytes];
                    encode_row_host_to_stream(&src, &mut stream, spec, SimdLevel::Avx2).unwrap();
                    let mut dec = vec![0u8; row_bytes];
                    decode_stream_to_host_row(&mut stream.clone(), &mut dec, spec, SimdLevel::Avx2)
                        .unwrap();
                    assert_eq!(dec, src);
                    let mut inp = stream;
                    decode_strip_host_inplace(&mut inp, row_bytes, 1, spec, SimdLevel::Avx2)
                        .unwrap();
                    assert_eq!(inp, src);
                }
            }
        }
    }
}
