// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Esri `Lerc2` (v2.0-v4.0 / file versions `2..=6`) codec implementation.

use crate::bitstuffer::{
    BitStuffFlavor, bit_width_for_max, bitstuff_decode_into, bitstuff_encode_with_bits_budget,
    rle_compress_mask, rle_decompress_mask_into,
};
use crate::error::{
    DEFAULT_MAX_ALLOC_BYTES, LercError, Result, checked_alloc_bytes, checked_total_values,
};
use crate::header::{
    CodecVersion, DataType, LERC1_MAGIC, LERC2_MAGIC, Lerc2Header, read_f32_le, read_f64_le,
    read_i32_le, read_u32_le, same_f64,
};
use crate::huffman::{
    FastByteHuffman, FastHuffmanScratch, HuffmanU8Plan, decode_huffman_raw, decode_huffman_u8_into,
    encode_huffman_stream_into, pack_huffman_u8_plan, plan_huffman_u8,
};
use crate::lerc1;

/// Type-erased immutable sample slice used internally to dispatch generic entrypoints without copying.
#[doc(hidden)]
pub enum SampleSlice<'a> {
    I8(&'a [i8]),
    U8(&'a [u8]),
    I16(&'a [i16]),
    U16(&'a [u16]),
    I32(&'a [i32]),
    U32(&'a [u32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// Type-erased mutable sample slice used internally to decode directly into caller buffers.
#[doc(hidden)]
pub enum SampleSliceMut<'a> {
    I8(&'a mut [i8]),
    U8(&'a mut [u8]),
    I16(&'a mut [i16]),
    U16(&'a mut [u16]),
    I32(&'a mut [i32]),
    U32(&'a mut [u32]),
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

/// Trait implemented by all 8 LERC sample value types (`i8..f64`).
pub trait LercSample: Copy + PartialEq + 'static {
    /// Corresponding LERC [`DataType`] discriminant.
    const DATA_TYPE: DataType;
    /// Canonical zero value for invalid pixels.
    fn zero() -> Self;
    /// Convert this sample to `f64`.
    fn to_f64(self) -> f64;
    /// Reconstruct a sample from `f64` (rounding & clamping for integers).
    fn from_f64(v: f64) -> Self;
    /// Returns `true` if the sample represents IEEE `NaN`.
    fn is_nan(self) -> bool;
    /// Returns `true` if `self` is finite and can be treated as an exact integer.
    fn is_exact_int(self) -> bool;
    /// Decode one little-endian sample from `src`.
    fn read_le(src: &[u8]) -> Result<Self>;
    /// Append one little-endian sample to `dst`.
    fn write_le(self, dst: &mut Vec<u8>);
    /// Borrow `s` as its concrete primitive slice variant.
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_>;
    /// Mutably borrow `s` as its concrete primitive slice variant.
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_>;
}

impl LercSample for i8 {
    const DATA_TYPE: DataType = DataType::Char;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(f64::from(Self::MIN), f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        let &b = src
            .first()
            .ok_or(LercError::Truncated("unexpected EOF reading i8"))?;
        Ok(Self::from_le_bytes([b]))
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.push(self.to_le_bytes()[0]);
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::I8(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::I8(s)
    }
}

impl LercSample for u8 {
    const DATA_TYPE: DataType = DataType::Byte;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(0.0, f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        src.first()
            .copied()
            .ok_or(LercError::Truncated("unexpected EOF reading u8"))
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.push(self);
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::U8(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::U8(s)
    }
}

impl LercSample for i16 {
    const DATA_TYPE: DataType = DataType::Short;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(f64::from(Self::MIN), f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        let Some(b) = src.get(..2) else {
            return Err(LercError::Truncated("unexpected EOF reading i16"));
        };
        Ok(Self::from_le_bytes([b[0], b[1]]))
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::I16(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::I16(s)
    }
}

impl LercSample for u16 {
    const DATA_TYPE: DataType = DataType::UShort;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(0.0, f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        let Some(b) = src.get(..2) else {
            return Err(LercError::Truncated("unexpected EOF reading u16"));
        };
        Ok(Self::from_le_bytes([b[0], b[1]]))
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::U16(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::U16(s)
    }
}

impl LercSample for i32 {
    const DATA_TYPE: DataType = DataType::Int;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(f64::from(Self::MIN), f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        read_i32_le(src, 0)
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::I32(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::I32(s)
    }
}

impl LercSample for u32 {
    const DATA_TYPE: DataType = DataType::UInt;
    fn zero() -> Self {
        0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v.trunc().clamp(0.0, f64::from(Self::MAX)) as Self
    }
    fn is_nan(self) -> bool {
        false
    }
    fn is_exact_int(self) -> bool {
        true
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        read_u32_le(src, 0)
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::U32(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::U32(s)
    }
}

impl LercSample for f32 {
    const DATA_TYPE: DataType = DataType::Float;
    fn zero() -> Self {
        0.0
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(v: f64) -> Self {
        v as Self
    }
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    fn is_exact_int(self) -> bool {
        self.is_finite() && self.fract() == 0.0 && self.abs() <= 16_777_216.0
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        read_f32_le(src, 0)
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::F32(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::F32(s)
    }
}

impl LercSample for f64 {
    const DATA_TYPE: DataType = DataType::Double;
    fn zero() -> Self {
        0.0
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    fn is_exact_int(self) -> bool {
        self.is_finite() && self.fract() == 0.0 && self.abs() <= 9_007_199_254_740_992.0
    }
    fn read_le(src: &[u8]) -> Result<Self> {
        read_f64_le(src, 0)
    }
    fn write_le(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.to_le_bytes());
    }
    #[doc(hidden)]
    fn sample_slice(s: &[Self]) -> SampleSlice<'_> {
        SampleSlice::F64(s)
    }
    #[doc(hidden)]
    fn sample_slice_mut(s: &mut [Self]) -> SampleSliceMut<'_> {
        SampleSliceMut::F64(s)
    }
}

#[inline]
fn lerc1_f32_to_i64(v: f32) -> i64 {
    f64::from(v).round() as i64
}

trait LercSampleExt: LercSample + PartialOrd {
    const IS_FLOAT: bool;
    const MIN_FINITE: Self;
    const MIN_I64: i64;
    const MAX_I64: i64;
    fn exact_eq(self, other: Self) -> bool {
        self == other
    }
    #[inline]
    fn min_sample(self, other: Self) -> Self {
        if other < self { other } else { self }
    }
    #[inline]
    fn max_sample(self, other: Self) -> Self {
        if other > self { other } else { self }
    }
    fn from_f64_wrapping(v: f64) -> Self;
    #[inline]
    fn from_f64_mode(v: f64, _cross_wrap: bool) -> Self {
        Self::from_f64_wrapping(v)
    }
    fn to_i64_sample(self) -> i64 {
        0
    }
    fn from_i64_mode(_v: i64, _cross_wrap: bool) -> Self {
        Self::zero()
    }
    #[inline]
    fn from_i64_unchecked_bounds(_v: i64) -> Self {
        Self::zero()
    }
    fn try_quantize_le_1(_vals: &[Self], _quants: &mut [u32], _base: f64) -> Option<u32> {
        None
    }
    #[inline]
    fn no_data_fallback_max_err() -> f64 {
        0.5
    }
    #[allow(clippy::too_many_arguments)]
    fn try_fast_int_nd_minmax(
        _band_data: &[Self],
        _n_depth: usize,
        _depth_mins: &mut [f64],
        _depth_maxs: &mut [f64],
        _valid_min: &mut f64,
        _valid_max: &mut f64,
    ) -> bool {
        false
    }
    fn try_compute_depth_diff(
        _cur: &[Self],
        _prev: &[Self],
        _diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        None
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        _diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_fallback(vals_dt, src, prev_buf, dst_slice, zmax, cross_wrap);
    }
    #[allow(clippy::too_many_arguments)]
    fn decode_huffman_8bit(
        _src: &[u8],
        _mode: u8,
        _n_cols: usize,
        _n_rows: usize,
        _n_depth: usize,
        _mask: Option<&[u8]>,
        _flavor: BitStuffFlavor,
        _signed_char: bool,
        _dst: &mut [Self],
    ) -> Result<bool> {
        Ok(false)
    }
    fn try_decode_bitplane(
        _src: &[u8],
        _n_cols: usize,
        _n_rows: usize,
        _n_depth: usize,
        _dst: &mut [Self],
    ) -> Result<bool> {
        Ok(false)
    }
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>);
    fn read_raw_slice(src: &[u8], dst: &mut [Self]);
}

trait IntSample: Copy {
    fn to_i64(self) -> i64;
    fn from_i64_c_trunc(v: i64) -> Self;
    fn from_lerc1_f32(v: f32) -> Self;
}

#[inline]
fn i64_to_i32_c_trunc(v: i64) -> i32 {
    if v < i64::from(i32::MIN) || v > i64::from(i32::MAX) {
        i32::MIN
    } else {
        v as i32
    }
}

#[inline]
fn f64_trunc_c_i32(v: f64) -> i32 {
    let t = v.trunc();
    if t.is_nan() || t < f64::from(i32::MIN) || t > f64::from(i32::MAX) {
        i32::MIN
    } else {
        t as i32
    }
}

#[inline]
fn f64_trunc_c_u32(v: f64) -> u32 {
    let t = v.trunc();
    if t.is_nan() || !(-9_223_372_036_854_775_808.0..=9_223_372_036_854_774_784.0).contains(&t) {
        0
    } else {
        (t as i64) as u32
    }
}

impl IntSample for i8 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        i64_to_i32_c_trunc(v) as Self
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl IntSample for u8 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        i64_to_i32_c_trunc(v) as Self
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl IntSample for i16 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        i64_to_i32_c_trunc(v) as Self
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl IntSample for u16 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        i64_to_i32_c_trunc(v) as Self
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl IntSample for i32 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        i64_to_i32_c_trunc(v)
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl IntSample for u32 {
    #[inline]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_c_trunc(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn from_lerc1_f32(v: f32) -> Self {
        lerc1_f32_to_i64(v) as Self
    }
}

impl LercSampleExt for i8 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = Self::MIN as i64;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_i32(v) as Self
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        Some(compute_depth_diff_i32(cur, prev, diff_buf))
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn decode_huffman_8bit(
        src: &[u8],
        mode: u8,
        n_cols: usize,
        n_rows: usize,
        n_depth: usize,
        mask: Option<&[u8]>,
        flavor: BitStuffFlavor,
        signed_char: bool,
        dst: &mut [Self],
    ) -> Result<bool> {
        let mut tmp_u8 = vec![0u8; dst.len()];
        decode_huffman_u8_into(
            src,
            mode,
            n_cols,
            n_rows,
            n_depth,
            mask,
            flavor,
            signed_char,
            &mut tmp_u8,
        )?;
        for (out, &u) in dst.iter_mut().zip(tmp_u8.iter()) {
            *out = u as Self;
        }
        Ok(true)
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        out.extend(src.iter().map(|&v| v as u8));
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s as Self;
        }
    }
}

impl LercSampleExt for u8 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = 0;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_i32(v) as Self
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        Some(compute_depth_diff_i32(cur, prev, diff_buf))
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn decode_huffman_8bit(
        src: &[u8],
        mode: u8,
        n_cols: usize,
        n_rows: usize,
        n_depth: usize,
        mask: Option<&[u8]>,
        flavor: BitStuffFlavor,
        signed_char: bool,
        dst: &mut [Self],
    ) -> Result<bool> {
        decode_huffman_u8_into(
            src,
            mode,
            n_cols,
            n_rows,
            n_depth,
            mask,
            flavor,
            signed_char,
            dst,
        )?;
        Ok(true)
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        out.extend_from_slice(src);
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        dst.copy_from_slice(&src[..dst.len()]);
    }
}

impl LercSampleExt for i16 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = Self::MIN as i64;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_i32(v) as Self
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        Some(compute_depth_diff_i32(cur, prev, diff_buf))
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 2, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(2).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *d = Self::from_le_bytes([c[0], c[1]]);
        }
    }
}

impl LercSampleExt for u16 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = 0;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_i32(v) as Self
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        Some(compute_depth_diff_i32(cur, prev, diff_buf))
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 2, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(2).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *d = Self::from_le_bytes([c[0], c[1]]);
        }
    }
}

impl LercSampleExt for i32 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = Self::MIN as i64;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_i32(v)
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        compute_depth_diff_checked(cur, prev, diff_buf)
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 4, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(4).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = Self::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
}

impl LercSampleExt for u32 {
    const IS_FLOAT: bool = false;
    const MIN_FINITE: Self = 0;
    const MIN_I64: i64 = 0;
    const MAX_I64: i64 = Self::MAX as i64;
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        f64_trunc_c_u32(v)
    }
    #[inline]
    fn to_i64_sample(self) -> i64 {
        i64::from(self)
    }
    #[inline]
    fn from_i64_mode(v: i64, _cross_wrap: bool) -> Self {
        Self::from_i64_c_trunc(v)
    }
    #[inline]
    fn from_i64_unchecked_bounds(v: i64) -> Self {
        v as Self
    }
    #[inline]
    fn try_quantize_le_1(vals: &[Self], quants: &mut [u32], base: f64) -> Option<u32> {
        Some(quantize_int_block(vals, quants, base))
    }
    #[inline]
    fn try_fast_int_nd_minmax(
        band_data: &[Self],
        n_depth: usize,
        depth_mins: &mut [f64],
        depth_maxs: &mut [f64],
        valid_min: &mut f64,
        valid_max: &mut f64,
    ) -> bool {
        fast_int_nd_minmax(
            band_data, n_depth, depth_mins, depth_maxs, valid_min, valid_max,
        );
        true
    }
    #[inline]
    fn try_compute_depth_diff(
        cur: &[Self],
        prev: &[Self],
        diff_buf: &mut [i32],
    ) -> Option<(i32, i32)> {
        compute_depth_diff_checked(cur, prev, diff_buf)
    }
    #[inline]
    fn decode_depth_diff_raw_impl(
        vals_dt: DataType,
        src: &[u8],
        diff_buf: &mut [i32],
        prev_buf: &[Self],
        dst_slice: &mut [Self],
        zmax: f64,
        cross_wrap: bool,
    ) {
        decode_depth_diff_raw_int(
            vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, cross_wrap,
        );
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 4, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(4).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = Self::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
}

impl LercSampleExt for f32 {
    const IS_FLOAT: bool = true;
    const MIN_FINITE: Self = Self::MIN;
    const MIN_I64: i64 = 0;
    const MAX_I64: i64 = 0;
    #[inline]
    fn exact_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        v as Self
    }
    #[inline]
    fn no_data_fallback_max_err() -> f64 {
        0.0
    }
    fn try_decode_bitplane(
        src: &[u8],
        n_cols: usize,
        n_rows: usize,
        n_depth: usize,
        dst: &mut [Self],
    ) -> Result<bool> {
        decode_bitplane_f32_into(src, n_cols, n_rows, n_depth, dst)?;
        Ok(true)
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 4, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(4).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = Self::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
}

impl LercSampleExt for f64 {
    const IS_FLOAT: bool = true;
    const MIN_FINITE: Self = Self::MIN;
    const MIN_I64: i64 = 0;
    const MAX_I64: i64 = 0;
    #[inline]
    fn exact_eq(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
    #[inline]
    fn from_f64_wrapping(v: f64) -> Self {
        v
    }
    #[inline]
    fn no_data_fallback_max_err() -> f64 {
        0.0
    }
    fn try_decode_bitplane(
        src: &[u8],
        n_cols: usize,
        n_rows: usize,
        n_depth: usize,
        dst: &mut [Self],
    ) -> Result<bool> {
        decode_bitplane_f64_into(src, n_cols, n_rows, n_depth, dst)?;
        Ok(true)
    }
    #[inline]
    fn write_raw_slice(src: &[Self], out: &mut Vec<u8>) {
        let start = out.len();
        out.resize(start + src.len() * 8, 0);
        for (dst, &v) in out[start..].chunks_exact_mut(8).zip(src.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
    }
    #[inline]
    fn read_raw_slice(src: &[u8], dst: &mut [Self]) {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(8)) {
            *d = Self::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        }
    }
}

#[inline]
fn sample_bytes_to_f64(dt: DataType, b: &[u8]) -> f64 {
    match dt {
        DataType::Char => i8::from_le_bytes([b[0]]).to_f64(),
        DataType::Byte => b[0].to_f64(),
        DataType::Short => i16::from_le_bytes([b[0], b[1]]).to_f64(),
        DataType::UShort => u16::from_le_bytes([b[0], b[1]]).to_f64(),
        DataType::Int => i32::from_le_bytes([b[0], b[1], b[2], b[3]]).to_f64(),
        DataType::UInt => u32::from_le_bytes([b[0], b[1], b[2], b[3]]).to_f64(),
        DataType::Float => f32::from_le_bytes([b[0], b[1], b[2], b[3]]).to_f64(),
        DataType::Double => {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]).to_f64()
        }
    }
}

#[inline]
fn write_sample_f64(dt: DataType, v: f64, dst: &mut [u8]) {
    match dt {
        DataType::Char => dst[0] = i8::from_f64(v).to_le_bytes()[0],
        DataType::Byte => dst[0] = u8::from_f64(v),
        DataType::Short => dst[..2].copy_from_slice(&i16::from_f64(v).to_le_bytes()),
        DataType::UShort => dst[..2].copy_from_slice(&u16::from_f64(v).to_le_bytes()),
        DataType::Int => dst[..4].copy_from_slice(&i32::from_f64(v).to_le_bytes()),
        DataType::UInt => dst[..4].copy_from_slice(&u32::from_f64(v).to_le_bytes()),
        DataType::Float => dst[..4].copy_from_slice(&f32::from_f64(v).to_le_bytes()),
        DataType::Double => dst[..8].copy_from_slice(&f64::from_f64(v).to_le_bytes()),
    }
}

#[inline]
fn f64_to_sample_buf(dt: DataType, v: f64) -> [u8; 8] {
    let mut buf = [0u8; 8];
    write_sample_f64(dt, v, &mut buf);
    buf
}

/// Encode raster data into a LERC1 or LERC2 byte stream without 4D `noData`.
#[allow(clippy::too_many_arguments)]
pub fn encode<T: LercSample>(
    data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    max_z_error: f64,
    version: CodecVersion,
) -> Result<Vec<u8>> {
    encode_4d_dispatch(
        &T::sample_slice(data),
        data.len(),
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes,
        max_z_error,
        version,
        None,
        None,
    )
}

/// Encode raster data into a LERC stream with explicit `CodecVersion` and per-band 4D `noData`.
#[allow(clippy::too_many_arguments)]
pub fn encode_4d<T: LercSample>(
    data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    max_z_error: f64,
    version: CodecVersion,
    uses_no_data: &[bool],
    no_data_vals: &[f64],
) -> Result<Vec<u8>> {
    encode_4d_dispatch(
        &T::sample_slice(data),
        data.len(),
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes,
        max_z_error,
        version,
        Some(uses_no_data),
        Some(no_data_vals),
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_4d_dispatch(
    data: &SampleSlice<'_>,
    data_len: usize,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    max_z_error: f64,
    version: CodecVersion,
    uses_no_data_opt: Option<&[bool]>,
    no_data_vals_opt: Option<&[f64]>,
) -> Result<Vec<u8>> {
    let total_vals = checked_total_values(n_depth, n_cols, n_rows, n_bands)?;
    if data_len != total_vals {
        return Err(LercError::WrongParam("input data slice length mismatch"));
    }
    let mut owned_nd = Vec::new();
    let mut owned_vals = Vec::new();
    let (uses_no_data, no_data_vals) =
        if let (Some(u), Some(v)) = (uses_no_data_opt, no_data_vals_opt) {
            (u, v)
        } else if n_bands == 1 {
            (&[false][..], &[0.0][..])
        } else {
            let _ = checked_alloc_bytes(n_bands, 8, DEFAULT_MAX_ALLOC_BYTES)?;
            owned_nd.resize(n_bands, false);
            owned_vals.resize(n_bands, 0.0);
            (owned_nd.as_slice(), owned_vals.as_slice())
        };
    if n_masks != 0 && n_masks != 1 && n_masks != n_bands {
        return Err(LercError::WrongParam("n_masks must be 0, 1, or n_bands"));
    }
    if !max_z_error.is_finite() || max_z_error < 0.0 || !(2.0 * max_z_error).is_finite() {
        return Err(LercError::WrongParam("max_z_error must be finite and >= 0"));
    }
    if uses_no_data.len() != n_bands || no_data_vals.len() != n_bands {
        return Err(LercError::WrongParam(
            "uses_no_data and no_data_vals length must equal n_bands",
        ));
    }
    let n_pixels = n_cols * n_rows;
    if n_masks > 0 {
        let m = valid_bytes.ok_or(LercError::WrongParam(
            "valid_bytes must be Some when n_masks > 0",
        ))?;
        if m.len() != n_pixels * n_masks {
            return Err(LercError::WrongParam("valid_bytes length mismatch"));
        }
    }
    if version == CodecVersion::Lerc1 {
        if n_depth != 1 || n_bands != 1 {
            return Err(LercError::WrongParam(
                "LERC1 encoding only supports Float, n_depth=1, n_bands=1",
            ));
        }
        if uses_no_data[0] {
            return Err(LercError::WrongParam("LERC1 does not support 4D noData"));
        }
        if let SampleSlice::F32(f32_slice) = data {
            return lerc1::encode_lerc1(f32_slice, n_cols, n_rows, valid_bytes, max_z_error);
        }
        return Err(LercError::WrongParam(
            "LERC1 encoding only supports Float, n_depth=1, n_bands=1",
        ));
    }
    if version < CodecVersion::Lerc2V4 && n_depth > 1 {
        return Err(LercError::WrongParam(
            "LERC2 versions 2 and 3 only support n_depth = 1",
        ));
    }
    if version < CodecVersion::Lerc2V6 && uses_no_data.iter().any(|&u| u) {
        return Err(LercError::WrongParam("4D noData requires LERC2 version 6"));
    }

    match data {
        SampleSlice::I8(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::U8(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::I16(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::U16(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::I32(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::U32(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::F32(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
        SampleSlice::F64(s) => encode_4d_typed(
            s,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes,
            max_z_error,
            version,
            uses_no_data,
            no_data_vals,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_4d_typed<T: LercSampleExt>(
    data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    max_z_error: f64,
    version: CodecVersion,
    uses_no_data: &[bool],
    no_data_vals: &[f64],
) -> Result<Vec<u8>> {
    let total_vals = n_depth * n_cols * n_rows * n_bands;
    let n_pixels = n_cols * n_rows;
    let dt_sz = T::DATA_TYPE.byte_size();
    let per_band_elems = n_pixels * n_depth;
    let mut out = Vec::with_capacity((total_vals * dt_sz) / 2 + 128);
    let mut prev_mask_written: Option<Vec<u8>> = None;

    for b in 0..n_bands {
        let band_data = &data[b * per_band_elems..(b + 1) * per_band_elems];
        let band_mask_in = match n_masks {
            0 => None,
            1 => valid_bytes,
            _ => valid_bytes.map(|m| &m[b * n_pixels..(b + 1) * n_pixels]),
        };

        let band_eff_mask = encode_single_band_typed(
            band_data,
            n_depth,
            n_cols,
            n_rows,
            band_mask_in,
            max_z_error,
            version,
            n_bands - 1 - b,
            uses_no_data[b],
            no_data_vals[b],
            prev_mask_written.as_deref(),
            b > 0,
            &mut out,
        )?;
        prev_mask_written = band_eff_mask;
    }
    Ok(out)
}

#[inline]
fn init_1d_unmasked_no_nd(
    data: &SampleSlice<'_>,
    n_pixels: usize,
    is_v6: bool,
    eff_mask_vec: &mut Option<Vec<u8>>,
    depth_mins: &mut [f64],
    depth_maxs: &mut [f64],
) -> (usize, f64, f64, bool) {
    let (mut n_valid_px, mut valid_min, mut valid_max, all_valid_is_int_1d) =
        scan_1d_minmax_or_nan(data, n_pixels, is_v6, eff_mask_vec);
    if fast_int_minmax_1d(data).is_some() {
        n_valid_px = apply_1d_minmax(
            valid_min,
            valid_max,
            n_pixels,
            &mut valid_min,
            &mut valid_max,
            depth_mins,
            depth_maxs,
        );
    } else {
        depth_mins[0] = valid_min;
        depth_maxs[0] = valid_max;
    }
    (n_valid_px, valid_min, valid_max, all_valid_is_int_1d)
}

#[inline]
fn fast_int_nd_minmax<T: LercSampleExt>(
    band_data: &[T],
    n_depth: usize,
    depth_mins: &mut [f64],
    depth_maxs: &mut [f64],
    valid_min: &mut f64,
    valid_max: &mut f64,
) {
    let mut mn_t = vec![band_data[0]; n_depth];
    let mut mx_t = vec![band_data[0]; n_depth];
    match n_depth {
        2 => {
            let (mut a0, mut a1) = (band_data[0], band_data[1]);
            let (mut b0, mut b1) = (a0, a1);
            for px in band_data.chunks_exact(2) {
                a0 = a0.min_sample(px[0]);
                b0 = b0.max_sample(px[0]);
                a1 = a1.min_sample(px[1]);
                b1 = b1.max_sample(px[1]);
            }
            mn_t[0] = a0;
            mx_t[0] = b0;
            mn_t[1] = a1;
            mx_t[1] = b1;
        }
        3 => {
            let (mut a0, mut a1, mut a2) = (band_data[0], band_data[1], band_data[2]);
            let (mut b0, mut b1, mut b2) = (a0, a1, a2);
            for px in band_data.chunks_exact(3) {
                a0 = a0.min_sample(px[0]);
                b0 = b0.max_sample(px[0]);
                a1 = a1.min_sample(px[1]);
                b1 = b1.max_sample(px[1]);
                a2 = a2.min_sample(px[2]);
                b2 = b2.max_sample(px[2]);
            }
            mn_t[0] = a0;
            mx_t[0] = b0;
            mn_t[1] = a1;
            mx_t[1] = b1;
            mn_t[2] = a2;
            mx_t[2] = b2;
        }
        4 => {
            let (mut a0, mut a1, mut a2, mut a3) =
                (band_data[0], band_data[1], band_data[2], band_data[3]);
            let (mut b0, mut b1, mut b2, mut b3) = (a0, a1, a2, a3);
            for px in band_data.chunks_exact(4) {
                a0 = a0.min_sample(px[0]);
                b0 = b0.max_sample(px[0]);
                a1 = a1.min_sample(px[1]);
                b1 = b1.max_sample(px[1]);
                a2 = a2.min_sample(px[2]);
                b2 = b2.max_sample(px[2]);
                a3 = a3.min_sample(px[3]);
                b3 = b3.max_sample(px[3]);
            }
            mn_t[0] = a0;
            mx_t[0] = b0;
            mn_t[1] = a1;
            mx_t[1] = b1;
            mn_t[2] = a2;
            mx_t[2] = b2;
            mn_t[3] = a3;
            mx_t[3] = b3;
        }
        _ => {
            for px in band_data.chunks_exact(n_depth) {
                for d in 0..n_depth {
                    mn_t[d] = mn_t[d].min_sample(px[d]);
                    mx_t[d] = mx_t[d].max_sample(px[d]);
                }
            }
        }
    }
    for d in 0..n_depth {
        let dmn = mn_t[d].to_f64();
        let dmx = mx_t[d].to_f64();
        depth_mins[d] = dmn;
        depth_maxs[d] = dmx;
        *valid_min = valid_min.min(dmn);
        *valid_max = valid_max.max(dmx);
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn encode_single_band_typed<T: LercSampleExt>(
    band_data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    user_mask: Option<&[u8]>,
    raw_max_z_error: f64,
    version: CodecVersion,
    n_remaining_bands: usize,
    use_no_data_param: bool,
    no_data_orig_param: f64,
    prev_mask: Option<&[u8]>,
    share_prev_mask: bool,
    blob_out: &mut Vec<u8>,
) -> Result<Option<Vec<u8>>> {
    let dt = T::DATA_TYPE;
    let n_pixels = n_cols * n_rows;
    let orig_nd_val = T::from_f64(no_data_orig_param);
    let has_orig_nd = use_no_data_param && !no_data_orig_param.is_nan();

    let mut eff_mask_vec: Option<Vec<u8>> =
        user_mask.map(|m| m.iter().map(|&b| u8::from(b != 0)).collect());
    let mut n_valid_px = 0usize;
    let mut band_uses_nd = false;
    let mut mixed_nan_legacy = false;
    let mut all_valid_is_int_1d = true;
    let mut valid_min = f64::INFINITY;
    let mut valid_max = f64::NEG_INFINITY;
    let mut depth_mins = vec![f64::INFINITY; n_depth];
    let mut depth_maxs = vec![f64::NEG_INFINITY; n_depth];
    let mut mixed_pixels: Vec<usize> = Vec::new();
    let mut legacy_nan_pixels: Vec<usize> = Vec::new();

    let is_1d_unmasked_no_nd = user_mask.is_none() && !use_no_data_param && n_depth == 1;
    if is_1d_unmasked_no_nd {
        (n_valid_px, valid_min, valid_max, all_valid_is_int_1d) = init_1d_unmasked_no_nd(
            &T::sample_slice(band_data),
            n_pixels,
            version >= CodecVersion::Lerc2V6,
            &mut eff_mask_vec,
            &mut depth_mins,
            &mut depth_maxs,
        );
    } else if !use_no_data_param && n_depth == 1 && eff_mask_vec.is_some() {
        let em = eff_mask_vec.as_deref_mut().expect("checked is_some");
        let mut any_valid = false;
        let mut mn_t = T::zero();
        let mut mx_t = T::zero();
        for (&v, mv) in band_data.iter().zip(em.iter_mut()) {
            if *mv == 0 {
                continue;
            }
            if v.is_nan() {
                *mv = 0;
                continue;
            }
            n_valid_px += 1;
            if any_valid {
                if v < mn_t {
                    mn_t = v;
                }
                if v > mx_t {
                    mx_t = v;
                }
            } else {
                mn_t = v;
                mx_t = v;
                any_valid = true;
            }
        }
        if any_valid {
            valid_min = mn_t.to_f64();
            valid_max = mx_t.to_f64();
            depth_mins[0] = valid_min;
            depth_maxs[0] = valid_max;
        }
    } else if !use_no_data_param
        && eff_mask_vec.is_none()
        && n_depth > 1
        && T::try_fast_int_nd_minmax(
            band_data,
            n_depth,
            &mut depth_mins,
            &mut depth_maxs,
            &mut valid_min,
            &mut valid_max,
        )
    {
        n_valid_px = n_pixels;
    } else {
        for px in 0..n_pixels {
            if let Some(em) = eff_mask_vec.as_deref()
                && em[px] == 0
            {
                continue;
            }
            let base = px * n_depth;
            let mut valid_here = 0usize;
            let mut invalid_here = 0usize;
            let mut saw_nan = false;

            for &v in &band_data[base..base + n_depth] {
                if v.is_nan() {
                    saw_nan = true;
                    invalid_here += 1;
                } else if has_orig_nd && v.exact_eq(orig_nd_val) {
                    invalid_here += 1;
                } else {
                    valid_here += 1;
                }
            }

            if valid_here == 0 {
                let em = eff_mask_vec.get_or_insert_with(|| vec![1u8; n_pixels]);
                em[px] = 0;
                continue;
            }

            n_valid_px += 1;
            if invalid_here > 0 {
                if saw_nan && !use_no_data_param {
                    if version >= CodecVersion::Lerc2V6 {
                        return Err(LercError::NaN);
                    }
                    mixed_nan_legacy = true;
                    legacy_nan_pixels.push(px);
                } else {
                    band_uses_nd = true;
                    mixed_pixels.push(px);
                }
            }

            for d in 0..n_depth {
                let v = band_data[base + d];
                let is_inv = v.is_nan() || (has_orig_nd && v.exact_eq(orig_nd_val));
                if !is_inv {
                    let vf = v.to_f64();
                    valid_min = valid_min.min(vf);
                    valid_max = valid_max.max(vf);
                    depth_mins[d] = depth_mins[d].min(vf);
                    depth_maxs[d] = depth_maxs[d].max(vf);
                }
            }
        }
    }

    if n_valid_px == 0 {
        valid_min = 0.0;
        valid_max = 0.0;
        depth_mins.fill(0.0);
        depth_maxs.fill(0.0);
    }

    let mut owned_work: Option<Vec<T>> = None;
    if mixed_nan_legacy {
        let mut work = band_data.to_vec();
        let sentinel = T::MIN_FINITE;
        let sf = sentinel.to_f64();
        for &px in &legacy_nan_pixels {
            let base = px * n_depth;
            for d in 0..n_depth {
                if work[base + d].is_nan() {
                    work[base + d] = sentinel;
                    valid_min = valid_min.min(sf);
                    valid_max = valid_max.max(sf);
                    depth_mins[d] = depth_mins[d].min(sf);
                    depth_maxs[d] = depth_maxs[d].max(sf);
                }
            }
        }
        owned_work = Some(work);
    }

    let mut mapped_nd_val = 0.0f64;
    let mut orig_nd_out = 0.0f64;
    let mut eff_max_err = compute_eff_max_err(dt, raw_max_z_error);

    if band_uses_nd {
        orig_nd_out = no_data_orig_param;
        let step = compute_no_data_step(
            &T::sample_slice(band_data),
            eff_mask_vec.as_deref(),
            n_depth,
            has_orig_nd,
            no_data_orig_param,
            eff_max_err,
        );
        let mut work = owned_work.take().unwrap_or_else(|| band_data.to_vec());
        if let Some(temp_nd_f) = choose_temp_no_data(dt, valid_min, valid_max, step) {
            let temp_val = T::from_f64(temp_nd_f);
            mapped_nd_val = temp_val.to_f64();
            for &px in &mixed_pixels {
                let base = px * n_depth;
                for v in &mut work[base..base + n_depth] {
                    if v.is_nan() || (has_orig_nd && v.exact_eq(orig_nd_val)) {
                        *v = temp_val;
                    }
                }
            }
        } else {
            eff_max_err = T::no_data_fallback_max_err();
            let safe_val = if no_data_orig_param.is_nan() {
                T::zero()
            } else {
                orig_nd_val
            };
            mapped_nd_val = safe_val.to_f64();
            for &px in &mixed_pixels {
                let base = px * n_depth;
                for v in &mut work[base..base + n_depth] {
                    if v.is_nan() || (has_orig_nd && v.exact_eq(orig_nd_val)) {
                        *v = safe_val;
                    }
                }
            }
        }
        valid_min = f64::INFINITY;
        valid_max = f64::NEG_INFINITY;
        depth_mins.fill(f64::INFINITY);
        depth_maxs.fill(f64::NEG_INFINITY);
        for px in 0..n_pixels {
            if eff_mask_vec.as_deref().is_none_or(|m| m[px] != 0) {
                let base = px * n_depth;
                for d in 0..n_depth {
                    let vf = work[base + d].to_f64();
                    valid_min = valid_min.min(vf);
                    valid_max = valid_max.max(vf);
                    depth_mins[d] = depth_mins[d].min(vf);
                    depth_maxs[d] = depth_maxs[d].max(vf);
                }
            }
        }
        owned_work = Some(work);
    }

    let work_data: &[T] = owned_work.as_deref().unwrap_or(band_data);
    let p = BandFinishParams {
        version,
        n_rows,
        n_cols,
        n_depth,
        n_valid_px,
        dt,
        n_remaining_bands,
        band_uses_nd,
        all_valid_is_int_1d: is_1d_unmasked_no_nd.then_some(all_valid_is_int_1d),
        raw_max_z_error,
        eff_max_err,
        valid_min,
        valid_max,
        mapped_nd_val,
        orig_nd_out,
        depth_mins: &depth_mins,
        depth_maxs: &depth_maxs,
        eff_mask: eff_mask_vec.as_deref(),
        prev_mask,
        share_prev_mask,
    };
    finish_encode_band(&T::sample_slice(work_data), &p, blob_out)?;
    if n_valid_px > 0 && n_valid_px < n_pixels {
        Ok(eff_mask_vec)
    } else {
        Ok(None)
    }
}

struct BandFinishParams<'a> {
    version: CodecVersion,
    n_rows: usize,
    n_cols: usize,
    n_depth: usize,
    n_valid_px: usize,
    dt: DataType,
    n_remaining_bands: usize,
    band_uses_nd: bool,
    all_valid_is_int_1d: Option<bool>,
    raw_max_z_error: f64,
    eff_max_err: f64,
    valid_min: f64,
    valid_max: f64,
    mapped_nd_val: f64,
    orig_nd_out: f64,
    depth_mins: &'a [f64],
    depth_maxs: &'a [f64],
    eff_mask: Option<&'a [u8]>,
    prev_mask: Option<&'a [u8]>,
    share_prev_mask: bool,
}

fn check_band_is_float_int(
    work_data: &SampleSlice<'_>,
    mask: Option<&[u8]>,
    n_depth: usize,
) -> bool {
    fn all_ints<T: LercSample>(s: &[T], mask: Option<&[u8]>, n_depth: usize) -> bool {
        if let Some(m) = mask {
            for (px, &mv) in m.iter().enumerate() {
                if mv != 0
                    && !s[px * n_depth..(px + 1) * n_depth]
                        .iter()
                        .all(|v| v.is_exact_int())
                {
                    return false;
                }
            }
            true
        } else {
            s.iter().all(|v| v.is_exact_int())
        }
    }
    match *work_data {
        SampleSlice::F32(s) => all_ints(s, mask, n_depth),
        SampleSlice::F64(s) => all_ints(s, mask, n_depth),
        SampleSlice::I8(_)
        | SampleSlice::U8(_)
        | SampleSlice::I16(_)
        | SampleSlice::U16(_)
        | SampleSlice::I32(_)
        | SampleSlice::U32(_) => false,
    }
}

fn finish_encode_band(
    work_data: &SampleSlice<'_>,
    p: &BandFinishParams<'_>,
    blob_out: &mut Vec<u8>,
) -> Result<()> {
    let dt = p.dt;
    let dt_sz = dt.byte_size();
    let n_pixels = p.n_cols * p.n_rows;
    let is_int_flag = if p.version >= CodecVersion::Lerc2V6 && p.n_valid_px > 0 {
        if let Some(is_int) = p.all_valid_is_int_1d {
            dt.is_float() && is_int
        } else {
            check_band_is_float_int(work_data, p.eff_mask, p.n_depth)
        }
    } else {
        false
    };

    let mask_bytes = if p.n_valid_px > 0
        && p.n_valid_px < n_pixels
        && let Some(em) = p.eff_mask
        && !(p.share_prev_mask && p.prev_mask == Some(em))
    {
        rle_compress_mask(em)
    } else {
        Vec::new()
    };

    let hdr_max_z_error =
        promote_hdr_max_z_error(dt, p.raw_max_z_error, p.eff_max_err, is_int_flag);

    let hdr = Lerc2Header {
        version: p.version,
        checksum: 0,
        n_rows: p.n_rows,
        n_cols: p.n_cols,
        n_depth: p.n_depth,
        num_valid_pixel: p.n_valid_px,
        micro_block_size: 8,
        blob_size: 0,
        data_type: dt,
        n_remaining_bands: p.n_remaining_bands,
        uses_no_data: p.band_uses_nd,
        is_int: is_int_flag,
        max_z_error: hdr_max_z_error,
        z_min: p.valid_min,
        z_max: p.valid_max,
        no_data_val: p.mapped_nd_val,
        no_data_val_orig: p.orig_nd_out,
        num_bytes_mask: mask_bytes.len(),
        mask_offset: Lerc2Header::header_len(p.version),
    };

    let band_start = blob_out.len();
    hdr.write(blob_out)?;
    blob_out.extend_from_slice(&mask_bytes);

    let all_constant = p.n_valid_px == 0 || (!p.band_uses_nd && same_f64(p.valid_min, p.valid_max));
    if !all_constant {
        if p.version >= CodecVersion::Lerc2V4 {
            for &mn in p.depth_mins {
                blob_out.extend_from_slice(&f64_to_sample_buf(dt, mn)[..dt_sz]);
            }
            for &mx in p.depth_maxs {
                blob_out.extend_from_slice(&f64_to_sample_buf(dt, mx)[..dt_sz]);
            }
        }

        let per_depth_const = p.version >= CodecVersion::Lerc2V4
            && !p.band_uses_nd
            && (0..p.n_depth).all(|d| same_f64(p.depth_mins[d], p.depth_maxs[d]));

        if !per_depth_const {
            encode_band_payload(
                work_data,
                p.eff_mask,
                p.n_cols,
                p.n_rows,
                p.n_depth,
                p.n_valid_px,
                &hdr,
                blob_out,
            )?;
        }
    }

    Lerc2Header::patch_size_and_checksum(p.version, &mut blob_out[band_start..])
}

fn apply_1d_minmax(
    mn: f64,
    mx: f64,
    n_px: usize,
    valid_min: &mut f64,
    valid_max: &mut f64,
    depth_mins: &mut [f64],
    depth_maxs: &mut [f64],
) -> usize {
    *valid_min = mn;
    *valid_max = mx;
    depth_mins[0] = mn;
    depth_maxs[0] = mx;
    n_px
}

fn compute_eff_max_err(dt: DataType, raw: f64) -> f64 {
    if dt.is_integer() {
        if raw < 1.0 { 0.5 } else { raw.floor() }
    } else {
        raw
    }
}

fn compute_no_data_step(
    data: &SampleSlice<'_>,
    mask: Option<&[u8]>,
    n_depth: usize,
    has_orig_nd: bool,
    orig_nd: f64,
    eff_max_err: f64,
) -> f64 {
    fn float_valid_ints<T: LercSample>(
        s: &[T],
        mask: Option<&[u8]>,
        n_depth: usize,
        has_orig_nd: bool,
        orig_nd: f64,
    ) -> bool {
        let orig = T::from_f64(orig_nd);
        for px in 0..(s.len() / n_depth) {
            if mask.is_none_or(|m| m[px] != 0) {
                for &v in &s[px * n_depth..(px + 1) * n_depth] {
                    if !(v.is_nan()
                        || v.is_exact_int()
                        || (has_orig_nd && v.to_f64().to_bits() == orig.to_f64().to_bits()))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
    let all_int = match *data {
        SampleSlice::F32(s) => {
            eff_max_err < 0.5 && float_valid_ints(s, mask, n_depth, has_orig_nd, orig_nd)
        }
        SampleSlice::F64(s) => {
            eff_max_err < 0.5 && float_valid_ints(s, mask, n_depth, has_orig_nd, orig_nd)
        }
        SampleSlice::I8(_)
        | SampleSlice::U8(_)
        | SampleSlice::I16(_)
        | SampleSlice::U16(_)
        | SampleSlice::I32(_)
        | SampleSlice::U32(_) => true,
    };
    if all_int {
        (2.0 * eff_max_err).max(1.0)
    } else {
        2.0 * eff_max_err
    }
}

fn promote_hdr_max_z_error(dt: DataType, raw: f64, eff: f64, is_int_flag: bool) -> f64 {
    if (dt.is_integer() && raw < 1.0) || (is_int_flag && raw < 0.5) {
        0.5
    } else {
        eff
    }
}

fn choose_temp_no_data(dt: DataType, valid_min: f64, valid_max: f64, step: f64) -> Option<f64> {
    let min_sep = step.max(1.0);
    let margin = min_sep * 2.0;
    let (cand_lo, cand_hi) = match dt {
        DataType::Char => (-128.0, 127.0),
        DataType::Byte => (0.0, 255.0),
        DataType::Short => (f64::from(i16::MIN), f64::from(i16::MAX)),
        DataType::UShort => (0.0, f64::from(u16::MAX)),
        DataType::Int => (f64::from(i32::MIN), f64::from(i32::MAX)),
        DataType::UInt => (0.0, f64::from(u32::MAX)),
        DataType::Float => (-3.0e38, 3.0e38),
        DataType::Double => (-1.0e300, 1.0e300),
    };
    let below = (valid_min - margin).floor();
    if below >= cand_lo {
        let q = if dt == DataType::Float {
            f64::from(below as f32)
        } else {
            below
        };
        if q < valid_min && (valid_min - q) >= min_sep {
            return Some(q);
        }
    }
    let above = (valid_max + margin).ceil();
    if above <= cand_hi {
        let q = if dt == DataType::Float {
            f64::from(above as f32)
        } else {
            above
        };
        if q > valid_max && (q - valid_max) >= min_sep {
            return Some(q);
        }
    }
    None
}

#[inline]
fn lower_bound_8bit_block(mn: i32, mx: i32, n_blk: usize, bloom_all: u64) -> usize {
    if mn == mx {
        return if mn == 0 { 1 } else { 2 };
    }
    let nb = bit_width_for_max((mx - mn) as u32);
    let flat = 4 + (n_blk * nb).div_ceil(8);
    if nb < 4 {
        return flat;
    }
    let min_nz = (bloom_all.count_ones() as usize).saturating_sub(1);
    if min_nz >= 31 {
        return flat;
    }
    let idx_bits = bit_width_for_max(min_nz as u32);
    let lut_min = 5 + (min_nz * nb).div_ceil(8) + (n_blk * idx_bits).div_ceil(8);
    flat.min(lut_min)
}

#[allow(clippy::too_many_arguments)]
fn can_8bit_beat_const_depth<T: LercSampleExt + IntSample, const D: usize>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    try_diff: bool,
    byte_limit: usize,
) -> bool {
    let nb_v = n_rows.div_ceil(8);
    let nb_h = n_cols.div_ceil(8);
    let mut lb = 0usize;

    for bi in 0..nb_v {
        let r0 = bi * 8;
        let r1 = (r0 + 8).min(n_rows);
        for bj in 0..nb_h {
            let c0 = bj * 8;
            let c1 = (c0 + 8).min(n_cols);
            let n_blk_full = (r1 - r0) * (c1 - c0);
            let n_blk = if let Some(m) = mask {
                let mut cnt = 0usize;
                for r in r0..r1 {
                    for &mv in &m[r * n_cols + c0..r * n_cols + c1] {
                        if mv != 0 {
                            cnt += 1;
                        }
                    }
                }
                if cnt == 0 {
                    lb += D;
                    if lb >= byte_limit {
                        return false;
                    }
                    continue;
                }
                cnt
            } else {
                n_blk_full
            };

            let mut mn = [i32::MAX; D];
            let mut mx = [i32::MIN; D];
            let mut bloom = [0u64; D];
            let mut dmn = [i32::MAX; D];
            let mut dmx = [i32::MIN; D];
            let mut dbloom = [0u64; D];

            if n_blk == n_blk_full {
                for r in r0..r1 {
                    let row = &work_data[(r * n_cols + c0) * D..(r * n_cols + c1) * D];
                    for px in row.chunks_exact(D) {
                        let mut prev_v = 0i32;
                        for d in 0..D {
                            let v = px[d].to_i64() as i32;
                            if v < mn[d] {
                                mn[d] = v;
                            }
                            if v > mx[d] {
                                mx[d] = v;
                            }
                            bloom[d] |= 1u64 << (((v as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                            if try_diff && d > 0 {
                                let dv = v - prev_v;
                                if dv < dmn[d] {
                                    dmn[d] = dv;
                                }
                                if dv > dmx[d] {
                                    dmx[d] = dv;
                                }
                                dbloom[d] |=
                                    1u64 << (((dv as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                            }
                            prev_v = v;
                        }
                    }
                }
            } else {
                let m = mask.expect("n_blk < n_blk_full implies Some(mask)");
                for r in r0..r1 {
                    let row_px = r * n_cols;
                    let row_m = &m[row_px + c0..row_px + c1];
                    let row_w = &work_data[(row_px + c0) * D..(row_px + c1) * D];
                    for (cc, px) in row_w.chunks_exact(D).enumerate() {
                        if row_m[cc] == 0 {
                            continue;
                        }
                        let mut prev_v = 0i32;
                        for d in 0..D {
                            let v = px[d].to_i64() as i32;
                            if v < mn[d] {
                                mn[d] = v;
                            }
                            if v > mx[d] {
                                mx[d] = v;
                            }
                            bloom[d] |= 1u64 << (((v as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                            if try_diff && d > 0 {
                                let dv = v - prev_v;
                                if dv < dmn[d] {
                                    dmn[d] = dv;
                                }
                                if dv > dmx[d] {
                                    dmx[d] = dv;
                                }
                                dbloom[d] |=
                                    1u64 << (((dv as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                            }
                            prev_v = v;
                        }
                    }
                }
            }

            lb += lower_bound_8bit_block(mn[0], mx[0], n_blk, bloom[0]);
            for d in 1..D {
                let b_indep = lower_bound_8bit_block(mn[d], mx[d], n_blk, bloom[d]);
                let b = if try_diff {
                    b_indep.min(lower_bound_8bit_block(dmn[d], dmx[d], n_blk, dbloom[d]))
                } else {
                    b_indep
                };
                lb += b;
            }
            if lb >= byte_limit {
                return false;
            }
        }
    }
    true
}

fn can_8bit_tiles_beat_huffman<T: LercSampleExt + IntSample>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    hdr: &Lerc2Header,
    byte_limit: usize,
) -> bool {
    if hdr.micro_block_size != 8 {
        return true;
    }
    let try_diff = hdr.version >= CodecVersion::Lerc2V5 && n_depth > 1 && hdr.max_z_error < 1.0;
    match n_depth {
        1 => {
            can_8bit_beat_const_depth::<T, 1>(work_data, mask, n_cols, n_rows, try_diff, byte_limit)
        }
        2 => {
            can_8bit_beat_const_depth::<T, 2>(work_data, mask, n_cols, n_rows, try_diff, byte_limit)
        }
        3 => {
            can_8bit_beat_const_depth::<T, 3>(work_data, mask, n_cols, n_rows, try_diff, byte_limit)
        }
        4 => {
            can_8bit_beat_const_depth::<T, 4>(work_data, mask, n_cols, n_rows, try_diff, byte_limit)
        }
        _ => {
            let nb_v = n_rows.div_ceil(8);
            let nb_h = n_cols.div_ceil(8);
            let mut lb = 0usize;
            let mut mn = vec![i32::MAX; n_depth];
            let mut mx = vec![i32::MIN; n_depth];
            let mut bloom = vec![0u64; n_depth];
            let mut dmn = vec![i32::MAX; n_depth];
            let mut dmx = vec![i32::MIN; n_depth];
            let mut dbloom = vec![0u64; n_depth];
            for bi in 0..nb_v {
                let r0 = bi * 8;
                let r1 = (r0 + 8).min(n_rows);
                for bj in 0..nb_h {
                    let c0 = bj * 8;
                    let c1 = (c0 + 8).min(n_cols);
                    let mut n_blk = 0usize;
                    mn.fill(i32::MAX);
                    mx.fill(i32::MIN);
                    bloom.fill(0);
                    dmn.fill(i32::MAX);
                    dmx.fill(i32::MIN);
                    dbloom.fill(0);
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let px = r * n_cols + c;
                            if mask.is_some_and(|m| m[px] == 0) {
                                continue;
                            }
                            n_blk += 1;
                            let base = px * n_depth;
                            let mut prev_v = 0i32;
                            for d in 0..n_depth {
                                let v = work_data[base + d].to_i64() as i32;
                                mn[d] = mn[d].min(v);
                                mx[d] = mx[d].max(v);
                                bloom[d] |=
                                    1u64 << (((v as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                                if try_diff && d > 0 {
                                    let dv = v - prev_v;
                                    dmn[d] = dmn[d].min(dv);
                                    dmx[d] = dmx[d].max(dv);
                                    dbloom[d] |= 1u64
                                        << (((dv as u32).wrapping_mul(0x9E37_79B9) >> 26) & 63);
                                }
                                prev_v = v;
                            }
                        }
                    }
                    if n_blk == 0 {
                        lb += n_depth;
                    } else {
                        lb += lower_bound_8bit_block(mn[0], mx[0], n_blk, bloom[0]);
                        for d in 1..n_depth {
                            let b_indep = lower_bound_8bit_block(mn[d], mx[d], n_blk, bloom[d]);
                            lb += if try_diff {
                                b_indep
                                    .min(lower_bound_8bit_block(dmn[d], dmx[d], n_blk, dbloom[d]))
                            } else {
                                b_indep
                            };
                        }
                    }
                    if lb >= byte_limit {
                        return false;
                    }
                }
            }
            true
        }
    }
}

#[inline]
fn slice_minmax<T: LercSampleExt>(s: &[T]) -> (f64, f64) {
    let mut mn = s[0].to_f64();
    let mut mx = mn;
    for &v in &s[1..] {
        let vf = v.to_f64();
        if vf < mn {
            mn = vf;
        }
        if vf > mx {
            mx = vf;
        }
    }
    (mn, mx)
}

#[inline]
fn scan_1d_float_slice<T: LercSampleExt>(
    s: &[T],
    n_pixels: usize,
    check_int: bool,
    eff_mask_vec: &mut Option<Vec<u8>>,
) -> (usize, f64, f64, bool) {
    let mut n_valid_px = 0usize;
    let mut valid_min = f64::INFINITY;
    let mut valid_max = f64::NEG_INFINITY;
    let mut all_valid_is_int = true;
    for (px, &v) in s.iter().enumerate() {
        if v.is_nan() {
            let em = eff_mask_vec.get_or_insert_with(|| vec![1u8; n_pixels]);
            em[px] = 0;
            continue;
        }
        n_valid_px += 1;
        let vf = v.to_f64();
        valid_min = valid_min.min(vf);
        valid_max = valid_max.max(vf);
        if check_int && all_valid_is_int && !v.is_exact_int() {
            all_valid_is_int = false;
        }
    }
    (n_valid_px, valid_min, valid_max, all_valid_is_int)
}

#[inline]
fn scan_1d_f32_slice(
    s: &[f32],
    n_pixels: usize,
    check_int: bool,
    eff_mask_vec: &mut Option<Vec<u8>>,
) -> (usize, f64, f64, bool) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut has_nan = false;
    for &v in s {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
        has_nan |= v.is_nan();
    }
    if !has_nan {
        let all_int = !check_int || s.iter().all(|&v| v.is_exact_int());
        return (n_pixels, f64::from(mn), f64::from(mx), all_int);
    }
    scan_1d_float_slice(s, n_pixels, check_int, eff_mask_vec)
}

#[inline]
fn scan_1d_f64_slice(
    s: &[f64],
    n_pixels: usize,
    check_int: bool,
    eff_mask_vec: &mut Option<Vec<u8>>,
) -> (usize, f64, f64, bool) {
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut has_nan = false;
    for &v in s {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
        has_nan |= v.is_nan();
    }
    if !has_nan {
        let all_int = !check_int || s.iter().all(|&v| v.is_exact_int());
        return (n_pixels, mn, mx, all_int);
    }
    scan_1d_float_slice(s, n_pixels, check_int, eff_mask_vec)
}

#[inline]
fn scan_1d_minmax_or_nan(
    slice: &SampleSlice<'_>,
    n_pixels: usize,
    check_int: bool,
    eff_mask_vec: &mut Option<Vec<u8>>,
) -> (usize, f64, f64, bool) {
    match *slice {
        SampleSlice::I8(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::U8(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::I16(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::U16(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::I32(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::U32(s) => {
            let (mn, mx) = slice_minmax(s);
            (n_pixels, mn, mx, true)
        }
        SampleSlice::F32(s) => scan_1d_f32_slice(s, n_pixels, check_int, eff_mask_vec),
        SampleSlice::F64(s) => scan_1d_f64_slice(s, n_pixels, check_int, eff_mask_vec),
    }
}

#[inline]
fn fast_int_minmax_1d(slice: &SampleSlice<'_>) -> Option<(f64, f64)> {
    match *slice {
        SampleSlice::I8(s) => Some(slice_minmax(s)),
        SampleSlice::U8(s) => Some(slice_minmax(s)),
        SampleSlice::I16(s) => Some(slice_minmax(s)),
        SampleSlice::U16(s) => Some(slice_minmax(s)),
        SampleSlice::I32(s) => Some(slice_minmax(s)),
        SampleSlice::U32(s) => Some(slice_minmax(s)),
        SampleSlice::F32(_) | SampleSlice::F64(_) => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_8bit_band<T: LercSampleExt + IntSample>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    hdr: &Lerc2Header,
    flavor: BitStuffFlavor,
    scale: f64,
    raw_limit: usize,
    huff_plan: Option<(&HuffmanU8Plan, &[u8])>,
    out: &mut Vec<u8>,
) {
    let tile_limit = huff_plan
        .as_ref()
        .map_or_else(|| raw_limit.saturating_sub(2), |(p, _)| p.encoded_len());
    let try_tiles = tile_limit > 0
        && (huff_plan.is_none()
            || can_8bit_tiles_beat_huffman(
                work_data, mask, n_cols, n_rows, n_depth, hdr, tile_limit,
            ));
    let mut tiles_buf = if try_tiles {
        Vec::with_capacity(tile_limit.min(raw_limit) + 64)
    } else {
        Vec::new()
    };
    let tiles_ok = try_tiles
        && encode_tiles_typed(
            work_data,
            mask,
            n_cols,
            n_rows,
            n_depth,
            hdr,
            flavor,
            scale,
            tile_limit,
            &mut tiles_buf,
        );

    if tiles_ok && 2 + tiles_buf.len() < raw_limit {
        out.push(0x00);
        out.push(0x00);
        out.extend_from_slice(&tiles_buf);
        return;
    }
    if let Some((plan, u8_vals)) = huff_plan {
        let (mode, hbytes) =
            pack_huffman_u8_plan(plan, u8_vals, n_cols, n_rows, n_depth, mask, hdr.version);
        out.push(0x00);
        out.push(mode);
        out.extend_from_slice(&hbytes);
        return;
    }
    write_raw_data_block(work_data, mask, n_depth, out);
}

#[allow(clippy::too_many_arguments)]
fn encode_tiles_or_raw_typed<T: LercSampleExt>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    hdr: &Lerc2Header,
    flavor: BitStuffFlavor,
    scale: f64,
    raw_limit: usize,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.push(0x00);
    let tiles_ok = encode_tiles_typed(
        work_data,
        mask,
        n_cols,
        n_rows,
        n_depth,
        hdr,
        flavor,
        scale,
        start + raw_limit,
        out,
    );
    if !tiles_ok || out.len() - start >= raw_limit {
        out.truncate(start);
        write_raw_data_block(work_data, mask, n_depth, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_band_payload(
    slice: &SampleSlice<'_>,
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    n_valid_px: usize,
    hdr: &Lerc2Header,
    out: &mut Vec<u8>,
) -> Result<()> {
    let dt = hdr.data_type;
    let dt_sz = dt.byte_size();
    let flavor = if hdr.version == CodecVersion::Lerc2V2 {
        BitStuffFlavor::V2
    } else {
        BitStuffFlavor::V3Plus
    };
    let scale = effective_quant_scale(hdr);
    let raw_limit = 1 + n_valid_px * n_depth * dt_sz;
    let try_bitplane =
        hdr.version >= CodecVersion::Lerc2V6 && !hdr.is_int && hdr.max_z_error == 0.0;
    let try_8bit = same_f64(hdr.max_z_error, 0.5);

    match *slice {
        SampleSlice::I8(i8s) => {
            if try_8bit {
                let u8_tmp: Vec<u8> = i8s.iter().map(|&v| v as u8).collect();
                let plan = plan_huffman_u8(
                    &u8_tmp,
                    n_cols,
                    n_rows,
                    n_depth,
                    mask,
                    hdr.version,
                    raw_limit.saturating_sub(2),
                    true,
                )?;
                finish_8bit_band(
                    i8s,
                    mask,
                    n_cols,
                    n_rows,
                    n_depth,
                    hdr,
                    flavor,
                    scale,
                    raw_limit,
                    plan.as_ref().map(|p| (p, u8_tmp.as_slice())),
                    out,
                );
            } else {
                encode_tiles_or_raw_typed(
                    i8s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
                );
            }
            Ok(())
        }
        SampleSlice::U8(u8s) => {
            if try_8bit {
                let plan = plan_huffman_u8(
                    u8s,
                    n_cols,
                    n_rows,
                    n_depth,
                    mask,
                    hdr.version,
                    raw_limit.saturating_sub(2),
                    false,
                )?;
                finish_8bit_band(
                    u8s,
                    mask,
                    n_cols,
                    n_rows,
                    n_depth,
                    hdr,
                    flavor,
                    scale,
                    raw_limit,
                    plan.as_ref().map(|p| (p, u8s)),
                    out,
                );
            } else {
                encode_tiles_or_raw_typed(
                    u8s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
                );
            }
            Ok(())
        }
        SampleSlice::I16(s) => {
            encode_tiles_or_raw_typed(
                s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
            );
            Ok(())
        }
        SampleSlice::U16(s) => {
            encode_tiles_or_raw_typed(
                s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
            );
            Ok(())
        }
        SampleSlice::I32(s) => {
            encode_tiles_or_raw_typed(
                s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
            );
            Ok(())
        }
        SampleSlice::U32(s) => {
            encode_tiles_or_raw_typed(
                s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
            );
            Ok(())
        }
        SampleSlice::F32(f32s) => {
            if try_bitplane {
                if let Some(bp) = try_encode_bitplane_f32(f32s, n_cols, n_rows, n_depth, raw_limit)
                {
                    out.extend_from_slice(&bp);
                } else {
                    write_raw_data_block(f32s, mask, n_depth, out);
                }
            } else {
                encode_tiles_or_raw_typed(
                    f32s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
                );
            }
            Ok(())
        }
        SampleSlice::F64(f64s) => {
            if try_bitplane {
                if let Some(bp) = try_encode_bitplane_f64(f64s, n_cols, n_rows, n_depth, raw_limit)
                {
                    out.extend_from_slice(&bp);
                } else {
                    write_raw_data_block(f64s, mask, n_depth, out);
                }
            } else {
                encode_tiles_or_raw_typed(
                    f64s, mask, n_cols, n_rows, n_depth, hdr, flavor, scale, raw_limit, out,
                );
            }
            Ok(())
        }
    }
}

fn write_raw_data_block<T: LercSampleExt>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_depth: usize,
    out: &mut Vec<u8>,
) {
    out.push(0x01);
    if let Some(m) = mask {
        for (px, &mv) in m.iter().enumerate() {
            if mv != 0 {
                let off = px * n_depth;
                T::write_raw_slice(&work_data[off..off + n_depth], out);
            }
        }
    } else {
        T::write_raw_slice(work_data, out);
    }
}

#[inline]
fn effective_quant_scale(hdr: &Lerc2Header) -> f64 {
    2.0 * hdr.max_z_error
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_interior_8x8_nd<T: LercSampleExt, const D: usize>(
    work_data: &[T],
    n_cols: usize,
    r0: usize,
    c0: usize,
    col_tag: u8,
    scale: f64,
    flavor: BitStuffFlavor,
    try_depth_diff: bool,
    q_buf: &mut [u32],
    diff_buf: &mut [i32],
    diff_out: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let mut vals = [[T::zero(); 64]; D];
    let mut mn_t = [T::zero(); D];
    let mut mx_t = [T::zero(); D];
    for d in 0..D {
        let v = work_data[(r0 * n_cols + c0) * D + d];
        mn_t[d] = v;
        mx_t[d] = v;
    }
    for rr in 0..8 {
        let row = &work_data[((r0 + rr) * n_cols + c0) * D..((r0 + rr) * n_cols + c0 + 8) * D];
        let k0 = rr * 8;
        for (cc, px) in row.chunks_exact(D).enumerate() {
            let k = k0 + cc;
            for d in 0..D {
                let v = px[d];
                vals[d][k] = v;
                mn_t[d] = mn_t[d].min_sample(v);
                mx_t[d] = mx_t[d].max_sample(v);
            }
        }
    }
    for d in 0..D {
        let mn_f = mn_t[d].to_f64();
        let mx_f = mx_t[d].to_f64();
        if try_depth_diff
            && d > 0
            && !(mn_f == 0.0 && mx_f == 0.0)
            && !(same_f64(mn_f, mx_f) && vals[d][0] != vals[d - 1][0])
            && let Some((dmn, dmx)) = T::try_compute_depth_diff(&vals[d], &vals[d - 1], diff_buf)
        {
            if dmn == dmx && (dmn == 0 || !same_f64(mn_f, mx_f)) {
                encode_one_block_typed(
                    diff_buf,
                    f64::from(dmn),
                    f64::from(dmx),
                    col_tag | 1,
                    1.0,
                    flavor,
                    q_buf,
                    out,
                );
                continue;
            }
            let indep_start = out.len();
            encode_one_block_typed(&vals[d], mn_f, mx_f, col_tag, scale, flavor, q_buf, out);
            let indep_len = out.len() - indep_start;
            let diff_nb = bit_width_for_max(dmx.wrapping_sub(dmn) as u32).max(1);
            let diff_off_len = if (-128..=127).contains(&dmn) {
                2
            } else if (0..=65_535).contains(&dmn) {
                3
            } else {
                5
            };
            let diff_flat_len = diff_off_len + 2 + 8 * diff_nb;
            if indep_len > 11
                && (dmn == dmx
                    || diff_flat_len < indep_len
                    || (diff_nb < 10 && diff_off_len + 12 < indep_len))
            {
                diff_out.clear();
                if encode_one_block_budget(
                    diff_buf,
                    f64::from(dmn),
                    f64::from(dmx),
                    col_tag | 1,
                    1.0,
                    flavor,
                    q_buf,
                    Some(indep_len),
                    diff_out,
                ) {
                    out.truncate(indep_start);
                    out.extend_from_slice(diff_out);
                }
            }
            continue;
        }
        encode_one_block_typed(&vals[d], mn_f, mx_f, col_tag, scale, flavor, q_buf, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tiles_typed<T: LercSampleExt>(
    work_data: &[T],
    mask: Option<&[u8]>,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    hdr: &Lerc2Header,
    flavor: BitStuffFlavor,
    scale: f64,
    byte_limit: usize,
    out: &mut Vec<u8>,
) -> bool {
    let mbs = hdr.micro_block_size;
    let nb_v = n_rows.div_ceil(mbs);
    let nb_h = n_cols.div_ceil(mbs);
    let mut stack_vals = [T::zero(); 64];
    let mut stack_prev = [T::zero(); 64];
    let mut stack_quants = [0u32; 64];
    let mut stack_diffs = [0i32; 64];

    let try_depth_diff = hdr.version >= CodecVersion::Lerc2V5
        && n_depth > 1
        && !T::IS_FLOAT
        && hdr.max_z_error < 1.0;
    let mut diff_out = if try_depth_diff {
        Vec::with_capacity(260)
    } else {
        Vec::new()
    };

    for bi in 0..nb_v {
        let r0 = bi * mbs;
        let r1 = (r0 + mbs).min(n_rows);
        for bj in 0..nb_h {
            if out.len() >= byte_limit {
                return false;
            }
            let c0 = bj * mbs;
            let c1 = (c0 + mbs).min(n_cols);
            let col_tag = if hdr.version < CodecVersion::Lerc2V5 {
                ((c0 >> 3) & 0x0f) as u8
            } else {
                ((c0 >> 3) & 0x0e) as u8
            };

            let blk_vals_buf: &mut [T] = &mut stack_vals;
            let prev_vals_buf: &mut [T] = &mut stack_prev;
            let q_buf: &mut [u32] = &mut stack_quants;
            let diff_buf: &mut [i32] = &mut stack_diffs;

            let full_8x8 = mbs == 8 && r1 - r0 == 8 && c1 - c0 == 8;
            let mut is_full_valid = full_8x8;
            if let Some(m) = mask
                && full_8x8
            {
                let mut any = 0u64;
                let mut all = !0u64;
                for rr in 0..8 {
                    let row = &m[(r0 + rr) * n_cols + c0..(r0 + rr) * n_cols + c0 + 8];
                    let w = u64::from_ne_bytes([
                        row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
                    ]);
                    any |= w;
                    all &= w;
                }
                if any == 0 {
                    out.resize(out.len() + n_depth, (col_tag << 2) | 2);
                    continue;
                }
                is_full_valid = all == 0x0101_0101_0101_0101;
            }

            if is_full_valid {
                match n_depth {
                    1 => {
                        let mut mn_t = work_data[r0 * n_cols + c0];
                        let mut mx_t = mn_t;
                        for rr in 0..8 {
                            let row =
                                &work_data[(r0 + rr) * n_cols + c0..(r0 + rr) * n_cols + c0 + 8];
                            let dst = &mut blk_vals_buf[rr * 8..(rr + 1) * 8];
                            for cc in 0..8 {
                                let v = row[cc];
                                dst[cc] = v;
                                if v < mn_t {
                                    mn_t = v;
                                }
                                if v > mx_t {
                                    mx_t = v;
                                }
                            }
                        }
                        encode_one_block_typed(
                            &blk_vals_buf[..64],
                            mn_t.to_f64(),
                            mx_t.to_f64(),
                            col_tag,
                            scale,
                            flavor,
                            &mut q_buf[..64],
                            out,
                        );
                        continue;
                    }
                    2 => {
                        encode_interior_8x8_nd::<T, 2>(
                            work_data,
                            n_cols,
                            r0,
                            c0,
                            col_tag,
                            scale,
                            flavor,
                            try_depth_diff,
                            &mut q_buf[..64],
                            &mut diff_buf[..64],
                            &mut diff_out,
                            out,
                        );
                        continue;
                    }
                    3 => {
                        encode_interior_8x8_nd::<T, 3>(
                            work_data,
                            n_cols,
                            r0,
                            c0,
                            col_tag,
                            scale,
                            flavor,
                            try_depth_diff,
                            &mut q_buf[..64],
                            &mut diff_buf[..64],
                            &mut diff_out,
                            out,
                        );
                        continue;
                    }
                    4 => {
                        encode_interior_8x8_nd::<T, 4>(
                            work_data,
                            n_cols,
                            r0,
                            c0,
                            col_tag,
                            scale,
                            flavor,
                            try_depth_diff,
                            &mut q_buf[..64],
                            &mut diff_buf[..64],
                            &mut diff_out,
                            out,
                        );
                        continue;
                    }
                    _ => {}
                }
            }

            if n_depth == 1 {
                let mut k = 0usize;
                let mut mn_t = T::zero();
                let mut mx_t = T::zero();
                if let Some(m) = mask {
                    for r in r0..r1 {
                        let m_row = &m[r * n_cols + c0..r * n_cols + c1];
                        let w_row = &work_data[r * n_cols + c0..r * n_cols + c1];
                        for (&mv, &v) in m_row.iter().zip(w_row.iter()) {
                            if mv != 0 {
                                blk_vals_buf[k] = v;
                                if k == 0 {
                                    mn_t = v;
                                    mx_t = v;
                                } else {
                                    if v < mn_t {
                                        mn_t = v;
                                    }
                                    if v > mx_t {
                                        mx_t = v;
                                    }
                                }
                                k += 1;
                            }
                        }
                    }
                } else {
                    for r in r0..r1 {
                        let w_row = &work_data[r * n_cols + c0..r * n_cols + c1];
                        for &v in w_row {
                            blk_vals_buf[k] = v;
                            if k == 0 {
                                mn_t = v;
                                mx_t = v;
                            } else {
                                if v < mn_t {
                                    mn_t = v;
                                }
                                if v > mx_t {
                                    mx_t = v;
                                }
                            }
                            k += 1;
                        }
                    }
                }
                if k == 0 {
                    out.push((col_tag << 2) | 2);
                } else {
                    encode_one_block_typed(
                        &blk_vals_buf[..k],
                        mn_t.to_f64(),
                        mx_t.to_f64(),
                        col_tag,
                        scale,
                        flavor,
                        &mut q_buf[..k],
                        out,
                    );
                }
                continue;
            }

            let n_blk_valid = if let Some(m) = mask {
                let mut cnt = 0usize;
                for r in r0..r1 {
                    for &mv in &m[r * n_cols + c0..r * n_cols + c1] {
                        if mv != 0 {
                            cnt += 1;
                        }
                    }
                }
                cnt
            } else {
                (r1 - r0) * (c1 - c0)
            };

            if n_blk_valid == 0 {
                out.resize(out.len() + n_depth, (col_tag << 2) | 2);
                continue;
            }

            for d in 0..n_depth {
                let mut k = 0usize;
                let mut mn_t = T::zero();
                let mut mx_t = T::zero();
                if let Some(m) = mask {
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let px = r * n_cols + c;
                            if m[px] != 0 {
                                let v = work_data[px * n_depth + d];
                                blk_vals_buf[k] = v;
                                if k == 0 {
                                    mn_t = v;
                                    mx_t = v;
                                } else {
                                    if v < mn_t {
                                        mn_t = v;
                                    }
                                    if v > mx_t {
                                        mx_t = v;
                                    }
                                }
                                k += 1;
                            }
                        }
                    }
                } else {
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let px = r * n_cols + c;
                            let v = work_data[px * n_depth + d];
                            blk_vals_buf[k] = v;
                            if k == 0 {
                                mn_t = v;
                                mx_t = v;
                            } else {
                                if v < mn_t {
                                    mn_t = v;
                                }
                                if v > mx_t {
                                    mx_t = v;
                                }
                            }
                            k += 1;
                        }
                    }
                }

                let indep_start = out.len();
                encode_one_block_typed(
                    &blk_vals_buf[..n_blk_valid],
                    mn_t.to_f64(),
                    mx_t.to_f64(),
                    col_tag,
                    scale,
                    flavor,
                    &mut q_buf[..n_blk_valid],
                    out,
                );

                if try_depth_diff
                    && d > 0
                    && out.len() - indep_start > 1
                    && let Some((dmn, dmx)) = T::try_compute_depth_diff(
                        &blk_vals_buf[..n_blk_valid],
                        &prev_vals_buf[..n_blk_valid],
                        &mut diff_buf[..n_blk_valid],
                    )
                {
                    let indep_len = out.len() - indep_start;
                    if dmn == dmx || indep_len > 4 {
                        diff_out.clear();
                        if encode_one_block_budget(
                            &diff_buf[..n_blk_valid],
                            f64::from(dmn),
                            f64::from(dmx),
                            col_tag | 1,
                            1.0,
                            flavor,
                            &mut q_buf[..n_blk_valid],
                            Some(indep_len),
                            &mut diff_out,
                        ) {
                            out.truncate(indep_start);
                            out.extend_from_slice(&diff_out);
                        }
                    }
                }

                if try_depth_diff && d + 1 < n_depth {
                    prev_vals_buf[..n_blk_valid].copy_from_slice(&blk_vals_buf[..n_blk_valid]);
                }
            }
        }
    }
    out.len() < byte_limit
}

#[inline]
fn compute_depth_diff_i32<I: IntSample>(cur: &[I], prev: &[I], diff_buf: &mut [i32]) -> (i32, i32) {
    let mut dmn = i32::MAX;
    let mut dmx = i32::MIN;
    for ((dst, &a), &b) in diff_buf.iter_mut().zip(cur.iter()).zip(prev.iter()) {
        let d32 = (a.to_i64() as i32) - (b.to_i64() as i32);
        *dst = d32;
        dmn = dmn.min(d32);
        dmx = dmx.max(d32);
    }
    (dmn, dmx)
}

#[inline]
fn compute_depth_diff_checked<I: IntSample>(
    cur: &[I],
    prev: &[I],
    diff_buf: &mut [i32],
) -> Option<(i32, i32)> {
    let mut dmn = i32::MAX;
    let mut dmx = i32::MIN;
    for ((dst, &a), &b) in diff_buf.iter_mut().zip(cur.iter()).zip(prev.iter()) {
        let d32 = i32::try_from(a.to_i64() - b.to_i64()).ok()?;
        *dst = d32;
        dmn = dmn.min(d32);
        dmx = dmx.max(d32);
    }
    Some((dmn, dmx))
}

#[inline]
fn quantize_int_block<I: IntSample>(vals: &[I], quants: &mut [u32], base: f64) -> u32 {
    let base_i = base as i64;
    let mut max_q = 0u32;
    for (q_dst, &v) in quants.iter_mut().zip(vals.iter()) {
        let q = (v.to_i64() - base_i) as u32;
        *q_dst = q;
        max_q |= q;
    }
    max_q
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_one_block_typed<T: LercSampleExt>(
    vals: &[T],
    min_v: f64,
    max_v: f64,
    bits5_2: u8,
    scale: f64,
    flavor: BitStuffFlavor,
    quants: &mut [u32],
    out: &mut Vec<u8>,
) {
    let _ = encode_one_block_budget(
        vals, min_v, max_v, bits5_2, scale, flavor, quants, None, out,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_one_block_budget<T: LercSampleExt>(
    vals: &[T],
    min_v: f64,
    max_v: f64,
    bits5_2: u8,
    scale: f64,
    flavor: BitStuffFlavor,
    quants: &mut [u32],
    max_bytes: Option<usize>,
    out: &mut Vec<u8>,
) -> bool {
    let dt = T::DATA_TYPE;
    let dt_sz = dt.byte_size();
    let n_vals = vals.len();
    let raw_bytes = 1 + n_vals * dt_sz;
    let budget = max_bytes.map_or(raw_bytes, |b| b.min(raw_bytes));
    let tag = (bits5_2 & 0x0f) << 2;

    if min_v == 0.0 && max_v == 0.0 {
        if 1 < budget {
            out.push(tag | 2);
            return true;
        }
        return false;
    }
    if same_f64(min_v, max_v) {
        let pos = out.len();
        out.push(0);
        let (ot, _) = encode_lerc2_offset(dt, min_v, out);
        out[pos] = (ot << 6) | tag | 3;
        if let Some(limit) = max_bytes
            && out.len() - pos >= limit
        {
            out.truncate(pos);
            return false;
        }
        return true;
    }

    if scale > 0.0 {
        let hdr_pos = out.len();
        out.push(0);
        let (ot, base) = encode_lerc2_offset(dt, min_v, out);
        let off_end = out.len();
        let off_len = off_end - hdr_pos;
        let span = (max_v - base) / scale;
        let max_bs2_val = f64::from(1u32 << 31);
        let span_i = max_v - base;
        let can_try_pack = if !T::IS_FLOAT
            && n_vals <= 255
            && scale <= 1.0
            && span_i >= 0.0
            && span_i < max_bs2_val
            && span_i.fract() == 0.0
        {
            let est_nb = bit_width_for_max(span_i as u32).max(1);
            let flat_bytes = match flavor {
                BitStuffFlavor::V2 => (n_vals * est_nb).div_ceil(32) * 4,
                BitStuffFlavor::V3Plus => (n_vals * est_nb).div_ceil(8),
            };
            let can_flat = off_len + 2 + flat_bytes < budget;
            let can_lut = flavor == BitStuffFlavor::V3Plus
                && n_vals >= 8
                && (4..32).contains(&est_nb)
                && off_len + 2 + 1 + est_nb.div_ceil(8) + n_vals.div_ceil(8) < budget;
            can_flat || can_lut
        } else {
            true
        };
        if can_try_pack
            && span.is_finite()
            && span >= 0.0
            && span < max_bs2_val
            && off_len + 2 < budget
        {
            let mut ok = true;
            let mut max_q = 0u32;
            if scale <= 1.0
                && let Some(qmax) = T::try_quantize_le_1(vals, quants, base)
            {
                max_q = qmax;
            } else {
                let inv_scale = 1.0 / scale;
                let max_qf = (max_v - base) * inv_scale + 0.5;
                if min_v.is_finite()
                    && max_v.is_finite()
                    && base <= min_v
                    && max_qf.is_finite()
                    && max_qf >= 0.0
                    && max_qf < max_bs2_val
                    && (base + max_qf.floor() * scale).is_finite()
                {
                    for (q_dst, &v) in quants.iter_mut().zip(vals.iter()) {
                        let q = ((v.to_f64() - base) * inv_scale + 0.5) as u32;
                        *q_dst = q;
                        max_q |= q;
                    }
                } else {
                    ok = false;
                }
            }

            // Esri BitStuffer2 limits numBits to 1..=31 so bit 5 (0x20) remains unambiguous LUT flag.
            if ok && max_q <= 0x7FFF_FFFF {
                if max_q == 0 {
                    // Never emit `0x80` (`numBits == 0`); downgrade to constant block.
                    if base == 0.0 {
                        out.truncate(hdr_pos + 1);
                        out[hdr_pos] = tag | 2;
                    } else {
                        out.truncate(off_end);
                        out[hdr_pos] = (ot << 6) | tag | 3;
                    }
                    // `off_len + 2 < budget <= limit` already holds, so `1 <= off_len < limit`.
                    return true;
                }
                let num_bits = bit_width_for_max(max_q);
                out[hdr_pos] = (ot << 6) | tag | 1;
                let bs_budget = budget - off_len;
                if bitstuff_encode_with_bits_budget(quants, num_bits, flavor, bs_budget, out)
                    .expect("block element count <= u32::MAX")
                {
                    return true;
                }
            }
        }
        out.truncate(hdr_pos);
    }

    if let Some(limit) = max_bytes
        && raw_bytes >= limit
    {
        return false;
    }
    out.push(tag); // mode 0 raw
    T::write_raw_slice(vals, out);
    true
}

fn encode_lerc2_offset(dt: DataType, val: f64, out: &mut Vec<u8>) -> (u8, f64) {
    let fits_u8 = val.fract() == 0.0 && (0.0..=255.0).contains(&val);
    let fits_i8 = val.fract() == 0.0 && (-128.0..=127.0).contains(&val);
    let fits_u16 = val.fract() == 0.0 && (0.0..=65535.0).contains(&val);
    let fits_i16 = val.fract() == 0.0 && (-32768.0..=32767.0).contains(&val);
    let fits_i32 = val.fract() == 0.0 && val >= f64::from(i32::MIN) && val <= f64::from(i32::MAX);

    match dt {
        DataType::Char => {
            let v = val as i8;
            out.push(v.to_le_bytes()[0]);
            (0, f64::from(v))
        }
        DataType::Byte => {
            let v = val as u8;
            out.push(v);
            (0, f64::from(v))
        }
        DataType::Short => {
            if fits_i8 {
                let v = val as i8;
                out.push(v.to_le_bytes()[0]);
                (2, f64::from(v))
            } else if fits_u8 {
                let v = val as u8;
                out.push(v);
                (1, f64::from(v))
            } else {
                let v = val as i16;
                out.extend_from_slice(&v.to_le_bytes());
                (0, f64::from(v))
            }
        }
        DataType::UShort => {
            if fits_u8 {
                let v = val as u8;
                out.push(v);
                (1, f64::from(v))
            } else {
                let v = val as u16;
                out.extend_from_slice(&v.to_le_bytes());
                (0, f64::from(v))
            }
        }
        DataType::Int => {
            if fits_u8 {
                let v = val as u8;
                out.push(v);
                (3, f64::from(v))
            } else if fits_i16 {
                let v = val as i16;
                out.extend_from_slice(&v.to_le_bytes());
                (2, f64::from(v))
            } else if fits_u16 {
                let v = val as u16;
                out.extend_from_slice(&v.to_le_bytes());
                (1, f64::from(v))
            } else {
                let v = val as i32;
                out.extend_from_slice(&v.to_le_bytes());
                (0, f64::from(v))
            }
        }
        DataType::UInt => {
            if fits_u8 {
                let v = val as u8;
                out.push(v);
                (2, f64::from(v))
            } else if fits_u16 {
                let v = val as u16;
                out.extend_from_slice(&v.to_le_bytes());
                (1, f64::from(v))
            } else {
                let v = val as u32;
                out.extend_from_slice(&v.to_le_bytes());
                (0, f64::from(v))
            }
        }
        DataType::Float => {
            if fits_u8 {
                let v = val as u8;
                out.push(v);
                (2, f64::from(v))
            } else if fits_i16 {
                let v = val as i16;
                out.extend_from_slice(&v.to_le_bytes());
                (1, f64::from(v))
            } else {
                let v = val as f32;
                out.extend_from_slice(&v.to_le_bytes());
                (0, f64::from(v))
            }
        }
        DataType::Double => {
            if fits_i16 {
                let v = val as i16;
                out.extend_from_slice(&v.to_le_bytes());
                (3, f64::from(v))
            } else if fits_i32 {
                let v = val as i32;
                out.extend_from_slice(&v.to_le_bytes());
                (2, f64::from(v))
            } else {
                let f = val as f32;
                if same_f64(f64::from(f), val) {
                    out.extend_from_slice(&f.to_le_bytes());
                    (1, f64::from(f))
                } else {
                    out.extend_from_slice(&val.to_le_bytes());
                    (0, val)
                }
            }
        }
    }
}

fn read_lerc2_offset(dt: DataType, otype: u8, src: &[u8], pos: &mut usize) -> Result<f64> {
    let take1 = |p: &mut usize| -> Result<u8> {
        let b = *src
            .get(*p)
            .ok_or(LercError::Truncated("LERC2 offset u8/i8 truncated"))?;
        *p += 1;
        Ok(b)
    };
    let take2 = |p: &mut usize| -> Result<[u8; 2]> {
        let Some(s) = p.checked_add(2).and_then(|end| src.get(*p..end)) else {
            return Err(LercError::Truncated("LERC2 offset 2B truncated"));
        };
        *p += 2;
        Ok([s[0], s[1]])
    };
    let take4 = |p: &mut usize| -> Result<[u8; 4]> {
        let Some(s) = p.checked_add(4).and_then(|end| src.get(*p..end)) else {
            return Err(LercError::Truncated("LERC2 offset 4B truncated"));
        };
        *p += 4;
        Ok([s[0], s[1], s[2], s[3]])
    };

    match (dt, otype) {
        (DataType::Char, 0) | (DataType::Short, 2) => {
            Ok(f64::from(i8::from_le_bytes([take1(pos)?])))
        }
        (DataType::Byte, 0)
        | (DataType::Short | DataType::UShort | DataType::UInt, 1)
        | (DataType::Int, 3)
        | (DataType::UInt | DataType::Float, 2) => {
            if matches!((dt, otype), (DataType::UInt, 1)) {
                Ok(f64::from(u16::from_le_bytes(take2(pos)?)))
            } else {
                Ok(f64::from(take1(pos)?))
            }
        }
        (DataType::Short, 0) | (DataType::Int, 2) | (DataType::Double, 3) => {
            Ok(f64::from(i16::from_le_bytes(take2(pos)?)))
        }
        (DataType::UShort, 0) | (DataType::Int, 1) => {
            Ok(f64::from(u16::from_le_bytes(take2(pos)?)))
        }
        (DataType::Int, 0) | (DataType::Double, 2) => {
            Ok(f64::from(i32::from_le_bytes(take4(pos)?)))
        }
        (DataType::UInt, 0) => Ok(f64::from(u32::from_le_bytes(take4(pos)?))),
        (DataType::Float, 0) | (DataType::Double, 1) => {
            Ok(f64::from(f32::from_le_bytes(take4(pos)?)))
        }
        (DataType::Float, 1) => Ok(f64::from(i16::from_le_bytes(take2(pos)?))),
        (DataType::Double, 0) => {
            let v = read_f64_le(src, *pos)?;
            *pos += 8;
            Ok(v)
        }
        _ => Err(LercError::CorruptData("unsupported LERC2 offset type")),
    }
}

#[inline]
fn rot_top9_f32(u: u32) -> u32 {
    ((u & 0x7f80_0000) << 1) | ((u >> 31) << 23) | (u & 0x007f_ffff)
}

#[inline]
fn inv_rot_top9_f32(u: u32) -> u32 {
    ((u & 0x0080_0000) << 8) | ((u & 0xff00_0000) >> 1) | (u & 0x007f_ffff)
}

#[inline]
fn bp_sub_f32(cur: u32, ref_u: u32) -> u32 {
    let top9 = ((cur >> 23).wrapping_sub(ref_u >> 23)) & 0x01ff;
    let mant = cur.wrapping_sub(ref_u) & 0x007f_ffff;
    (top9 << 23) | mant
}

#[inline]
fn bp_add_f32(ref_u: u32, enc: u32) -> u32 {
    let top9 = ((ref_u >> 23).wrapping_add(enc >> 23)) & 0x01ff;
    let mant = ref_u.wrapping_add(enc) & 0x007f_ffff;
    (top9 << 23) | mant
}

#[inline]
fn bp_sub_f64(cur: u64, ref_u: u64) -> u64 {
    let top12 = (((cur >> 52).wrapping_sub(ref_u >> 52)) & 0x0fff) << 52;
    let mant = cur.wrapping_sub(ref_u) & 0x000f_ffff_ffff_ffff;
    top12 | mant
}

#[inline]
fn bp_add_f64(ref_u: u64, enc: u64) -> u64 {
    let top12 = (((ref_u >> 52).wrapping_add(enc >> 52)) & 0x0fff) << 52;
    let mant = ref_u.wrapping_add(enc) & 0x000f_ffff_ffff_ffff;
    top12 | mant
}

struct BitPlaneScratch {
    planes: Vec<Vec<u8>>,
    delta: Vec<u8>,
    rle: Vec<u8>,
    huff: FastHuffmanScratch,
}

impl BitPlaneScratch {
    fn new(n_planes: usize, total: usize) -> Self {
        Self {
            planes: (0..n_planes).map(|_| vec![0u8; total]).collect(),
            delta: Vec::new(),
            rle: Vec::with_capacity(total / 2 + 16),
            huff: FastHuffmanScratch::new(),
        }
    }
}

#[inline]
fn bitplane_grid_dims(n_cols: usize, n_rows: usize, n_depth: usize) -> (usize, usize) {
    if n_depth == 1 {
        (n_rows, n_cols)
    } else {
        (n_rows * n_cols, n_depth)
    }
}

fn fill_bitplane_f32_chunk(
    planes: &mut [Vec<u8>],
    prev_row: &mut [u32],
    words: &[f32],
    rows: usize,
    cols: usize,
    pred: u8,
    dst_offset: usize,
) {
    let n = rows * cols;
    let [p0v, p1v, p2v, p3v] = planes else {
        return;
    };
    let p0 = &mut p0v[dst_offset..dst_offset + n];
    let p1 = &mut p1v[dst_offset..dst_offset + n];
    let p2 = &mut p2v[dst_offset..dst_offset + n];
    let p3 = &mut p3v[dst_offset..dst_offset + n];

    if pred == 0 {
        for (idx, &f) in words[..n].iter().enumerate() {
            let bytes = rot_top9_f32(f.to_bits()).to_le_bytes();
            p0[idx] = bytes[0];
            p1[idx] = bytes[1];
            p2[idx] = bytes[2];
            p3[idx] = bytes[3];
        }
    } else if pred == 1 {
        for r in 0..rows {
            let row_off = r * cols;
            let row = &words[row_off..row_off + cols];
            let r0 = &mut p0[row_off..row_off + cols];
            let r1 = &mut p1[row_off..row_off + cols];
            let r2 = &mut p2[row_off..row_off + cols];
            let r3 = &mut p3[row_off..row_off + cols];
            let mut left = 0u32;
            for c in 0..cols {
                let raw_u = rot_top9_f32(row[c].to_bits());
                let enc_u = if c == 0 {
                    raw_u
                } else {
                    bp_sub_f32(raw_u, left)
                };
                left = raw_u;
                let bytes = enc_u.to_le_bytes();
                r0[c] = bytes[0];
                r1[c] = bytes[1];
                r2[c] = bytes[2];
                r3[c] = bytes[3];
            }
        }
    } else {
        prev_row.fill(0);
        for r in 0..rows {
            let row_off = r * cols;
            let row = &words[row_off..row_off + cols];
            let r0 = &mut p0[row_off..row_off + cols];
            let r1 = &mut p1[row_off..row_off + cols];
            let r2 = &mut p2[row_off..row_off + cols];
            let r3 = &mut p3[row_off..row_off + cols];
            let mut left = 0u32;
            let mut above_left = 0u32;
            for (c, above_slot) in prev_row[..cols].iter_mut().enumerate() {
                let raw_u = rot_top9_f32(row[c].to_bits());
                let above = *above_slot;
                let ref_u = if r == 0 && c == 0 {
                    0
                } else if r == 0 {
                    left
                } else if c == 0 {
                    above
                } else {
                    bp_add_f32(left, bp_sub_f32(above, above_left))
                };
                let enc_u = bp_sub_f32(raw_u, ref_u);
                above_left = above;
                *above_slot = raw_u;
                left = raw_u;
                let bytes = enc_u.to_le_bytes();
                r0[c] = bytes[0];
                r1[c] = bytes[1];
                r2[c] = bytes[2];
                r3[c] = bytes[3];
            }
        }
    }
}

fn fill_bitplane_f64_chunk(
    planes: &mut [Vec<u8>],
    prev_row: &mut [u64],
    words: &[f64],
    rows: usize,
    cols: usize,
    pred: u8,
    dst_offset: usize,
) {
    let n = rows * cols;
    let [p0v, p1v, p2v, p3v, p4v, p5v, p6v, p7v] = planes else {
        return;
    };
    let p0 = &mut p0v[dst_offset..dst_offset + n];
    let p1 = &mut p1v[dst_offset..dst_offset + n];
    let p2 = &mut p2v[dst_offset..dst_offset + n];
    let p3 = &mut p3v[dst_offset..dst_offset + n];
    let p4 = &mut p4v[dst_offset..dst_offset + n];
    let p5 = &mut p5v[dst_offset..dst_offset + n];
    let p6 = &mut p6v[dst_offset..dst_offset + n];
    let p7 = &mut p7v[dst_offset..dst_offset + n];

    if pred == 0 {
        for (idx, &f) in words[..n].iter().enumerate() {
            let bytes = f.to_bits().to_le_bytes();
            p0[idx] = bytes[0];
            p1[idx] = bytes[1];
            p2[idx] = bytes[2];
            p3[idx] = bytes[3];
            p4[idx] = bytes[4];
            p5[idx] = bytes[5];
            p6[idx] = bytes[6];
            p7[idx] = bytes[7];
        }
    } else {
        prev_row.fill(0);
        for r in 0..rows {
            let row_off = r * cols;
            let row = &words[row_off..row_off + cols];
            let mut left = 0u64;
            let mut above_left = 0u64;
            for (c, above_slot) in prev_row[..cols].iter_mut().enumerate() {
                let idx = row_off + c;
                let raw_u = row[c].to_bits();
                let above = *above_slot;
                let ref_u = if pred == 1 {
                    if c == 0 { 0 } else { left }
                } else if r == 0 && c == 0 {
                    0
                } else if r == 0 {
                    left
                } else if c == 0 {
                    above
                } else {
                    bp_add_f64(left, bp_sub_f64(above, above_left))
                };
                let enc_u = bp_sub_f64(raw_u, ref_u);
                above_left = above;
                *above_slot = raw_u;
                left = raw_u;
                let bytes = enc_u.to_le_bytes();
                p0[idx] = bytes[0];
                p1[idx] = bytes[1];
                p2[idx] = bytes[2];
                p3[idx] = bytes[3];
                p4[idx] = bytes[4];
                p5[idx] = bytes[5];
                p6[idx] = bytes[6];
                p7[idx] = bytes[7];
            }
        }
    }
}

fn select_bitplane_predictors_f32(words: &[f32], rows: usize, cols: usize) -> ([u8; 3], usize) {
    let total = rows * cols;
    if rows < 64 || total < 32 * 1024 {
        return ([2, 1, 0], 3);
    }
    let strip_rows = 8192usize.div_ceil(cols).clamp(4, (rows / 12).max(4));
    let strip_elems = strip_rows * cols;
    let starts = [rows / 6, rows / 2, (5 * rows) / 6 - strip_rows];
    let mut sample_scratch = BitPlaneScratch::new(4, 3 * strip_elems);
    let mut prev_row = vec![0u32; cols];
    let mut scores = [(usize::MAX, 2u8), (usize::MAX, 1u8), (usize::MAX, 0u8)];
    for (slot, pred) in scores.iter_mut().zip([2u8, 1u8, 0u8]) {
        for (si, &r_start) in starts.iter().enumerate() {
            let src = &words[r_start * cols..(r_start + strip_rows) * cols];
            fill_bitplane_f32_chunk(
                &mut sample_scratch.planes,
                &mut prev_row,
                src,
                strip_rows,
                cols,
                pred,
                si * strip_elems,
            );
        }
        let est = select_bitplane_plans(&mut sample_scratch, 4, usize::MAX)
            .map_or(usize::MAX, |(bytes, _)| bytes);
        *slot = (est, pred);
    }
    scores.sort_unstable_by_key(|&(bytes, p)| (bytes, 2 - p));
    let threshold = scores[0].0.saturating_add(scores[0].0 / 20);
    let mut order = [0u8; 3];
    let mut count = 0usize;
    for &(bytes, pred) in &scores {
        if count == 0 || bytes <= threshold {
            order[count] = pred;
            count += 1;
        }
    }
    (order, count)
}

fn select_bitplane_predictors_f64(words: &[f64], rows: usize, cols: usize) -> ([u8; 3], usize) {
    let total = rows * cols;
    if rows < 64 || total < 32 * 1024 {
        return ([2, 1, 0], 3);
    }
    let strip_rows = 8192usize.div_ceil(cols).clamp(4, (rows / 12).max(4));
    let strip_elems = strip_rows * cols;
    let starts = [rows / 6, rows / 2, (5 * rows) / 6 - strip_rows];
    let mut sample_scratch = BitPlaneScratch::new(8, 3 * strip_elems);
    let mut prev_row = vec![0u64; cols];
    let mut scores = [(usize::MAX, 2u8), (usize::MAX, 1u8), (usize::MAX, 0u8)];
    for (slot, pred) in scores.iter_mut().zip([2u8, 1u8, 0u8]) {
        for (si, &r_start) in starts.iter().enumerate() {
            let src = &words[r_start * cols..(r_start + strip_rows) * cols];
            fill_bitplane_f64_chunk(
                &mut sample_scratch.planes,
                &mut prev_row,
                src,
                strip_rows,
                cols,
                pred,
                si * strip_elems,
            );
        }
        let est = select_bitplane_plans(&mut sample_scratch, 8, usize::MAX)
            .map_or(usize::MAX, |(bytes, _)| bytes);
        *slot = (est, pred);
    }
    scores.sort_unstable_by_key(|&(bytes, p)| (bytes, 2 - p));
    let threshold = scores[0].0.saturating_add(scores[0].0 / 20);
    let mut order = [0u8; 3];
    let mut count = 0usize;
    for &(bytes, pred) in &scores {
        if count == 0 || bytes <= threshold {
            order[count] = pred;
            count += 1;
        }
    }
    (order, count)
}

fn try_encode_bitplane_f32(
    words: &[f32],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    raw_len_limit: usize,
) -> Option<Vec<u8>> {
    let total = n_cols * n_rows * n_depth;
    let (rows, cols) = bitplane_grid_dims(n_cols, n_rows, n_depth);
    let (order, count) = select_bitplane_predictors_f32(words, rows, cols);
    let mut best: Option<(u8, usize, BitPlanePlans)> = None;
    let mut scratch = BitPlaneScratch::new(4, total);
    let mut prev_row = vec![0u32; cols];
    let mut last_filled_pred = u8::MAX;

    for &pred in &order[..count] {
        fill_bitplane_f32_chunk(
            &mut scratch.planes,
            &mut prev_row,
            words,
            rows,
            cols,
            pred,
            0,
        );
        last_filled_pred = pred;
        let limit = best.as_ref().map_or(raw_len_limit, |b| b.1);
        if let Some((total_bytes, plans)) = select_bitplane_plans(&mut scratch, 4, limit) {
            best = Some((pred, total_bytes, plans));
        }
    }
    best.map(|(pred, total_bytes, plans)| {
        let needs_planes = plans[..4].iter().any(|p| {
            matches!(
                p,
                Some((BitPlaneChoice::Raw | BitPlaneChoice::Huffman { .. }, _))
            )
        });
        if needs_planes && last_filled_pred != pred {
            fill_bitplane_f32_chunk(
                &mut scratch.planes,
                &mut prev_row,
                words,
                rows,
                cols,
                pred,
                0,
            );
        }
        emit_bitplane_blob(&scratch.planes, pred, total_bytes, plans)
    })
}

fn try_encode_bitplane_f64(
    words: &[f64],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    raw_len_limit: usize,
) -> Option<Vec<u8>> {
    let total = n_cols * n_rows * n_depth;
    let (rows, cols) = bitplane_grid_dims(n_cols, n_rows, n_depth);
    let (order, count) = select_bitplane_predictors_f64(words, rows, cols);
    let mut best: Option<(u8, usize, BitPlanePlans)> = None;
    let mut scratch = BitPlaneScratch::new(8, total);
    let mut prev_row = vec![0u64; cols];
    let mut last_filled_pred = u8::MAX;

    for &pred in &order[..count] {
        fill_bitplane_f64_chunk(
            &mut scratch.planes,
            &mut prev_row,
            words,
            rows,
            cols,
            pred,
            0,
        );
        last_filled_pred = pred;
        let limit = best.as_ref().map_or(raw_len_limit, |b| b.1);
        if let Some((total_bytes, plans)) = select_bitplane_plans(&mut scratch, 8, limit) {
            best = Some((pred, total_bytes, plans));
        }
    }
    best.map(|(pred, total_bytes, plans)| {
        let needs_planes = plans[..8].iter().any(|p| {
            matches!(
                p,
                Some((BitPlaneChoice::Raw | BitPlaneChoice::Huffman { .. }, _))
            )
        });
        if needs_planes && last_filled_pred != pred {
            fill_bitplane_f64_chunk(
                &mut scratch.planes,
                &mut prev_row,
                words,
                rows,
                cols,
                pred,
                0,
            );
        }
        emit_bitplane_blob(&scratch.planes, pred, total_bytes, plans)
    })
}

#[allow(clippy::large_enum_variant)]
enum BitPlaneChoice {
    Constant {
        flg: u8,
        val: u8,
    },
    Raw,
    Rle {
        flg: u8,
        data: Vec<u8>,
    },
    Huffman {
        flg: u8,
        table: FastByteHuffman,
        body_bytes: usize,
    },
}

type BitPlanePlans = [Option<(BitPlaneChoice, usize)>; 8];

fn count_plane_hist_and_adj(
    plane: &[u8],
    counts0: &mut [u64; 256],
    counts1: &mut [u64; 256],
) -> (usize, usize) {
    let mut c0_a = [0u32; 256];
    let mut c0_b = [0u32; 256];
    let mut c1_a = [0u32; 256];
    let mut c1_b = [0u32; 256];

    let first = plane[0];
    c0_a[usize::from(first)] = 1;
    c1_a[usize::from(first)] = 1;

    let mut prev_b = first;
    let mut prev_d = first;
    let mut adj_eq0 = 0usize;
    let mut adj_eq1 = 0usize;

    let mut chunks = plane[1..].chunks_exact(4);
    for ch in &mut chunks {
        let b0 = ch[0];
        let b1 = ch[1];
        let b2 = ch[2];
        let b3 = ch[3];

        let d0 = b0.wrapping_sub(prev_b);
        let d1 = b1.wrapping_sub(b0);
        let d2 = b2.wrapping_sub(b1);
        let d3 = b3.wrapping_sub(b2);

        c0_a[usize::from(b0)] += 1;
        c0_b[usize::from(b1)] += 1;
        c0_a[usize::from(b2)] += 1;
        c0_b[usize::from(b3)] += 1;

        c1_a[usize::from(d0)] += 1;
        c1_b[usize::from(d1)] += 1;
        c1_a[usize::from(d2)] += 1;
        c1_b[usize::from(d3)] += 1;

        adj_eq0 += usize::from(b0 == prev_b)
            + usize::from(b1 == b0)
            + usize::from(b2 == b1)
            + usize::from(b3 == b2);
        adj_eq1 += usize::from(d0 == prev_d)
            + usize::from(d1 == d0)
            + usize::from(d2 == d1)
            + usize::from(d3 == d2);

        prev_b = b3;
        prev_d = d3;
    }

    for &b in chunks.remainder() {
        let d = b.wrapping_sub(prev_b);
        c0_a[usize::from(b)] += 1;
        c1_a[usize::from(d)] += 1;
        adj_eq0 += usize::from(b == prev_b);
        adj_eq1 += usize::from(d == prev_d);
        prev_b = b;
        prev_d = d;
    }

    for i in 0..256 {
        counts0[i] = u64::from(c0_a[i]) + u64::from(c0_b[i]);
        counts1[i] = u64::from(c1_a[i]) + u64::from(c1_b[i]);
    }
    (adj_eq0, adj_eq1)
}

fn select_bitplane_plans(
    scratch: &mut BitPlaneScratch,
    n_planes: usize,
    limit: usize,
) -> Option<(usize, BitPlanePlans)> {
    let mut plans: BitPlanePlans = [const { None }; 8];
    let mut total_bytes = 3usize;

    // Evaluate LSB-first so noisy LSB planes trigger early pruning against `limit` before MSBs.
    for (p_idx, plan_slot) in plans.iter_mut().enumerate().take(n_planes) {
        let plane = &scratch.planes[p_idx];
        let n = plane.len();

        let mut counts0 = [0u64; 256];
        let mut counts1 = [0u64; 256];
        let (adj_eq0, adj_eq1) = count_plane_hist_and_adj(plane, &mut counts0, &mut counts1);

        let d0 = plane[0];
        let (choice, best_len) = if n > 5 && counts0[usize::from(d0)] as usize == n {
            (BitPlaneChoice::Constant { flg: 0, val: d0 }, 6usize)
        } else if n > 5 && counts1[usize::from(d0)] as usize == n {
            (BitPlaneChoice::Constant { flg: 1, val: d0 }, 6usize)
        } else {
            let mut best_len = 1 + n;
            let mut best_choice = BitPlaneChoice::Raw;

            let (t0, h0_hdr, h0_body) = scratch
                .huff
                .build_and_estimate(&counts0, BitStuffFlavor::V3Plus)
                .expect("non-empty plane");
            let est0 = h0_hdr.saturating_add(h0_body);

            let (t1, h1_hdr, h1_body) = scratch
                .huff
                .build_and_estimate(&counts1, BitStuffFlavor::V3Plus)
                .expect("non-empty plane");
            let est1 = h1_hdr.saturating_add(h1_body);

            let max_body = best_len.saturating_sub(1);
            if est0 <= est1 && est0 < max_body {
                best_len = 1 + est0;
                best_choice = BitPlaneChoice::Huffman {
                    flg: 0,
                    table: t0,
                    body_bytes: h0_body,
                };
            } else if est1 < est0 && est1 < max_body {
                best_len = 1 + est1;
                best_choice = BitPlaneChoice::Huffman {
                    flg: 1,
                    table: t1,
                    body_bytes: h1_body,
                };
            }

            if n.saturating_sub(adj_eq0) < best_len.saturating_sub(1)
                && encode_packbits_rle_into(plane, best_len.saturating_sub(1), &mut scratch.rle)
            {
                best_len = 1 + scratch.rle.len();
                best_choice = BitPlaneChoice::Rle {
                    flg: 0,
                    data: core::mem::take(&mut scratch.rle),
                };
            }
            if n.saturating_sub(adj_eq1) < best_len.saturating_sub(1) {
                scratch.delta.clear();
                scratch.delta.reserve(n);
                let mut pb = 0u8;
                for &b in plane {
                    scratch.delta.push(b.wrapping_sub(pb));
                    pb = b;
                }
                if encode_packbits_rle_into(
                    &scratch.delta,
                    best_len.saturating_sub(1),
                    &mut scratch.rle,
                ) {
                    best_len = 1 + scratch.rle.len();
                    best_choice = BitPlaneChoice::Rle {
                        flg: 1,
                        data: core::mem::take(&mut scratch.rle),
                    };
                }
            }
            (best_choice, best_len)
        };

        total_bytes = total_bytes.saturating_add(6 + best_len);
        if total_bytes >= limit {
            return None;
        }
        *plan_slot = Some((choice, best_len));
    }

    Some((total_bytes, plans))
}

fn emit_bitplane_blob(
    planes: &[Vec<u8>],
    pred: u8,
    total_bytes: usize,
    mut plans: BitPlanePlans,
) -> Vec<u8> {
    let mut cand = Vec::with_capacity(total_bytes);
    cand.extend_from_slice(&[0x00, 0x03, pred]);
    for (p_idx, plane) in planes.iter().enumerate() {
        let (choice, best_len) = plans[p_idx].take().expect("all planes selected");
        let flg = match &choice {
            BitPlaneChoice::Constant { flg, .. }
            | BitPlaneChoice::Rle { flg, .. }
            | BitPlaneChoice::Huffman { flg, .. } => *flg,
            BitPlaneChoice::Raw => 0,
        };
        cand.push(p_idx as u8);
        cand.push(flg);
        cand.extend_from_slice(&(best_len as i32).to_le_bytes());
        match choice {
            BitPlaneChoice::Constant { val, .. } => {
                cand.extend_from_slice(&[0x01, val]);
                cand.extend_from_slice(&(plane.len() as u32).to_le_bytes());
            }
            BitPlaneChoice::Raw => {
                cand.push(0x02);
                cand.extend_from_slice(plane);
            }
            BitPlaneChoice::Rle { data, .. } => {
                cand.push(0x03);
                cand.extend_from_slice(&data);
            }
            BitPlaneChoice::Huffman {
                flg,
                table,
                body_bytes,
            } => {
                cand.push(0x00);
                encode_huffman_stream_into(
                    plane,
                    flg == 1,
                    &table,
                    body_bytes,
                    BitStuffFlavor::V3Plus,
                    &mut cand,
                );
            }
        }
    }
    cand
}

fn encode_packbits_rle_into(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    out.clear();
    let mut i = 0usize;
    let n = src.len();
    while i < n {
        if out.len() >= limit {
            return false;
        }
        let first = src[i];
        let mut run = 1usize;
        while i + run < n && run < 129 && src[i + run] == first {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | ((run - 2) as u8));
            out.push(first);
            i += run;
            continue;
        }
        let lit_start = i;
        i += 1;
        while i < n && (i - lit_start) < 128 {
            if i + 1 < n && src[i] == src[i + 1] {
                break;
            }
            i += 1;
        }
        let lit_len = i - lit_start;
        if out.len() + 1 + lit_len >= limit {
            return false;
        }
        out.push((lit_len - 1) as u8);
        out.extend_from_slice(&src[lit_start..i]);
    }
    out.len() < limit
}

fn decode_packbits_rle(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_len.min(64 * 1024));
    let mut pos = 0usize;
    while out.len() < expected_len {
        let &hdr = src
            .get(pos)
            .ok_or(LercError::Truncated("BitPlane PackBits RLE header missing"))?;
        pos += 1;
        if hdr & 0x80 == 0 {
            let count = usize::from(hdr) + 1;
            let end = pos + count;
            let lits = src
                .get(pos..end)
                .ok_or(LercError::Truncated("BitPlane RLE literals truncated"))?;
            if out.len() + count > expected_len {
                return Err(LercError::CorruptData("BitPlane RLE literal overflow"));
            }
            out.extend_from_slice(lits);
            pos = end;
        } else {
            let count = usize::from(hdr & 0x7f) + 2;
            let &val = src
                .get(pos)
                .ok_or(LercError::Truncated("BitPlane RLE run byte missing"))?;
            pos += 1;
            if out.len() + count > expected_len {
                return Err(LercError::CorruptData("BitPlane RLE run overflow"));
            }
            out.resize(out.len() + count, val);
        }
    }
    if pos != src.len() {
        return Err(LercError::CorruptData("BitPlane RLE trailing bytes"));
    }
    Ok(out)
}

/// Decode a LERC1 or LERC2 stream into `data_out` (without 4D `noData`).
#[allow(clippy::too_many_arguments)]
pub fn decode<T: LercSample>(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
) -> Result<()> {
    let total = prevalidate_decode_args(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        T::DATA_TYPE.byte_size(),
    )?;
    let _ = total;
    if n_bands == 1 {
        let mut uses_nd = [false; 1];
        let mut nd_vals = [0.0f64; 1];
        return decode_typed_dispatch(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            data_out,
            &mut uses_nd,
            &mut nd_vals,
            false,
        );
    }
    let _ = checked_alloc_bytes(n_bands, 8, DEFAULT_MAX_ALLOC_BYTES)?;
    let mut uses_nd = vec![false; n_bands];
    let mut nd_vals = vec![0.0; n_bands];
    decode_typed_dispatch(
        blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        &mut uses_nd,
        &mut nd_vals,
        false,
    )
}

/// Decode a LERC1 or LERC2 stream including 4D `noData` per band.
#[allow(clippy::too_many_arguments)]
pub fn decode_4d<T: LercSample>(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
) -> Result<()> {
    decode_typed_dispatch(
        blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        uses_no_data_out,
        no_data_vals_out,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn prevalidate_decode_args(
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&[u8]>,
    out_len: usize,
    elem_size: usize,
) -> Result<usize> {
    let total = checked_total_values(n_depth, n_cols, n_rows, n_bands)?;
    let _ = checked_alloc_bytes(total, elem_size, DEFAULT_MAX_ALLOC_BYTES)?;
    if n_masks != 0 && n_masks != 1 && n_masks != n_bands {
        return Err(LercError::WrongParam("n_masks must be 0, 1, or n_bands"));
    }
    if out_len != total {
        return Err(LercError::BufferTooSmall {
            needed: total,
            available: out_len,
        });
    }
    if n_masks > 0 {
        let m_out = valid_bytes_out.ok_or(LercError::WrongParam(
            "valid_bytes_out must be Some when n_masks > 0",
        ))?;
        if m_out.len() != (n_cols * n_rows) * n_masks {
            return Err(LercError::WrongParam("valid_bytes_out length mismatch"));
        }
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn decode_typed_dispatch<T: LercSample>(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    let _ = prevalidate_decode_args(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        T::DATA_TYPE.byte_size(),
    )?;
    if uses_no_data_out.len() != n_bands || no_data_vals_out.len() != n_bands {
        return Err(LercError::WrongParam(
            "uses_no_data_out and no_data_vals_out length must equal n_bands",
        ));
    }
    let valid_bytes_out = if n_masks == 0 { None } else { valid_bytes_out };

    decode_4d_dispatch(
        blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        T::sample_slice_mut(data_out),
        uses_no_data_out,
        no_data_vals_out,
        allow_4d,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_lerc1_to_slice(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    out_slice: SampleSliceMut<'_>,
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
) -> Result<()> {
    if n_depth != 1 || n_bands != 1 {
        return Err(LercError::WrongParam("LERC1 dimensions mismatch"));
    }
    uses_no_data_out.fill(false);
    no_data_vals_out.fill(0.0);
    let (hdr, vals, mask) =
        lerc1::decode_lerc1_checked(blob, DEFAULT_MAX_ALLOC_BYTES, Some((n_cols, n_rows)))?;
    let required_masks = usize::from(hdr.num_bytes_cnt > 0 || hdr.max_cnt_in_img == 0.0);
    if n_masks < required_masks {
        return Err(LercError::WrongParam(
            "masked LERC1 blob requires n_masks >= 1",
        ));
    }
    if n_masks > 0
        && let Some(m_out) = valid_bytes_out
    {
        m_out.copy_from_slice(&mask);
    }
    match out_slice {
        SampleSliceMut::I8(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = i8::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::U8(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = u8::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::I16(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = i16::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::U16(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = u16::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::I32(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = i32::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::U32(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = u32::from_lerc1_f32(v);
            }
        }
        SampleSliceMut::F32(s) => s.copy_from_slice(&vals),
        SampleSliceMut::F64(s) => {
            for (d, &v) in s.iter_mut().zip(vals.iter()) {
                *d = f64::from(v);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_cross_type_lerc2(
    blob: &[u8],
    src_dt: DataType,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    out_slice: SampleSliceMut<'_>,
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    macro_rules! cross_dec {
        ($dst_slice:expr) => {
            decode_lerc2_typed_impl::<_, true>(
                blob,
                src_dt,
                n_depth,
                n_cols,
                n_rows,
                n_bands,
                n_masks,
                valid_bytes_out,
                $dst_slice,
                uses_no_data_out,
                no_data_vals_out,
                allow_4d,
            )
        };
    }
    match (src_dt, out_slice) {
        (DataType::Char, SampleSliceMut::U8(s)) => cross_dec!(s),
        (DataType::Byte, SampleSliceMut::I8(s)) => cross_dec!(s),
        (DataType::Short, SampleSliceMut::U16(s)) => cross_dec!(s),
        (DataType::UShort, SampleSliceMut::I16(s)) => cross_dec!(s),
        (DataType::Int, SampleSliceMut::U32(s)) => cross_dec!(s),
        (DataType::UInt, SampleSliceMut::I32(s)) => cross_dec!(s),
        _ => Err(LercError::WrongParam(
            "output type T does not match LERC2 blob data_type",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_4d_dispatch(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    out_slice: SampleSliceMut<'_>,
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    let valid_bytes_out = if n_masks == 0 { None } else { valid_bytes_out };
    if blob.len() >= LERC1_MAGIC.len() && &blob[..10] == LERC1_MAGIC {
        return decode_lerc1_to_slice(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            out_slice,
            uses_no_data_out,
            no_data_vals_out,
        );
    }
    if blob.len() < LERC2_MAGIC.len() || &blob[..6] != LERC2_MAGIC {
        return Err(LercError::InvalidHeader("expected Lerc2 stream"));
    }
    let first = Lerc2Header::parse(blob, false)?;
    match (first.data_type, out_slice) {
        (DataType::Char, SampleSliceMut::I8(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::Byte, SampleSliceMut::U8(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::Short, SampleSliceMut::I16(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::UShort, SampleSliceMut::U16(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::Int, SampleSliceMut::I32(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::UInt, SampleSliceMut::U32(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::Float, SampleSliceMut::F32(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (DataType::Double, SampleSliceMut::F64(s)) => decode_lerc2_typed(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            s,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
        (dt, other) => decode_cross_type_lerc2(
            blob,
            dt,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            other,
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_lerc2_band(
    band_slice: &[u8],
    expected_dt: DataType,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    b: usize,
    prev_nvp: &mut usize,
    valid_bytes_out: Option<&mut [u8]>,
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<Lerc2Header> {
    let n_pixels = n_cols * n_rows;
    let hdr = Lerc2Header::parse(band_slice, true)?;
    if hdr.data_type != expected_dt {
        return Err(LercError::WrongParam(
            "output type T does not match LERC2 blob data_type",
        ));
    }
    if hdr.n_rows != n_rows || hdr.n_cols != n_cols || hdr.n_depth != n_depth {
        return Err(LercError::WrongParam("LERC2 band dimensions mismatch"));
    }
    if hdr.uses_no_data && !allow_4d {
        return Err(LercError::HasNoData);
    }
    if n_masks == 0 && hdr.num_valid_pixel < n_pixels {
        return Err(LercError::WrongParam(
            "masked LERC2 blob requires n_masks >= 1",
        ));
    }
    if n_bands > 1
        && n_masks == 1
        && b > 0
        && (hdr.num_bytes_mask > 0 || hdr.num_valid_pixel != *prev_nvp)
    {
        return Err(LercError::WrongParam(
            "LERC2 bands have distinct masks; n_masks must equal n_bands",
        ));
    }
    if b > 0
        && n_masks > 1
        && hdr.num_bytes_mask == 0
        && hdr.num_valid_pixel > 0
        && hdr.num_valid_pixel < n_pixels
        && hdr.num_valid_pixel != *prev_nvp
    {
        return Err(LercError::InvalidHeader(
            "shared-mask band num_valid_pixel disagrees with preceding band",
        ));
    }

    uses_no_data_out[b] = hdr.uses_no_data;
    no_data_vals_out[b] = if hdr.uses_no_data {
        hdr.no_data_val_orig
    } else {
        0.0
    };

    if n_masks > 0
        && let Some(m_out) = valid_bytes_out
    {
        if n_masks == 1 {
            if b == 0 {
                let dst_m = &mut m_out[..n_pixels];
                if hdr.num_bytes_mask > 0 {
                    let counted = rle_decompress_mask_into(
                        &band_slice[hdr.mask_offset..hdr.mask_offset + hdr.num_bytes_mask],
                        dst_m,
                    )?;
                    if counted != hdr.num_valid_pixel {
                        return Err(LercError::CorruptData(
                            "decoded mask valid count disagrees with LERC2 header",
                        ));
                    }
                } else if hdr.num_valid_pixel == 0 {
                    dst_m.fill(0);
                } else if hdr.num_valid_pixel == n_pixels {
                    dst_m.fill(1);
                } else {
                    return Err(LercError::InvalidHeader(
                        "band 0 has partial valid pixels with num_bytes_mask == 0",
                    ));
                }
            }
        } else {
            let (prev_bands, cur_and_after) = m_out.split_at_mut(b * n_pixels);
            let dst_m = &mut cur_and_after[..n_pixels];
            if hdr.num_bytes_mask > 0 {
                let counted = rle_decompress_mask_into(
                    &band_slice[hdr.mask_offset..hdr.mask_offset + hdr.num_bytes_mask],
                    dst_m,
                )?;
                if counted != hdr.num_valid_pixel {
                    return Err(LercError::CorruptData(
                        "decoded mask valid count disagrees with LERC2 header",
                    ));
                }
            } else if hdr.num_valid_pixel == 0 {
                dst_m.fill(0);
            } else if hdr.num_valid_pixel == n_pixels {
                dst_m.fill(1);
            } else if b > 0 && hdr.num_valid_pixel == *prev_nvp {
                let prev_start = (b - 1) * n_pixels;
                dst_m.copy_from_slice(&prev_bands[prev_start..prev_start + n_pixels]);
            } else {
                return Err(LercError::InvalidHeader(
                    "band has partial valid pixels with num_bytes_mask == 0",
                ));
            }
        }
    }
    *prev_nvp = hdr.num_valid_pixel;
    Ok(hdr)
}

#[allow(clippy::too_many_arguments)]
fn decode_lerc2_typed<T: LercSampleExt>(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    decode_lerc2_typed_impl::<T, false>(
        blob,
        T::DATA_TYPE,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        uses_no_data_out,
        no_data_vals_out,
        allow_4d,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_lerc2_typed_impl<T: LercSampleExt, const CROSS: bool>(
    blob: &[u8],
    expected_src_dt: DataType,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    let mut valid_bytes_out = if n_masks == 0 { None } else { valid_bytes_out };
    let n_pixels = n_cols * n_rows;
    let per_band_elems = n_pixels * n_depth;
    let mut off = 0usize;
    let mut prev_nvp = n_pixels;

    for b in 0..n_bands {
        if off >= blob.len() {
            return Err(LercError::Truncated(
                "LERC2 stream ended before expected band",
            ));
        }
        let band_slice = &blob[off..];
        let hdr = prepare_lerc2_band(
            band_slice,
            expected_src_dt,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            b,
            &mut prev_nvp,
            valid_bytes_out.as_deref_mut(),
            uses_no_data_out,
            no_data_vals_out,
            allow_4d,
        )?;
        let band_out = &mut data_out[b * per_band_elems..(b + 1) * per_band_elems];
        let mask_opt = if hdr.num_valid_pixel == n_pixels {
            None
        } else {
            valid_bytes_out.as_deref().map(|m_out| {
                if n_masks == 1 {
                    &m_out[..n_pixels]
                } else {
                    &m_out[b * n_pixels..(b + 1) * n_pixels]
                }
            })
        };
        decode_single_band_typed::<T, CROSS>(
            band_slice,
            &hdr,
            expected_src_dt,
            mask_opt,
            band_out,
        )?;
        off += hdr.blob_size;
    }

    Ok(())
}

/// Decode any LERC1 or LERC2 stream directly to `f64` (without 4D `noData`).
#[allow(clippy::too_many_arguments)]
pub fn decode_to_f64(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [f64],
) -> Result<()> {
    let _ = prevalidate_decode_args(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        core::mem::size_of::<f64>(),
    )?;
    if n_bands == 1 {
        let mut uses_nd = [false; 1];
        let mut nd_vals = [0.0f64; 1];
        return decode_to_f64_impl(
            blob,
            n_depth,
            n_cols,
            n_rows,
            n_bands,
            n_masks,
            valid_bytes_out,
            data_out,
            &mut uses_nd,
            &mut nd_vals,
            false,
        );
    }
    let _ = checked_alloc_bytes(n_bands, 8, DEFAULT_MAX_ALLOC_BYTES)?;
    let mut uses_nd = vec![false; n_bands];
    let mut nd_vals = vec![0.0; n_bands];
    decode_to_f64_impl(
        blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        &mut uses_nd,
        &mut nd_vals,
        false,
    )
}

/// Decode any LERC1 or LERC2 stream directly to `f64` with per-band 4D `noData`.
#[allow(clippy::too_many_arguments)]
pub fn decode_to_f64_4d(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [f64],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
) -> Result<()> {
    decode_to_f64_impl(
        blob,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        uses_no_data_out,
        no_data_vals_out,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_to_f64_impl(
    blob: &[u8],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [f64],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
    allow_4d: bool,
) -> Result<()> {
    let total = prevalidate_decode_args(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        core::mem::size_of::<f64>(),
    )?;
    if uses_no_data_out.len() != n_bands || no_data_vals_out.len() != n_bands {
        return Err(LercError::WrongParam(
            "uses_no_data_out/no_data_vals_out length mismatch",
        ));
    }

    let data_type = if blob.len() >= LERC1_MAGIC.len() && &blob[..10] == LERC1_MAGIC {
        DataType::Float
    } else if blob.len() >= LERC2_MAGIC.len() && &blob[..6] == LERC2_MAGIC {
        Lerc2Header::parse(blob, false)?.data_type
    } else {
        return Err(LercError::InvalidHeader(
            "unrecognized LERC magic (expected CntZImage or Lerc2)",
        ));
    };
    let mut mask_out = if n_masks == 0 { None } else { valid_bytes_out };
    macro_rules! dec_into_f64 {
        ($t:ty) => {{
            let mut tmp = vec![<$t>::zero(); total];
            decode_typed_dispatch(
                blob,
                n_depth,
                n_cols,
                n_rows,
                n_bands,
                n_masks,
                mask_out.take(),
                &mut tmp,
                uses_no_data_out,
                no_data_vals_out,
                allow_4d,
            )?;
            for (dst, &v) in data_out.iter_mut().zip(tmp.iter()) {
                *dst = v.to_f64();
            }
        }};
    }
    match data_type {
        DataType::Double => {
            decode_typed_dispatch(
                blob,
                n_depth,
                n_cols,
                n_rows,
                n_bands,
                n_masks,
                mask_out,
                data_out,
                uses_no_data_out,
                no_data_vals_out,
                allow_4d,
            )?;
        }
        DataType::Char => dec_into_f64!(i8),
        DataType::Byte => dec_into_f64!(u8),
        DataType::Short => dec_into_f64!(i16),
        DataType::UShort => dec_into_f64!(u16),
        DataType::Int => dec_into_f64!(i32),
        DataType::UInt => dec_into_f64!(u32),
        DataType::Float => dec_into_f64!(f32),
    }
    Ok(())
}

fn read_band_depth_ranges(
    band_slice: &[u8],
    hdr: &Lerc2Header,
    dt: DataType,
    src_dt: DataType,
    pos: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n_depth = hdr.n_depth;
    let dt_sz = dt.byte_size();
    let mut depth_mins = vec![hdr.z_min; n_depth];
    let mut depth_maxs = vec![hdr.z_max; n_depth];
    if hdr.version >= CodecVersion::Lerc2V4 {
        let depth_arr_bytes = n_depth
            .checked_mul(dt_sz)
            .ok_or(LercError::Overflow("depth min/max array"))?;
        let depth_pair_bytes = depth_arr_bytes
            .checked_mul(2)
            .ok_or(LercError::Overflow("depth min/max pair bytes"))?;
        let end_pos = pos
            .checked_add(depth_pair_bytes)
            .ok_or(LercError::Overflow("depth min/max end offset"))?;
        if end_pos > hdr.blob_size {
            return Err(LercError::Truncated("per-depth zMin/zMax truncated"));
        }
        let min_off = *pos;
        let max_off = min_off + depth_arr_bytes;
        for (d, slot) in depth_mins.iter_mut().enumerate() {
            *slot = sample_bytes_to_f64(dt, &band_slice[min_off + d * dt_sz..]);
        }
        for (d, slot) in depth_maxs.iter_mut().enumerate() {
            *slot = sample_bytes_to_f64(dt, &band_slice[max_off + d * dt_sz..]);
        }
        *pos = end_pos;

        if src_dt == dt {
            for d in 0..n_depth {
                let mn = depth_mins[d];
                let mx = depth_maxs[d];
                if mn.is_nan() || mx.is_nan() || mn > mx {
                    return Err(LercError::InvalidHeader(
                        "invalid per-depth zMin/zMax range",
                    ));
                }
            }
        } else {
            for d in 0..n_depth {
                let mn = sample_bytes_to_f64(src_dt, &band_slice[min_off + d * dt_sz..]);
                let mx = sample_bytes_to_f64(src_dt, &band_slice[max_off + d * dt_sz..]);
                if mn.is_nan() || mx.is_nan() || mn > mx {
                    return Err(LercError::InvalidHeader(
                        "invalid per-depth zMin/zMax range",
                    ));
                }
            }
        }
    }
    Ok((depth_mins, depth_maxs))
}

#[allow(clippy::too_many_arguments)]
fn decode_8bit_band<T: LercSampleExt, const CROSS: bool>(
    hdr: &Lerc2Header,
    src_dt: DataType,
    body: &[u8],
    mask: Option<&[u8]>,
    depth_mins: &[f64],
    depth_maxs: &[f64],
    band_out: &mut [T],
) -> Result<()> {
    let tiles_body = if same_f64(hdr.max_z_error, 0.5) {
        let &sub_mode = body
            .first()
            .ok_or(LercError::Truncated("LERC2 8-bit sub-mode missing"))?;
        let rest = &body[1..];
        match sub_mode {
            0 => rest,
            1 | 2 => {
                if sub_mode == 2 && hdr.version < CodecVersion::Lerc2V4 {
                    return Err(LercError::CorruptData(
                        "Huffman mode 2 invalid before LERC2 v4",
                    ));
                }
                let flavor = if hdr.version == CodecVersion::Lerc2V2 {
                    BitStuffFlavor::V2
                } else {
                    BitStuffFlavor::V3Plus
                };
                let signed_char = src_dt == DataType::Char;
                let _ = T::decode_huffman_8bit(
                    rest,
                    sub_mode,
                    hdr.n_cols,
                    hdr.n_rows,
                    hdr.n_depth,
                    mask,
                    flavor,
                    signed_char,
                    band_out,
                )?;
                return Ok(());
            }
            _ => return Err(LercError::CorruptData("invalid LERC2 8-bit sub-mode")),
        }
    } else {
        body
    };

    decode_tiles_typed::<T, CROSS>(
        hdr, src_dt, tiles_body, mask, depth_mins, depth_maxs, band_out,
    )
}

fn decode_single_band_typed<T: LercSampleExt, const CROSS: bool>(
    band_slice: &[u8],
    hdr: &Lerc2Header,
    src_dt: DataType,
    mask: Option<&[u8]>,
    band_out: &mut [T],
) -> Result<()> {
    let dt = T::DATA_TYPE;
    let dt_sz = src_dt.byte_size();
    let n_depth = hdr.n_depth;
    let n_cols = hdr.n_cols;
    let n_rows = hdr.n_rows;

    let n_pixels = n_cols * n_rows;
    if hdr.num_valid_pixel == 0 {
        band_out.fill(T::zero());
        return Ok(());
    }
    if hdr.num_valid_pixel < n_pixels {
        band_out.fill(T::zero());
    }

    let mut pos = hdr.mask_offset + hdr.num_bytes_mask;
    if !hdr.uses_no_data && same_f64(hdr.z_min, hdr.z_max) {
        let val = T::from_f64_mode(hdr.z_min, CROSS);
        if let Some(m) = mask {
            for (px, &mv) in m.iter().enumerate() {
                if mv != 0 {
                    band_out[px * n_depth..(px + 1) * n_depth].fill(val);
                }
            }
        } else {
            band_out.fill(val);
        }
        return Ok(());
    }

    let (depth_mins, depth_maxs) = read_band_depth_ranges(band_slice, hdr, dt, src_dt, &mut pos)?;
    if hdr.version >= CodecVersion::Lerc2V4
        && !hdr.uses_no_data
        && (0..n_depth).all(|d| same_f64(depth_mins[d], depth_maxs[d]))
    {
        let depth_const: Vec<T> = depth_mins
            .iter()
            .map(|&v| T::from_f64_mode(v, CROSS))
            .collect();
        if let Some(m) = mask {
            for (px, &mv) in m.iter().enumerate() {
                if mv != 0 {
                    band_out[px * n_depth..(px + 1) * n_depth].copy_from_slice(&depth_const);
                }
            }
        } else {
            for chunk in band_out.chunks_exact_mut(n_depth) {
                chunk.copy_from_slice(&depth_const);
            }
        }
        return Ok(());
    }

    let payload = &band_slice[pos..hdr.blob_size];
    let &mode = payload
        .first()
        .ok_or(LercError::Truncated("LERC2 payload mode byte missing"))?;
    let mut p = 1usize;

    match mode {
        1 => {
            let expected = hdr.num_valid_pixel * n_depth * dt_sz;
            if p + expected > payload.len() {
                return Err(LercError::Truncated("LERC2 raw data block truncated"));
            }
            if let Some(m) = mask {
                let chunk_bytes = n_depth * dt_sz;
                for (px, &mv) in m.iter().enumerate() {
                    if mv != 0 {
                        let out_off = px * n_depth;
                        let chunk = payload
                            .get(p..p + chunk_bytes)
                            .ok_or(LercError::Truncated("LERC2 raw data block truncated"))?;
                        T::read_raw_slice(chunk, &mut band_out[out_off..out_off + n_depth]);
                        p += chunk_bytes;
                    }
                }
            } else {
                T::read_raw_slice(&payload[p..p + expected], band_out);
            }
        }
        0 => decode_band_mode0::<T, CROSS>(
            hdr,
            src_dt,
            &payload[p..],
            mask,
            &depth_mins,
            &depth_maxs,
            band_out,
        )?,
        _ => return Err(LercError::CorruptData("unsupported LERC2 payload mode")),
    }

    if hdr.uses_no_data {
        let orig_val = T::from_f64_mode(hdr.no_data_val_orig, CROSS);
        let mapped_val = T::from_f64_mode(hdr.no_data_val, CROSS);
        let mapped_f = mapped_val.to_f64();
        let tol = effective_quant_scale(hdr) * 0.500_001;
        for px in 0..(n_cols * n_rows) {
            if mask.is_none_or(|m| m[px] != 0) {
                let base = px * n_depth;
                for slot in &mut band_out[base..base + n_depth] {
                    let vf = slot.to_f64();
                    if slot.exact_eq(mapped_val)
                        || (!mapped_f.is_nan()
                            && (vf - mapped_f).abs() <= tol
                            && (vf < hdr.z_min || vf > hdr.z_max))
                    {
                        *slot = orig_val;
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn read_depth_diff_int_raw<I: IntSample>(
    src: &[u8],
    diff_buf: &mut [i32],
    prev_buf: &[I],
    dst_slice: &mut [I],
    zmax_i: i64,
) {
    let n = dst_slice.len();
    i32::read_raw_slice(src, &mut diff_buf[..n]);
    for k in 0..n {
        let v = (prev_buf[k].to_i64() + i64::from(diff_buf[k])).min(zmax_i);
        dst_slice[k] = I::from_i64_c_trunc(v);
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_band_mode0<T: LercSampleExt, const CROSS: bool>(
    hdr: &Lerc2Header,
    src_dt: DataType,
    body: &[u8],
    mask: Option<&[u8]>,
    depth_mins: &[f64],
    depth_maxs: &[f64],
    band_out: &mut [T],
) -> Result<()> {
    let dt = T::DATA_TYPE;
    if dt == DataType::Char || dt == DataType::Byte {
        return decode_8bit_band::<T, CROSS>(
            hdr, src_dt, body, mask, depth_mins, depth_maxs, band_out,
        );
    }
    let is_bitplane = hdr.version >= CodecVersion::Lerc2V6
        && !hdr.is_int
        && hdr.max_z_error == 0.0
        && body.first() == Some(&0x03);
    if is_bitplane
        && T::try_decode_bitplane(&body[1..], hdr.n_cols, hdr.n_rows, hdr.n_depth, band_out)?
    {
        return Ok(());
    }
    decode_tiles_typed::<T, CROSS>(hdr, src_dt, body, mask, depth_mins, depth_maxs, band_out)
}

fn check_empty_block_headers(
    hdr: &Lerc2Header,
    src: &[u8],
    pos: &mut usize,
    c0: usize,
) -> Result<()> {
    for _ in 0..hdr.n_depth {
        let &flags = src
            .get(*pos)
            .ok_or(LercError::Truncated("LERC2 empty block header missing"))?;
        *pos += 1;
        let bits5_2 = (flags >> 2) & 0x0f;
        let mode = flags & 3;
        if hdr.version < CodecVersion::Lerc2V5 {
            let expected = ((c0 >> 3) & 0x0f) as u8;
            if bits5_2 != expected {
                return Err(LercError::CorruptData(
                    "LERC2 v2-v4 block column check nibble mismatch",
                ));
            }
        } else {
            let expected = ((c0 >> 3) & 0x0e) as u8;
            if (bits5_2 & 0x0e) != expected || (bits5_2 & 1) != 0 {
                return Err(LercError::CorruptData(
                    "LERC2 v5-v6 empty block column check bits mismatch",
                ));
            }
        }
        if mode != 2 {
            return Err(LercError::CorruptData(
                "LERC2 fully invalid block header mode != 2",
            ));
        }
    }
    Ok(())
}

#[inline]
fn parse_tile_block_header(
    hdr: &Lerc2Header,
    src: &[u8],
    pos: &mut usize,
    c0: usize,
    d: usize,
) -> Result<(u8, u8, bool)> {
    let &flags = src
        .get(*pos)
        .ok_or(LercError::Truncated("LERC2 block header byte missing"))?;
    *pos += 1;
    let otype = (flags >> 6) & 3;
    let bits5_2 = (flags >> 2) & 0x0f;
    let mode = flags & 3;
    let is_depth_diff = if hdr.version < CodecVersion::Lerc2V5 {
        let expected = ((c0 >> 3) & 0x0f) as u8;
        if bits5_2 != expected {
            return Err(LercError::CorruptData(
                "LERC2 v2-v4 block column check nibble mismatch",
            ));
        }
        false
    } else {
        let expected = ((c0 >> 3) & 0x0e) as u8;
        if (bits5_2 & 0x0e) != expected {
            return Err(LercError::CorruptData(
                "LERC2 v5-v6 block column check bits mismatch",
            ));
        }
        hdr.n_depth > 1 && d > 0 && (bits5_2 & 1) != 0
    };
    Ok((otype, mode, is_depth_diff))
}

fn alloc_tile_quants_and_diffs(
    use_stack: bool,
    is_v5_plus: bool,
    multi_depth: bool,
    max_blk_px: usize,
) -> (bool, Vec<u32>, Vec<i32>) {
    let need_depth_heap = !use_stack && is_v5_plus && multi_depth;
    let heap_quants = if use_stack {
        Vec::new()
    } else {
        vec![0u32; max_blk_px]
    };
    let heap_diffs = if need_depth_heap {
        vec![0i32; max_blk_px]
    } else {
        Vec::new()
    };
    (need_depth_heap, heap_quants, heap_diffs)
}

#[inline]
fn clamp_zmax(vf: f64, zmax: f64) -> f64 {
    if vf > zmax { zmax } else { vf }
}

#[inline]
fn zmax_to_i64(zmax: f64) -> i64 {
    if zmax > 9_007_199_254_740_992.0 {
        i64::MAX
    } else if zmax < -9_007_199_254_740_992.0 {
        i64::MIN
    } else {
        zmax.trunc() as i64
    }
}

#[inline]
fn can_use_int_fast(int_scale_i: Option<i64>, offset: f64, zmax: f64) -> bool {
    int_scale_i.is_some()
        && offset.is_finite()
        && offset.fract() == 0.0
        && offset.abs() <= 4_294_967_296.0
        && !zmax.is_nan()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_tile_quants_flat_int<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    hdr_b: u8,
    offset: f64,
    zmax: f64,
    scale_i: i64,
    dst: &mut [T],
) {
    let off_i = offset as i64;
    let max_i = zmax_to_i64(zmax);
    let nb = usize::from(hdr_b & 0x1f);
    let no_clamp = !CROSS
        && nb != 0
        && (hdr_b & 0x3f) != 32
        && off_i >= T::MIN_I64
        && off_i + ((1i64 << nb) - 1) * scale_i <= max_i.min(T::MAX_I64);
    if no_clamp {
        if scale_i == 1 {
            for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
                *slot = T::from_i64_unchecked_bounds(off_i + i64::from(q));
            }
        } else {
            for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
                *slot = T::from_i64_unchecked_bounds(off_i + i64::from(q) * scale_i);
            }
        }
    } else if scale_i == 1 {
        for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
            *slot = T::from_i64_mode((off_i + i64::from(q)).min(max_i), CROSS);
        }
    } else {
        for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
            *slot = T::from_i64_mode((off_i + i64::from(q) * scale_i).min(max_i), CROSS);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_tile_quants_flat_float<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    hdr_b: u8,
    offset: f64,
    scale: f64,
    depth_min: f64,
    zmax: f64,
    hdr: &Lerc2Header,
    dst: &mut [T],
) {
    if !hdr.uses_no_data {
        let nb = usize::from(hdr_b & 0x1f);
        let no_zmax_clamp = nb != 0
            && (hdr_b & 0x3f) != 32
            && offset.is_finite()
            && (offset + f64::from((1u32 << nb) - 1) * scale) <= zmax;
        if no_zmax_clamp {
            for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
                *slot = T::from_f64_mode(offset + f64::from(q) * scale, CROSS);
            }
        } else {
            for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
                *slot = T::from_f64_mode(clamp_zmax(offset + f64::from(q) * scale, zmax), CROSS);
            }
        }
        return;
    }

    let tol = scale * 0.500_001;
    for (slot, &q) in dst.iter_mut().zip(q_buf.iter()) {
        let vf = offset + f64::from(q) * scale;
        let is_nd = !hdr.no_data_val.is_nan()
            && (vf - hdr.no_data_val).abs() <= tol
            && (vf < depth_min || vf > zmax);
        let clamped = if is_nd { vf } else { clamp_zmax(vf, zmax) };
        *slot = T::from_f64_mode(clamped, CROSS);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_interior_1d_quants_int<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    hdr_b: u8,
    offset: f64,
    zmax: f64,
    scale_i: i64,
    band_out: &mut [T],
    r0: usize,
    c0: usize,
    n_cols: usize,
) {
    let off_i = offset as i64;
    let max_i = zmax_to_i64(zmax);
    let nb = usize::from(hdr_b & 0x1f);
    let no_clamp = !CROSS
        && nb != 0
        && (hdr_b & 0x3f) != 32
        && off_i >= T::MIN_I64
        && off_i + ((1i64 << nb) - 1) * scale_i <= max_i.min(T::MAX_I64);
    if no_clamp {
        for rr in 0..8 {
            let row_off = (r0 + rr) * n_cols + c0;
            let qs = &q_buf[rr * 8..(rr + 1) * 8];
            let dst = &mut band_out[row_off..row_off + 8];
            if scale_i == 1 {
                for cc in 0..8 {
                    dst[cc] = T::from_i64_unchecked_bounds(off_i + i64::from(qs[cc]));
                }
            } else {
                for cc in 0..8 {
                    dst[cc] = T::from_i64_unchecked_bounds(off_i + i64::from(qs[cc]) * scale_i);
                }
            }
        }
    } else {
        for rr in 0..8 {
            let row_off = (r0 + rr) * n_cols + c0;
            let qs = &q_buf[rr * 8..(rr + 1) * 8];
            let dst = &mut band_out[row_off..row_off + 8];
            for cc in 0..8 {
                let vi = (off_i + i64::from(qs[cc]) * scale_i).min(max_i);
                dst[cc] = T::from_i64_mode(vi, CROSS);
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_interior_1d_quants_float<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    hdr_b: u8,
    offset: f64,
    scale: f64,
    zmax: f64,
    band_out: &mut [T],
    r0: usize,
    c0: usize,
    n_cols: usize,
) {
    let nb = usize::from(hdr_b & 0x1f);
    let no_zmax_clamp = nb != 0
        && (hdr_b & 0x3f) != 32
        && offset.is_finite()
        && (offset + f64::from((1u32 << nb) - 1) * scale) <= zmax;
    if no_zmax_clamp {
        for rr in 0..8 {
            let row_off = (r0 + rr) * n_cols + c0;
            let qs = &q_buf[rr * 8..(rr + 1) * 8];
            let dst = &mut band_out[row_off..row_off + 8];
            for cc in 0..8 {
                dst[cc] = T::from_f64_mode(offset + f64::from(qs[cc]) * scale, CROSS);
            }
        }
    } else {
        for rr in 0..8 {
            let row_off = (r0 + rr) * n_cols + c0;
            let qs = &q_buf[rr * 8..(rr + 1) * 8];
            let dst = &mut band_out[row_off..row_off + 8];
            for cc in 0..8 {
                let vf = offset + f64::from(qs[cc]) * scale;
                dst[cc] = T::from_f64_mode(clamp_zmax(vf, zmax), CROSS);
            }
        }
    }
}

#[inline]
fn decode_depth_diff_raw<T: LercSampleExt, const CROSS: bool>(
    vals_dt: DataType,
    src: &[u8],
    diff_buf: &mut [i32],
    prev_buf: &[T],
    dst_slice: &mut [T],
    zmax: f64,
) {
    T::decode_depth_diff_raw_impl(vals_dt, src, diff_buf, prev_buf, dst_slice, zmax, CROSS);
}

#[inline]
fn decode_depth_diff_raw_int<T: LercSampleExt + IntSample>(
    vals_dt: DataType,
    src: &[u8],
    diff_buf: &mut [i32],
    prev_buf: &[T],
    dst_slice: &mut [T],
    zmax: f64,
    cross_wrap: bool,
) {
    if vals_dt == DataType::Int && zmax.is_finite() {
        read_depth_diff_int_raw(src, diff_buf, prev_buf, dst_slice, zmax_to_i64(zmax));
        return;
    }
    decode_depth_diff_raw_fallback(vals_dt, src, prev_buf, dst_slice, zmax, cross_wrap);
}

#[inline]
fn decode_depth_diff_raw_fallback<T: LercSampleExt>(
    vals_dt: DataType,
    src: &[u8],
    prev_buf: &[T],
    dst_slice: &mut [T],
    zmax: f64,
    cross_wrap: bool,
) {
    let sz = vals_dt.byte_size();
    for k in 0..dst_slice.len() {
        let df = sample_bytes_to_f64(vals_dt, &src[k * sz..]);
        dst_slice[k] = T::from_f64_mode(clamp_zmax(prev_buf[k].to_f64() + df, zmax), cross_wrap);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_depth_diff_quants<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    offset: f64,
    scale: f64,
    int_scale_i: Option<i64>,
    zmax: f64,
    prev_buf: &[T],
    dst: &mut [T],
) {
    if can_use_int_fast(int_scale_i, offset, zmax) {
        let scale_i = int_scale_i.expect("checked Some");
        let off_i = offset as i64;
        let max_i = zmax_to_i64(zmax);
        if scale_i == 1 {
            for ((slot, &prev), &q) in dst.iter_mut().zip(prev_buf.iter()).zip(q_buf.iter()) {
                let v = (prev.to_i64_sample() + off_i + i64::from(q)).min(max_i);
                *slot = T::from_i64_mode(v, CROSS);
            }
        } else {
            for ((slot, &prev), &q) in dst.iter_mut().zip(prev_buf.iter()).zip(q_buf.iter()) {
                let v = (prev.to_i64_sample() + off_i + i64::from(q) * scale_i).min(max_i);
                *slot = T::from_i64_mode(v, CROSS);
            }
        }
    } else {
        for ((slot, &prev), &q) in dst.iter_mut().zip(prev_buf.iter()).zip(q_buf.iter()) {
            let vf = clamp_zmax(prev.to_f64() + offset + f64::from(q) * scale, zmax);
            *slot = T::from_f64_mode(vf, CROSS);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_partial_scatter_int<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    offset: f64,
    zmax: f64,
    scale_i: i64,
    mask: Option<&[u8]>,
    band_out: &mut [T],
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    n_cols: usize,
) {
    let mut k = 0usize;
    let off_i = offset as i64;
    let max_i = zmax_to_i64(zmax);
    if let Some(m) = mask {
        for r in r0..r1 {
            let row_off = r * n_cols + c0;
            let cols_w = c1 - c0;
            let row_m = &m[row_off..row_off + cols_w];
            let row_out = &mut band_out[row_off..row_off + cols_w];
            for cc in 0..cols_w {
                if row_m[cc] != 0 {
                    let vi = (off_i + i64::from(q_buf[k]) * scale_i).min(max_i);
                    row_out[cc] = T::from_i64_mode(vi, CROSS);
                    k += 1;
                }
            }
        }
    } else {
        for r in r0..r1 {
            let row_off = r * n_cols + c0;
            let cols_w = c1 - c0;
            let row_out = &mut band_out[row_off..row_off + cols_w];
            for slot in row_out.iter_mut() {
                let vi = (off_i + i64::from(q_buf[k]) * scale_i).min(max_i);
                *slot = T::from_i64_mode(vi, CROSS);
                k += 1;
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_partial_scatter_float<T: LercSampleExt, const CROSS: bool>(
    q_buf: &[u32],
    offset: f64,
    scale: f64,
    zmax: f64,
    mask: Option<&[u8]>,
    band_out: &mut [T],
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    n_cols: usize,
) {
    let mut k = 0usize;
    if let Some(m) = mask {
        for r in r0..r1 {
            let row_off = r * n_cols + c0;
            let cols_w = c1 - c0;
            let row_m = &m[row_off..row_off + cols_w];
            let row_out = &mut band_out[row_off..row_off + cols_w];
            for cc in 0..cols_w {
                if row_m[cc] != 0 {
                    let vf = offset + f64::from(q_buf[k]) * scale;
                    row_out[cc] = T::from_f64_mode(clamp_zmax(vf, zmax), CROSS);
                    k += 1;
                }
            }
        }
    } else {
        for r in r0..r1 {
            let row_off = r * n_cols + c0;
            let cols_w = c1 - c0;
            let row_out = &mut band_out[row_off..row_off + cols_w];
            for slot in row_out.iter_mut() {
                let vf = offset + f64::from(q_buf[k]) * scale;
                *slot = T::from_f64_mode(clamp_zmax(vf, zmax), CROSS);
                k += 1;
            }
        }
    }
}

#[inline]
fn decode_depth_diff_const<T: LercSampleExt, const CROSS: bool>(
    prev_buf: &[T],
    offset: f64,
    int_scale_i: Option<i64>,
    zmax: f64,
    dst: &mut [T],
) {
    if can_use_int_fast(int_scale_i, offset, zmax) {
        let off_i = offset as i64;
        let max_i = zmax_to_i64(zmax);
        for (slot, &prev) in dst.iter_mut().zip(prev_buf.iter()) {
            let v = (prev.to_i64_sample() + off_i).min(max_i);
            *slot = T::from_i64_mode(v, CROSS);
        }
    } else {
        for (slot, &prev) in dst.iter_mut().zip(prev_buf.iter()) {
            *slot = T::from_f64_mode(clamp_zmax(prev.to_f64() + offset, zmax), CROSS);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_interior_nd<T: LercSampleExt, const D: usize, const CROSS: bool>(
    hdr: &Lerc2Header,
    src_dt: DataType,
    src: &[u8],
    pos: &mut usize,
    flavor: BitStuffFlavor,
    scale: f64,
    int_scale_i: Option<i64>,
    depth_mins: &[f64],
    depth_maxs: &[f64],
    q_buf: &mut [u32],
    diff_buf: &mut [i32],
    band_out: &mut [T],
    r0: usize,
    c0: usize,
    n_cols: usize,
) -> Result<()> {
    let mut tile = [[T::zero(); 64]; D];
    for d in 0..D {
        let (otype, mode, is_depth_diff) = parse_tile_block_header(hdr, src, pos, c0, d)?;
        let vals_dt = if is_depth_diff && src_dt.is_integer() {
            DataType::Int
        } else {
            src_dt
        };

        if mode == 2 {
            if is_depth_diff {
                let (before, cur_and_after) = tile.split_at_mut(d);
                cur_and_after[0] = before[d - 1];
            } else {
                tile[d] = [T::zero(); 64];
            }
        } else if mode == 3 {
            let offset = read_lerc2_offset(vals_dt, otype, src, pos)?;
            if is_depth_diff {
                let (before, cur_and_after) = tile.split_at_mut(d);
                decode_depth_diff_const::<T, CROSS>(
                    &before[d - 1],
                    offset,
                    int_scale_i,
                    depth_maxs[d],
                    &mut cur_and_after[0],
                );
            } else {
                tile[d].fill(T::from_f64_mode(offset, CROSS));
            }
        } else if mode == 0 {
            let need = 64 * vals_dt.byte_size();
            if src.len() - *pos < need {
                return Err(LercError::Truncated("LERC2 raw block truncated"));
            }
            let end = *pos + need;
            if is_depth_diff {
                let (before, cur_and_after) = tile.split_at_mut(d);
                decode_depth_diff_raw::<T, CROSS>(
                    vals_dt,
                    &src[*pos..end],
                    diff_buf,
                    &before[d - 1],
                    &mut cur_and_after[0],
                    depth_maxs[d],
                );
            } else {
                T::read_raw_slice(&src[*pos..end], &mut tile[d]);
            }
            *pos = end;
        } else {
            let offset = read_lerc2_offset(vals_dt, otype, src, pos)?;
            let hdr_b = src.get(*pos).copied().unwrap_or(0);
            let used = bitstuff_decode_into(&src[*pos..], flavor, &mut q_buf[..64])?;
            *pos += used;
            if is_depth_diff {
                let (before, cur_and_after) = tile.split_at_mut(d);
                decode_depth_diff_quants::<T, CROSS>(
                    &q_buf[..64],
                    offset,
                    scale,
                    int_scale_i,
                    depth_maxs[d],
                    &before[d - 1],
                    &mut cur_and_after[0],
                );
            } else if !hdr.uses_no_data && can_use_int_fast(int_scale_i, offset, depth_maxs[d]) {
                decode_tile_quants_flat_int::<T, CROSS>(
                    &q_buf[..64],
                    hdr_b,
                    offset,
                    depth_maxs[d],
                    int_scale_i.expect("checked Some"),
                    &mut tile[d],
                );
            } else {
                decode_tile_quants_flat_float::<T, CROSS>(
                    &q_buf[..64],
                    hdr_b,
                    offset,
                    scale,
                    depth_mins[d],
                    depth_maxs[d],
                    hdr,
                    &mut tile[d],
                );
            }
        }
    }

    for rr in 0..8 {
        let row_off = ((r0 + rr) * n_cols + c0) * D;
        let dst_row = &mut band_out[row_off..row_off + 8 * D];
        let k0 = rr * 8;
        for cc in 0..8 {
            for d in 0..D {
                dst_row[cc * D + d] = tile[d][k0 + cc];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_tiles_typed<T: LercSampleExt, const CROSS: bool>(
    hdr: &Lerc2Header,
    src_dt: DataType,
    src: &[u8],
    mask: Option<&[u8]>,
    depth_mins: &[f64],
    depth_maxs: &[f64],
    band_out: &mut [T],
) -> Result<()> {
    let dt_sz = src_dt.byte_size();
    let mbs = hdr.micro_block_size;
    let n_rows = hdr.n_rows;
    let n_cols = hdr.n_cols;
    let n_depth = hdr.n_depth;
    let nb_v = n_rows.div_ceil(mbs);
    let nb_h = n_cols.div_ceil(mbs);
    let flavor = if hdr.version == CodecVersion::Lerc2V2 {
        BitStuffFlavor::V2
    } else {
        BitStuffFlavor::V3Plus
    };
    let scale = effective_quant_scale(hdr);
    let mut pos = 0usize;

    let max_blk_px = mbs.min(n_rows) * mbs.min(n_cols);
    debug_assert!(max_blk_px.saturating_mul(dt_sz) <= DEFAULT_MAX_ALLOC_BYTES);

    let use_stack = max_blk_px <= 64;
    let mut stack_blk = [T::zero(); 64];
    let mut stack_prev = [T::zero(); 64];
    let mut stack_quants = [0u32; 64];
    let mut stack_diffs = [0i32; 64];

    let (need_depth_heap, mut heap_quants, mut heap_diffs) = alloc_tile_quants_and_diffs(
        use_stack,
        hdr.version >= CodecVersion::Lerc2V5,
        n_depth > 1,
        max_blk_px,
    );
    let mut heap_blk = if use_stack {
        Vec::new()
    } else {
        vec![T::zero(); max_blk_px]
    };
    let mut heap_prev = if need_depth_heap {
        vec![T::zero(); max_blk_px]
    } else {
        Vec::new()
    };

    let int_scale_i: Option<i64> = if !T::IS_FLOAT
        && !hdr.uses_no_data
        && scale >= 1.0
        && scale.fract() == 0.0
        && scale <= 1_048_576.0
    {
        Some(scale as i64)
    } else {
        None
    };

    for bi in 0..nb_v {
        let r0 = bi * mbs;
        let r1 = (r0 + mbs).min(n_rows);
        for bj in 0..nb_h {
            let c0 = bj * mbs;
            let c1 = (c0 + mbs).min(n_cols);

            let blk_buf: &mut [T] = if use_stack {
                &mut stack_blk
            } else {
                &mut heap_blk
            };
            let prev_buf: &mut [T] = if use_stack {
                &mut stack_prev
            } else {
                &mut heap_prev
            };
            let q_buf: &mut [u32] = if use_stack {
                &mut stack_quants
            } else {
                &mut heap_quants
            };
            let diff_buf: &mut [i32] = if use_stack {
                &mut stack_diffs
            } else {
                &mut heap_diffs
            };

            let n_blk_valid = if let Some(m) = mask {
                let mut cnt = 0usize;
                for r in r0..r1 {
                    for &mv in &m[r * n_cols + c0..r * n_cols + c1] {
                        if mv != 0 {
                            cnt += 1;
                        }
                    }
                }
                cnt
            } else {
                (r1 - r0) * (c1 - c0)
            };

            if n_blk_valid == 0 {
                check_empty_block_headers(hdr, src, &mut pos, c0)?;
                continue;
            }

            let interior_8x8 =
                n_blk_valid == 64 && !hdr.uses_no_data && mbs == 8 && r1 - r0 == 8 && c1 - c0 == 8;

            if interior_8x8 && (2..=4).contains(&n_depth) {
                match n_depth {
                    2 => decode_interior_nd::<T, 2, CROSS>(
                        hdr,
                        src_dt,
                        src,
                        &mut pos,
                        flavor,
                        scale,
                        int_scale_i,
                        depth_mins,
                        depth_maxs,
                        &mut q_buf[..64],
                        &mut diff_buf[..64],
                        band_out,
                        r0,
                        c0,
                        n_cols,
                    )?,
                    3 => decode_interior_nd::<T, 3, CROSS>(
                        hdr,
                        src_dt,
                        src,
                        &mut pos,
                        flavor,
                        scale,
                        int_scale_i,
                        depth_mins,
                        depth_maxs,
                        &mut q_buf[..64],
                        &mut diff_buf[..64],
                        band_out,
                        r0,
                        c0,
                        n_cols,
                    )?,
                    _ => decode_interior_nd::<T, 4, CROSS>(
                        hdr,
                        src_dt,
                        src,
                        &mut pos,
                        flavor,
                        scale,
                        int_scale_i,
                        depth_mins,
                        depth_maxs,
                        &mut q_buf[..64],
                        &mut diff_buf[..64],
                        band_out,
                        r0,
                        c0,
                        n_cols,
                    )?,
                }
                continue;
            }

            let interior_1d = interior_8x8 && n_depth == 1;

            for d in 0..n_depth {
                let (otype, mode, is_depth_diff) =
                    parse_tile_block_header(hdr, src, &mut pos, c0, d)?;

                let vals_dt = if is_depth_diff && src_dt.is_integer() {
                    DataType::Int
                } else {
                    src_dt
                };
                let zmax = if n_depth == 1 {
                    hdr.z_max
                } else {
                    depth_maxs[d]
                };
                let depth_min = if n_depth == 1 {
                    hdr.z_min
                } else {
                    depth_mins[d]
                };

                // Fast all-valid 8x8 single-depth interior block decode directly into band_out.
                if interior_1d && !is_depth_diff {
                    match mode {
                        2 => {
                            let z = T::zero();
                            for rr in 0..8 {
                                let row_off = (r0 + rr) * n_cols + c0;
                                band_out[row_off..row_off + 8].fill(z);
                            }
                        }
                        3 => {
                            let offset = read_lerc2_offset(vals_dt, otype, src, &mut pos)?;
                            let v = T::from_f64_mode(offset, CROSS);
                            for rr in 0..8 {
                                let row_off = (r0 + rr) * n_cols + c0;
                                band_out[row_off..row_off + 8].fill(v);
                            }
                        }
                        0 => {
                            let need = 64 * dt_sz;
                            if src.len() - pos < need {
                                return Err(LercError::Truncated("LERC2 raw block truncated"));
                            }
                            let end = pos + need;
                            let mut p = pos;
                            let row_bytes = 8 * dt_sz;
                            for rr in 0..8 {
                                let row_off = (r0 + rr) * n_cols + c0;
                                let row_dst = &mut band_out[row_off..row_off + 8];
                                T::read_raw_slice(&src[p..p + row_bytes], row_dst);
                                p += row_bytes;
                            }
                            pos = end;
                        }
                        _ => {
                            let offset = read_lerc2_offset(vals_dt, otype, src, &mut pos)?;
                            let hdr_b = src.get(pos).copied().unwrap_or(0);
                            let used = bitstuff_decode_into(&src[pos..], flavor, &mut q_buf[..64])?;
                            pos += used;
                            if can_use_int_fast(int_scale_i, offset, zmax) {
                                decode_interior_1d_quants_int::<T, CROSS>(
                                    &q_buf[..64],
                                    hdr_b,
                                    offset,
                                    zmax,
                                    int_scale_i.expect("checked Some"),
                                    band_out,
                                    r0,
                                    c0,
                                    n_cols,
                                );
                            } else {
                                decode_interior_1d_quants_float::<T, CROSS>(
                                    &q_buf[..64],
                                    hdr_b,
                                    offset,
                                    scale,
                                    zmax,
                                    band_out,
                                    r0,
                                    c0,
                                    n_cols,
                                );
                            }
                        }
                    }
                    continue;
                }

                // Fast fused decode + scatter for single-depth partial/edge bit-stuffed blocks.
                if mode == 1 && n_depth == 1 && !is_depth_diff && !hdr.uses_no_data {
                    let offset = read_lerc2_offset(vals_dt, otype, src, &mut pos)?;
                    let used =
                        bitstuff_decode_into(&src[pos..], flavor, &mut q_buf[..n_blk_valid])?;
                    pos += used;
                    if can_use_int_fast(int_scale_i, offset, zmax) {
                        decode_partial_scatter_int::<T, CROSS>(
                            &q_buf[..n_blk_valid],
                            offset,
                            zmax,
                            int_scale_i.expect("checked Some"),
                            mask,
                            band_out,
                            r0,
                            r1,
                            c0,
                            c1,
                            n_cols,
                        );
                    } else {
                        decode_partial_scatter_float::<T, CROSS>(
                            &q_buf[..n_blk_valid],
                            offset,
                            scale,
                            zmax,
                            mask,
                            band_out,
                            r0,
                            r1,
                            c0,
                            c1,
                            n_cols,
                        );
                    }
                    continue;
                }

                let dst_slice = &mut blk_buf[..n_blk_valid];
                if mode == 2 {
                    if is_depth_diff {
                        dst_slice.copy_from_slice(&prev_buf[..n_blk_valid]);
                    } else {
                        dst_slice.fill(T::zero());
                    }
                } else if mode == 3 {
                    let offset = read_lerc2_offset(vals_dt, otype, src, &mut pos)?;
                    if is_depth_diff {
                        decode_depth_diff_const::<T, CROSS>(
                            &prev_buf[..n_blk_valid],
                            offset,
                            int_scale_i,
                            zmax,
                            dst_slice,
                        );
                    } else {
                        dst_slice.fill(T::from_f64_mode(offset, CROSS));
                    }
                } else if mode == 0 {
                    let sz = vals_dt.byte_size();
                    let need = n_blk_valid * sz;
                    if src.len() - pos < need {
                        return Err(LercError::Truncated("LERC2 raw block truncated"));
                    }
                    let end = pos + need;
                    if is_depth_diff {
                        decode_depth_diff_raw::<T, CROSS>(
                            vals_dt,
                            &src[pos..end],
                            diff_buf,
                            &prev_buf[..n_blk_valid],
                            dst_slice,
                            zmax,
                        );
                    } else {
                        T::read_raw_slice(&src[pos..end], dst_slice);
                    }
                    pos = end;
                } else {
                    let offset = read_lerc2_offset(vals_dt, otype, src, &mut pos)?;
                    let hdr_b = src.get(pos).copied().unwrap_or(0);
                    let used =
                        bitstuff_decode_into(&src[pos..], flavor, &mut q_buf[..n_blk_valid])?;
                    pos += used;
                    if is_depth_diff {
                        decode_depth_diff_quants::<T, CROSS>(
                            &q_buf[..n_blk_valid],
                            offset,
                            scale,
                            int_scale_i,
                            zmax,
                            &prev_buf[..n_blk_valid],
                            dst_slice,
                        );
                    } else if !hdr.uses_no_data && can_use_int_fast(int_scale_i, offset, zmax) {
                        decode_tile_quants_flat_int::<T, CROSS>(
                            &q_buf[..n_blk_valid],
                            hdr_b,
                            offset,
                            zmax,
                            int_scale_i.expect("checked Some"),
                            dst_slice,
                        );
                    } else {
                        decode_tile_quants_flat_float::<T, CROSS>(
                            &q_buf[..n_blk_valid],
                            hdr_b,
                            offset,
                            scale,
                            depth_min,
                            zmax,
                            hdr,
                            dst_slice,
                        );
                    }
                }

                let mut k = 0usize;
                if let Some(m) = mask {
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let px = r * n_cols + c;
                            if m[px] != 0 {
                                band_out[px * n_depth + d] = dst_slice[k];
                                k += 1;
                            }
                        }
                    }
                } else {
                    for r in r0..r1 {
                        for c in c0..c1 {
                            let px = r * n_cols + c;
                            band_out[px * n_depth + d] = dst_slice[k];
                            k += 1;
                        }
                    }
                }

                if hdr.version >= CodecVersion::Lerc2V5 && n_depth > 1 && d + 1 < n_depth {
                    prev_buf[..n_blk_valid].copy_from_slice(dst_slice);
                }
            }
        }
    }

    Ok(())
}

fn decode_bitplane_planes(dt_sz: usize, total: usize, src: &[u8]) -> Result<(u8, Vec<Vec<u8>>)> {
    let &pred = src.first().ok_or(LercError::Truncated(
        "LERC2 BitPlane prediction mode missing",
    ))?;
    if pred > 2 {
        return Err(LercError::CorruptData("invalid LERC2 BitPlane pred mode"));
    }
    let mut planes = Vec::with_capacity(dt_sz);
    let mut pos = 1usize;

    for expected_idx in 0..dt_sz {
        if pos + 6 > src.len() {
            return Err(LercError::Truncated(
                "LERC2 BitPlane plane header truncated",
            ));
        }
        let plane_idx = usize::from(src[pos]);
        if plane_idx != expected_idx {
            return Err(LercError::CorruptData(
                "LERC2 BitPlane plane index mismatch",
            ));
        }
        let flg = src[pos + 1];
        if flg > 5 {
            return Err(LercError::CorruptData("unsupported BitPlane plane flag"));
        }
        let n_bytes_i32 =
            i32::from_le_bytes([src[pos + 2], src[pos + 3], src[pos + 4], src[pos + 5]]);
        if n_bytes_i32 <= 0 {
            return Err(LercError::CorruptData("LERC2 BitPlane plane nBytes <= 0"));
        }
        let n_bytes = n_bytes_i32 as usize;
        pos += 6;
        let end = pos
            .checked_add(n_bytes)
            .ok_or(LercError::Overflow("LERC2 BitPlane plane end offset"))?;
        let p_src = src.get(pos..end).ok_or(LercError::Truncated(
            "LERC2 BitPlane plane payload truncated",
        ))?;
        pos = end;

        let cm = p_src[0];
        let p_body = &p_src[1..];
        let mut plane = match cm {
            0 => {
                let (bytes, _) = decode_huffman_raw(p_body, total, BitStuffFlavor::V3Plus)?;
                bytes
            }
            1 => {
                if p_body.len() != 5 {
                    return Err(LercError::CorruptData("BitPlane const plane length != 6"));
                }
                let val = p_body[0];
                let count =
                    u32::from_le_bytes([p_body[1], p_body[2], p_body[3], p_body[4]]) as usize;
                if count != total {
                    return Err(LercError::CorruptData(
                        "BitPlane const plane count mismatch",
                    ));
                }
                vec![val; total]
            }
            2 => {
                if p_body.len() != total {
                    return Err(LercError::CorruptData("BitPlane raw plane length mismatch"));
                }
                p_body.to_vec()
            }
            3 => decode_packbits_rle(p_body, total)?,
            _ => return Err(LercError::CorruptData("unsupported BitPlane plane mode")),
        };

        // Esri v6 BitPlane byte-delta flags `0..=5`: `flg` iterated prefix sums.
        for k in (1..=usize::from(flg)).rev() {
            if k < plane.len() {
                let mut acc = plane[k - 1];
                for byte in &mut plane[k..] {
                    acc = acc.wrapping_add(*byte);
                    *byte = acc;
                }
            }
        }
        planes.push(plane);
    }

    Ok((pred, planes))
}

fn decode_bitplane_f32_into(
    src: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    out: &mut [f32],
) -> Result<()> {
    let total = n_cols * n_rows * n_depth;
    let (pred, planes) = decode_bitplane_planes(4, total, src)?;
    let (rows, cols) = bitplane_grid_dims(n_cols, n_rows, n_depth);
    let p0 = &planes[0][..total];
    let p1 = &planes[1][..total];
    let p2 = &planes[2][..total];
    let p3 = &planes[3][..total];

    if pred == 0 {
        for (((dst, &b0), &b1), (&b2, &b3)) in out[..total]
            .iter_mut()
            .zip(p0.iter())
            .zip(p1.iter())
            .zip(p2.iter().zip(p3.iter()))
        {
            let enc_u = u32::from_le_bytes([b0, b1, b2, b3]);
            *dst = f32::from_bits(inv_rot_top9_f32(enc_u));
        }
        return Ok(());
    }

    let mut prev_row = vec![0u32; cols];
    for r in 0..rows {
        let row_off = r * cols;
        let r0 = &p0[row_off..row_off + cols];
        let r1 = &p1[row_off..row_off + cols];
        let r2 = &p2[row_off..row_off + cols];
        let r3 = &p3[row_off..row_off + cols];
        let dst_row = &mut out[row_off..row_off + cols];
        let mut left = 0u32;
        let mut above_left = 0u32;
        for (c, (above_slot, dst)) in prev_row.iter_mut().zip(dst_row.iter_mut()).enumerate() {
            let enc_u = u32::from_le_bytes([r0[c], r1[c], r2[c], r3[c]]);
            let above = *above_slot;
            let raw_u = if pred == 1 {
                if c == 0 {
                    enc_u
                } else {
                    bp_add_f32(left, enc_u)
                }
            } else {
                let ref_u = if r == 0 && c == 0 {
                    0
                } else if r == 0 {
                    left
                } else if c == 0 {
                    above
                } else {
                    bp_add_f32(left, bp_sub_f32(above, above_left))
                };
                bp_add_f32(ref_u, enc_u)
            };
            above_left = above;
            *above_slot = raw_u;
            left = raw_u;
            *dst = f32::from_bits(inv_rot_top9_f32(raw_u));
        }
    }
    Ok(())
}

fn decode_bitplane_f64_into(
    src: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    out: &mut [f64],
) -> Result<()> {
    let total = n_cols * n_rows * n_depth;
    let (pred, planes) = decode_bitplane_planes(8, total, src)?;
    let (rows, cols) = bitplane_grid_dims(n_cols, n_rows, n_depth);
    let mut prev_row = vec![0u64; cols];

    for r in 0..rows {
        let row_off = r * cols;
        let mut left = 0u64;
        let mut above_left = 0u64;
        for (c, above_slot) in prev_row.iter_mut().enumerate() {
            let idx = row_off + c;
            let enc_u = u64::from_le_bytes([
                planes[0][idx],
                planes[1][idx],
                planes[2][idx],
                planes[3][idx],
                planes[4][idx],
                planes[5][idx],
                planes[6][idx],
                planes[7][idx],
            ]);
            let above = *above_slot;
            let raw_u = match pred {
                0 => enc_u,
                1 => {
                    if c == 0 {
                        enc_u
                    } else {
                        bp_add_f64(left, enc_u)
                    }
                }
                _ => {
                    let ref_u = if r == 0 && c == 0 {
                        0
                    } else if r == 0 {
                        left
                    } else if c == 0 {
                        above
                    } else {
                        bp_add_f64(left, bp_sub_f64(above, above_left))
                    };
                    bp_add_f64(ref_u, enc_u)
                }
            };
            above_left = above;
            *above_slot = raw_u;
            left = raw_u;
            out[idx] = f64::from_bits(raw_u);
        }
    }
    Ok(())
}

#[cfg(test)]
mod lerc2_cov_tests {
    use super::*;

    #[test]
    fn default_trait_fallbacks_and_wrapping_smoke() {
        assert_eq!(f32::from_f64_wrapping(1.5).to_bits(), 1.5f32.to_bits());
        assert_eq!(f64::from_f64_wrapping(2.5).to_bits(), 2.5f64.to_bits());
        assert_eq!(f32::to_i64_sample(1.0), 0);
        assert_eq!(f32::from_i64_mode(1, true).to_bits(), 0.0f32.to_bits());
        assert_eq!(
            f32::from_i64_unchecked_bounds(1).to_bits(),
            0.0f32.to_bits()
        );
        assert!(f32::try_quantize_le_1(&[1.0], &mut [0], 0.0).is_none());
        assert!(f32::try_compute_depth_diff(&[1.0], &[1.0], &mut [0]).is_none());
        assert!(!f32::try_fast_int_nd_minmax(
            &[0.0],
            2,
            &mut [0.0; 2],
            &mut [0.0; 2],
            &mut 0.0,
            &mut 0.0,
        ));
        let mut dd_f32 = [0.0f32; 1];
        f32::decode_depth_diff_raw_impl(
            DataType::Byte,
            &[2u8],
            &mut [0],
            &[1.0],
            &mut dd_f32,
            10.0,
            false,
        );
        assert_eq!(dd_f32[0].to_bits(), 3.0f32.to_bits());
        assert!(
            !f32::decode_huffman_8bit(
                &[],
                1,
                1,
                1,
                1,
                None,
                BitStuffFlavor::V3Plus,
                false,
                &mut [0.0],
            )
            .unwrap()
        );
        assert!(!u8::try_decode_bitplane(&[], 1, 1, 1, &mut [0u8]).unwrap());
        assert!(Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc1, &mut [0u8; 4]).is_err());
        assert_eq!(f64_trunc_c_i32(1e30), i32::MIN);
        assert_eq!(f64_trunc_c_u32(1e30), 0);

        let mut tmp_out = Vec::new();
        assert!(!encode_one_block_budget(
            &[1000i32; 4],
            1000.0,
            1000.0,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 4],
            Some(2),
            &mut tmp_out,
        ));
        assert!(!encode_one_block_budget(
            &[1.0f64, 1.4],
            1.0,
            1.4,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 2],
            Some(2),
            &mut tmp_out,
        ));
        let max_qf_edge = f64::from(1u32 << 31) - 0.4;
        assert!(encode_one_block_budget(
            &[0.0f64, max_qf_edge],
            0.0,
            max_qf_edge,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 2],
            None,
            &mut tmp_out,
        ));
        assert!(!encode_one_block_budget(
            &[0i32, 100_000, 200_000, 300_000],
            0.0,
            300_000.0,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 4],
            Some(4),
            &mut tmp_out,
        ));
        let mut wide_u32 = [0u16; 256];
        wide_u32[0] = 1;
        assert!(encode_one_block_budget(
            &wide_u32,
            0.0,
            1.0,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 256],
            None,
            &mut tmp_out,
        ));
        let h4 = Lerc2Header {
            version: CodecVersion::Lerc2V6,
            checksum: 0,
            n_rows: 8,
            n_cols: 8,
            n_depth: 1,
            num_valid_pixel: 64,
            micro_block_size: 4,
            blob_size: 0,
            data_type: DataType::Byte,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: false,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 0.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: 0,
        };
        assert!(can_8bit_tiles_beat_huffman(
            &[0u8; 64], None, 8, 8, 1, &h4, 1
        ));
        assert!(!encode_one_block_budget(
            &[0i32; 4],
            0.0,
            0.0,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 4],
            Some(1),
            &mut tmp_out,
        ));
        assert!(encode_one_block_budget(
            &[1i8, 1],
            1.0,
            1.4,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 2],
            Some(10),
            &mut tmp_out,
        ));
        assert!(!encode_one_block_budget(
            &[1i8, 1],
            1.0,
            1.4,
            0,
            1.0,
            BitStuffFlavor::V3Plus,
            &mut [0; 2],
            Some(2),
            &mut tmp_out,
        ));
        fill_bitplane_f32_chunk(&mut [], &mut [], &[], 0, 0, 0, 0);
        fill_bitplane_f64_chunk(&mut [], &mut [], &[], 0, 0, 0, 0);
        let mut dd_u8 = [0u8; 4];
        decode_depth_diff_raw::<u8, false>(
            DataType::Byte,
            &[2u8; 4],
            &mut [0; 4],
            &[10u8; 4],
            &mut dd_u8,
            255.0,
        );
        assert_eq!(dd_u8, [12u8; 4]);
        assert!(compute_depth_diff_checked(&[u32::MAX], &[0u32], &mut [0i32; 1]).is_none());
    }
}
