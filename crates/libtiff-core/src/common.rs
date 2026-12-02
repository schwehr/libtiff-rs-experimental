// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Shared foundation types for `libtiff-core` (`ByteOrder`, `HeaderKind`,
//! `TiffDataType`, `TiffError`, `OpenOptions`, `AllocTracker`, `TiffIo`, and
//! core raster/codec enums).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// File byte order (`II` = little-endian, `MM` = big-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    /// Intel byte order (`0x4949`, `"II"`).
    Little,
    /// Motorola byte order (`0x4D4D`, `"MM"`).
    Big,
}

impl ByteOrder {
    /// Returns the native CPU byte order of the host platform.
    #[cfg(target_endian = "little")]
    #[must_use]
    pub const fn native() -> Self {
        Self::Little
    }

    /// Returns the native CPU byte order of the host platform.
    #[cfg(target_endian = "big")]
    #[must_use]
    pub const fn native() -> Self {
        Self::Big
    }

    /// Returns the 2-byte TIFF magic sequence (`[b'I', b'I']` or `[b'M', b'M']`).
    #[must_use]
    pub const fn magic_bytes(self) -> [u8; 2] {
        match self {
            Self::Little => [b'I', b'I'],
            Self::Big => [b'M', b'M'],
        }
    }

    /// Parses the 2-byte TIFF magic sequence into a [`ByteOrder`].
    pub fn from_magic_bytes(bytes: [u8; 2]) -> Result<Self> {
        match bytes {
            [b'I', b'I'] => Ok(Self::Little),
            [b'M', b'M'] => Ok(Self::Big),
            _ => Err(TiffError::InvalidMagic(u16::from_be_bytes(bytes))),
        }
    }

    /// Reads an unsigned 16-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    /// Reads an unsigned 32-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    /// Reads an unsigned 64-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_u64(self, bytes: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(bytes),
            Self::Big => u64::from_be_bytes(bytes),
        }
    }

    /// Reads a signed 16-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_i16(self, bytes: [u8; 2]) -> i16 {
        self.read_u16(bytes).cast_signed()
    }

    /// Reads a signed 32-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_i32(self, bytes: [u8; 4]) -> i32 {
        self.read_u32(bytes).cast_signed()
    }

    /// Reads a signed 64-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_i64(self, bytes: [u8; 8]) -> i64 {
        self.read_u64(bytes).cast_signed()
    }

    /// Reads an IEEE 754 `f32` according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_f32(self, bytes: [u8; 4]) -> f32 {
        f32::from_bits(self.read_u32(bytes))
    }

    /// Reads an IEEE 754 `f64` according to this byte order.
    #[must_use]
    #[inline]
    pub const fn read_f64(self, bytes: [u8; 8]) -> f64 {
        f64::from_bits(self.read_u64(bytes))
    }

    /// Writes an unsigned 16-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn write_u16(self, v: u16) -> [u8; 2] {
        match self {
            Self::Little => v.to_le_bytes(),
            Self::Big => v.to_be_bytes(),
        }
    }

    /// Writes an unsigned 32-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn write_u32(self, v: u32) -> [u8; 4] {
        match self {
            Self::Little => v.to_le_bytes(),
            Self::Big => v.to_be_bytes(),
        }
    }

    /// Writes an unsigned 64-bit integer according to this byte order.
    #[must_use]
    #[inline]
    pub const fn write_u64(self, v: u64) -> [u8; 8] {
        match self {
            Self::Little => v.to_le_bytes(),
            Self::Big => v.to_be_bytes(),
        }
    }
}

/// Container format kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeaderKind {
    /// Classic 32-bit TIFF (version `42`).
    Classic,
    /// 64-bit `BigTIFF` (version `43`).
    BigTiff,
    /// Microsoft Office Document Imaging (MDI magic `0x5045`/`0x4550`, version `42`).
    Mdi,
}

impl HeaderKind {
    /// Returns `true` when offsets/IFD counts are 64-bit (`BigTIFF`).
    #[must_use]
    pub const fn is_bigtiff(self) -> bool {
        matches!(self, Self::BigTiff)
    }

    /// Returns the TIFF version number stored in the header (`42` or `43`).
    #[must_use]
    pub const fn version_number(self) -> u16 {
        match self {
            Self::Classic | Self::Mdi => 42,
            Self::BigTiff => 43,
        }
    }
}

/// All 18 TIFF / `BigTIFF` field data types matching C `TIFFDataType`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiffDataType {
    /// Placeholder / invalid type (`0`).
    NoType = 0,
    /// 8-bit unsigned integer (`1`).
    Byte = 1,
    /// 8-bit byte containing 7-bit ASCII code; last byte is NUL (`2`).
    Ascii = 2,
    /// 16-bit (2-byte) unsigned integer (`3`).
    Short = 3,
    /// 32-bit (4-byte) unsigned integer (`4`).
    Long = 4,
    /// Two `LONG`s: numerator and denominator (`5`, 8 bytes).
    Rational = 5,
    /// 8-bit signed (twos-complement) integer (`6`).
    SByte = 6,
    /// 8-bit byte that may contain anything (`7`).
    Undefined = 7,
    /// 16-bit (2-byte) signed (twos-complement) integer (`8`).
    SShort = 8,
    /// 32-bit (4-byte) signed (twos-complement) integer (`9`).
    SLong = 9,
    /// Two `SLONG`s: signed numerator and denominator (`10`, 8 bytes).
    SRational = 10,
    /// Single precision (4-byte) IEEE format (`11`).
    Float = 11,
    /// Double precision (8-byte) IEEE format (`12`).
    Double = 12,
    /// 32-bit unsigned integer (offset) pointing to an IFD (`13`).
    Ifd = 13,
    /// `BigTIFF` 64-bit unsigned integer (`16`).
    Long8 = 16,
    /// `BigTIFF` 64-bit signed integer (`17`).
    SLong8 = 17,
    /// `BigTIFF` 64-bit unsigned integer (offset) pointing to an IFD (`18`).
    Ifd8 = 18,
}

impl TiffDataType {
    /// Converts a raw numeric tag type ID into [`TiffDataType`].
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::NoType),
            1 => Some(Self::Byte),
            2 => Some(Self::Ascii),
            3 => Some(Self::Short),
            4 => Some(Self::Long),
            5 => Some(Self::Rational),
            6 => Some(Self::SByte),
            7 => Some(Self::Undefined),
            8 => Some(Self::SShort),
            9 => Some(Self::SLong),
            10 => Some(Self::SRational),
            11 => Some(Self::Float),
            12 => Some(Self::Double),
            13 => Some(Self::Ifd),
            16 => Some(Self::Long8),
            17 => Some(Self::SLong8),
            18 => Some(Self::Ifd8),
            _ => None,
        }
    }

    /// Returns the numeric code of this TIFF data type.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Returns the width in bytes of one value element (`TIFFDataWidth`), or `0` for `NoType`.
    #[must_use]
    pub const fn byte_width(self) -> u8 {
        match self {
            Self::NoType => 0,
            Self::Byte | Self::Ascii | Self::SByte | Self::Undefined => 1,
            Self::Short | Self::SShort => 2,
            Self::Long | Self::SLong | Self::Float | Self::Ifd => 4,
            Self::Rational
            | Self::SRational
            | Self::Double
            | Self::Long8
            | Self::SLong8
            | Self::Ifd8 => 8,
        }
    }

    /// Returns `true` for BigTIFF-only 64-bit field types (`LONG8`, `SLONG8`, `IFD8`).
    #[must_use]
    pub const fn is_bigtiff_only(self) -> bool {
        matches!(self, Self::Long8 | Self::SLong8 | Self::Ifd8)
    }

    /// Returns `true` for IFD offset pointer types (`IFD`, `IFD8`).
    #[must_use]
    pub const fn is_ifd_offset_type(self) -> bool {
        matches!(self, Self::Ifd | Self::Ifd8)
    }
}

pub use crate::error::{Result, TiffError};

/// Resource limits and behavioral options configured on open (`TIFFOpenOptions`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpenOptions {
    /// Maximum single buffer allocation in bytes (`None` = unlimited).
    pub max_single_mem_alloc: Option<u64>,
    /// Maximum cumulative live allocations in bytes (`None` = unlimited).
    pub max_cumulated_mem_alloc: Option<u64>,
    /// Maximum tolerated uncompressed/compressed ratio (`None` = unlimited).
    pub max_compression_ratio: Option<f64>,
    /// Enable automatic single-strip chopping (`STRIPCHOP`) when opening uncompressed strips.
    pub strip_chop: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            max_single_mem_alloc: None,
            max_cumulated_mem_alloc: None,
            max_compression_ratio: None,
            strip_chop: true,
        }
    }
}

/// Thread-safe cumulative memory allocation budget tracker derived from [`OpenOptions`].
#[derive(Debug)]
pub struct AllocTracker {
    max_single: Option<u64>,
    max_cumulated: Option<u64>,
    max_ratio: Option<f64>,
    cumulated: AtomicU64,
}

impl AllocTracker {
    /// Creates an [`AllocTracker`] enforcing the limits specified in `opts`.
    #[must_use]
    pub const fn new(opts: &OpenOptions) -> Self {
        Self {
            max_single: opts.max_single_mem_alloc,
            max_cumulated: opts.max_cumulated_mem_alloc,
            max_ratio: opts.max_compression_ratio,
            cumulated: AtomicU64::new(0),
        }
    }

    /// Returns `true` when either `max_single_mem_alloc` or `max_cumulated_mem_alloc` is configured.
    #[must_use]
    pub const fn is_capped(&self) -> bool {
        self.max_single.is_some() || self.max_cumulated.is_some()
    }

    /// Returns remaining cumulative budget (`None` when `max_cumulated_mem_alloc` is unset).
    #[must_use]
    pub fn remaining_cumulated(&self) -> Option<u64> {
        self.max_cumulated
            .map(|limit| limit.saturating_sub(self.used_bytes()))
    }

    /// Validates `opts` and creates an [`AllocTracker`] enforcing its limits.
    pub fn try_new(opts: &OpenOptions) -> Result<Self> {
        crate::math::validate_open_options(opts)?;
        Ok(Self::new(opts))
    }

    /// Returns the currently accounted live byte total.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.cumulated.load(Ordering::Acquire)
    }

    /// Checks whether a single transient allocation of `bytes` is permitted.
    pub fn check_single(&self, bytes: u64) -> Result<()> {
        if let Some(limit) = self.max_single
            && bytes > limit
        {
            return Err(TiffError::AllocationLimitExceeded {
                requested: bytes,
                limit,
            });
        }
        Ok(())
    }

    fn reserve_bytes(&self, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut cur = self.cumulated.load(Ordering::Relaxed);
        loop {
            let next = cur
                .checked_add(bytes)
                .ok_or(TiffError::Overflow("AllocTracker cumulated bytes"))?;
            if let Some(limit) = self.max_cumulated
                && next > limit
            {
                return Err(TiffError::AllocationLimitExceeded {
                    requested: next,
                    limit,
                });
            }
            match self.cumulated.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => cur = observed,
            }
        }
    }

    /// Reserves `bytes` against both single and cumulative memory limits.
    pub fn try_alloc(&self, bytes: u64) -> Result<AllocReservation<'_>> {
        self.check_single(bytes)?;
        self.reserve_bytes(bytes)?;
        Ok(AllocReservation {
            tracker: self,
            bytes,
        })
    }

    /// Reserves an aggregate `bytes` total against cumulative memory limits only
    /// (callers must check `check_single` per individual underlying allocation).
    pub fn try_alloc_aggregate(&self, bytes: u64) -> Result<AllocReservation<'_>> {
        self.reserve_bytes(bytes)?;
        Ok(AllocReservation {
            tracker: self,
            bytes,
        })
    }

    /// Reserves `bytes` into an owned [`OwnedAllocReservation`] backed by `Arc<Self>`.
    pub fn try_alloc_owned(self: &Arc<Self>, bytes: u64) -> Result<OwnedAllocReservation> {
        self.check_single(bytes)?;
        self.reserve_bytes(bytes)?;
        Ok(OwnedAllocReservation {
            tracker: Arc::clone(self),
            bytes,
        })
    }

    /// Reserves an aggregate `bytes` total into an [`OwnedAllocReservation`] backed by `Arc<Self>`
    /// against cumulative limits only (callers must enforce `check_single` per individual buffer).
    pub fn try_alloc_owned_aggregate(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<OwnedAllocReservation> {
        self.reserve_bytes(bytes)?;
        Ok(OwnedAllocReservation {
            tracker: Arc::clone(self),
            bytes,
        })
    }

    /// Atomically adjusts an existing live reservation from `old_bytes` to `new_bytes`.
    pub fn try_alloc_delta(&self, old_bytes: u64, new_bytes: u64) -> Result<()> {
        if new_bytes <= old_bytes {
            self.release(old_bytes - new_bytes);
            return Ok(());
        }
        self.check_single(new_bytes)?;
        self.reserve_bytes(new_bytes - old_bytes)
    }

    /// Atomically adjusts an aggregate live reservation from `old_bytes` to `new_bytes`
    /// against cumulative limits only (without checking the sum against `max_single_mem_alloc`).
    pub fn try_alloc_delta_aggregate(&self, old_bytes: u64, new_bytes: u64) -> Result<()> {
        if new_bytes <= old_bytes {
            self.release(old_bytes - new_bytes);
            return Ok(());
        }
        self.reserve_bytes(new_bytes - old_bytes)
    }

    /// Verifies decoded output vs compressed input size does not exceed `max_compression_ratio`.
    #[allow(clippy::cast_precision_loss)]
    pub fn check_decompression_ratio(&self, compressed: u64, uncompressed: u64) -> Result<()> {
        if let Some(max_ratio) = self.max_ratio {
            if !max_ratio.is_finite() || max_ratio <= 0.0 {
                return Err(TiffError::InvalidParameter(format!(
                    "invalid max_compression_ratio {max_ratio}: must be finite and > 0"
                )));
            }
            if uncompressed > 0 {
                let ratio = if compressed == 0 {
                    f64::INFINITY
                } else {
                    uncompressed as f64 / compressed as f64
                };
                let exceeds = if compressed == 0 {
                    true
                } else {
                    let bits = max_ratio.to_bits();
                    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
                    let frac = bits & ((1u64 << 52) - 1);
                    let (mantissa, exp) = if biased_exp == 0 {
                        (frac, 1 - 1023 - 52)
                    } else {
                        ((1u64 << 52) | frac, biased_exp - 1023 - 52)
                    };
                    if exp >= 64 {
                        false
                    } else if exp <= -128 {
                        true
                    } else {
                        let prod = u128::from(compressed) * u128::from(mantissa);
                        if exp >= 0 {
                            let shift = exp.cast_unsigned();
                            if (prod >> (64 - shift)) != 0 {
                                false
                            } else {
                                u128::from(uncompressed) > (prod << shift)
                            }
                        } else {
                            let shift = (-exp).cast_unsigned();
                            u128::from(uncompressed) > (prod >> shift)
                        }
                    }
                };
                if exceeds {
                    return Err(TiffError::CompressionBomb {
                        actual_ratio: ratio,
                        max_ratio,
                    });
                }
            }
        }
        Ok(())
    }

    fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.cumulated.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.cumulated.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }
}

/// RAII reservation releasing `bytes` from [`AllocTracker`] when dropped.
#[derive(Debug)]
pub struct AllocReservation<'a> {
    tracker: &'a AllocTracker,
    bytes: u64,
}

impl AllocReservation<'_> {
    /// Returns the number of reserved bytes.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn disarm(&mut self) -> u64 {
        let bytes = self.bytes;
        self.bytes = 0;
        bytes
    }
}

impl Drop for AllocReservation<'_> {
    fn drop(&mut self) {
        self.tracker.release(self.bytes);
    }
}

/// Owned RAII reservation backed by `Arc<AllocTracker>` for persistent buffers.
#[derive(Debug)]
pub struct OwnedAllocReservation {
    tracker: Arc<AllocTracker>,
    bytes: u64,
}

impl OwnedAllocReservation {
    /// Creates a `0`-byte reservation attached to `tracker`.
    #[must_use]
    pub const fn zero(tracker: Arc<AllocTracker>) -> Self {
        Self { tracker, bytes: 0 }
    }

    /// Returns the currently reserved byte count.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Adjusts the reserved byte count to `new_bytes` (no-op when unchanged).
    pub fn resize(&mut self, new_bytes: u64) -> Result<()> {
        if new_bytes == self.bytes {
            return Ok(());
        }
        self.tracker.try_alloc_delta(self.bytes, new_bytes)?;
        self.bytes = new_bytes;
        Ok(())
    }

    /// Adjusts the reserved aggregate byte count to `new_bytes` against cumulative limits
    /// only (no-op when unchanged).
    pub fn resize_aggregate(&mut self, new_bytes: u64) -> Result<()> {
        if new_bytes == self.bytes {
            return Ok(());
        }
        self.tracker
            .try_alloc_delta_aggregate(self.bytes, new_bytes)?;
        self.bytes = new_bytes;
        Ok(())
    }

    pub(crate) fn prepare_replace_aggregate(
        &self,
        new_bytes: u64,
        guard: Option<&AllocReservation<'_>>,
    ) -> Result<()> {
        let tmp_bytes = guard.map_or(0, AllocReservation::bytes);
        let covered = self.bytes.saturating_add(tmp_bytes);
        if new_bytes > covered {
            self.tracker.reserve_bytes(new_bytes - covered)?;
        }
        Ok(())
    }

    pub(crate) fn commit_replace_aggregate(
        &mut self,
        new_bytes: u64,
        guard: Option<AllocReservation<'_>>,
    ) {
        let tmp_bytes = match guard {
            Some(mut g) => {
                debug_assert!(core::ptr::eq(g.tracker, self.tracker.as_ref()));
                g.disarm()
            }
            None => 0,
        };
        let covered = self.bytes.saturating_add(tmp_bytes);
        if covered > new_bytes {
            self.tracker.release(covered - new_bytes);
        }
        self.bytes = new_bytes;
    }

    /// Releases all currently reserved bytes back to the tracker, setting reserved bytes to `0`.
    pub fn release_all(&mut self) {
        if self.bytes > 0 {
            self.tracker.release(self.bytes);
            self.bytes = 0;
        }
    }
}

impl Drop for OwnedAllocReservation {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Positional random-access stream abstraction backing `libtiff-core`.
pub trait TiffIo {
    /// Reads exactly `buf.len()` bytes starting at byte `offset`.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;

    /// Writes all bytes of `buf` starting at byte `offset`.
    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()>;

    /// Returns the total byte length of the stream.
    fn len(&self) -> Result<u64>;

    /// Returns `true` when the stream has length `0`.
    fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Resizes or truncates the stream to `len` bytes.
    fn truncate(&mut self, len: u64) -> Result<()>;

    /// Flushes any buffered writes to the underlying sink.
    fn flush(&mut self) -> Result<()>;

    /// Appends a strile payload at EOF (2-byte word-aligned) and returns the starting offset.
    fn append_aligned(&mut self, buf: &[u8]) -> Result<u64> {
        let off = self.len()?;
        let aligned = if (off & 1) != 0 {
            off.checked_add(1)
                .ok_or(TiffError::Overflow("stream offset alignment overflow"))?
        } else {
            off
        };
        if buf.is_empty() {
            if aligned > off {
                self.write_at(off, &[0u8])?;
            }
        } else {
            self.write_at(aligned, buf)?;
        }
        Ok(aligned)
    }

    /// Optional zero-copy view into memory-mapped or in-memory backing storage.
    fn mapped_slice(&self, _offset: u64, _len: usize) -> Option<&[u8]> {
        None
    }

    /// Enables or disables memory-mapped zero-copy views (`'m'` / `'M'` open flags).
    fn set_mmap_enabled(&mut self, _enabled: bool) {}

    /// Attaches the owning file's shared [`AllocTracker`] for bounded stream caching.
    fn set_alloc_tracker(&mut self, _tracker: Arc<AllocTracker>) {}
}

/// `PlanarConfiguration` (`284`) tag values.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PlanarConfig {
    /// Samples stored contiguously (`RGBRGB...`, value `1`).
    #[default]
    Contig = 1,
    /// Each sample stored in a separate plane (`RRR... GGG... BBB...`, value `2`).
    Separate = 2,
}

impl PlanarConfig {
    /// Parses a numeric `PlanarConfiguration` value.
    pub const fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::Contig),
            2 => Ok(Self::Separate),
            _ => Err(TiffError::InvalidTag(284)),
        }
    }
}

/// `FillOrder` (`266`) bit order within bytes.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FillOrder {
    /// Most significant bit first (`1`).
    #[default]
    Msb2Lsb = 1,
    /// Least significant bit first (`2`).
    Lsb2Msb = 2,
}

impl FillOrder {
    /// Parses a numeric `FillOrder` value.
    pub const fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::Msb2Lsb),
            2 => Ok(Self::Lsb2Msb),
            _ => Err(TiffError::InvalidTag(266)),
        }
    }
}

/// `SampleFormat` (`339`) values.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SampleFormat {
    /// Unsigned integer (`1`).
    #[default]
    Uint = 1,
    /// Signed twos-complement integer (`2`).
    Int = 2,
    /// IEEE floating-point (`3`).
    IeeeFp = 3,
    /// Untyped data (`4`).
    Void = 4,
    /// Complex signed integer (`5`).
    ComplexInt = 5,
    /// Complex IEEE floating-point (`6`).
    ComplexIeeeFp = 6,
}

impl SampleFormat {
    /// Parses a numeric `SampleFormat` value.
    pub const fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::Uint),
            2 => Ok(Self::Int),
            3 => Ok(Self::IeeeFp),
            4 => Ok(Self::Void),
            5 => Ok(Self::ComplexInt),
            6 => Ok(Self::ComplexIeeeFp),
            _ => Err(TiffError::InvalidTag(339)),
        }
    }
}

/// `Predictor` (`317`) differencing scheme.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PredictorKind {
    /// No prediction (`1`).
    #[default]
    None = 1,
    /// Horizontal sample differencing (`2`).
    Horizontal = 2,
    /// Adobe Tech Note 3 floating-point predictor (`3`).
    FloatingPoint = 3,
}

impl PredictorKind {
    /// Parses a numeric `Predictor` value.
    pub const fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::None),
            2 => Ok(Self::Horizontal),
            3 => Ok(Self::FloatingPoint),
            _ => Err(TiffError::InvalidTag(317)),
        }
    }
}

/// `PhotometricInterpretation` (`262`) color space tag values.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Photometric {
    /// White is zero (`PHOTOMETRIC_MINISWHITE = 0`).
    MinIsWhite = 0,
    /// Black is zero (`PHOTOMETRIC_MINISBLACK = 1`).
    #[default]
    MinIsBlack = 1,
    /// RGB direct color (`PHOTOMETRIC_RGB = 2`).
    Rgb = 2,
    /// Indexed palette color (`PHOTOMETRIC_PALETTE = 3`).
    Palette = 3,
    /// Transparency mask (`PHOTOMETRIC_MASK = 4`).
    Mask = 4,
    /// Separated color, usually CMYK (`PHOTOMETRIC_SEPARATED = 5`).
    Separated = 5,
    /// `YCbCr` color space (`PHOTOMETRIC_YCBCR = 6`).
    YCbCr = 6,
    /// CIE `L*a*b*` (`PHOTOMETRIC_CIELAB = 8`).
    CieLab = 8,
    /// ICC `L*a*b*` (`PHOTOMETRIC_ICCLAB = 9`).
    IccLab = 9,
    /// ITU `L*a*b*` (`PHOTOMETRIC_ITULAB = 10`).
    ItuLab = 10,
    /// Color Filter Array (`PHOTOMETRIC_CFA = 32803`).
    Cfa = 32803,
    /// Pixar `LogL` (`PHOTOMETRIC_LOGL = 32844`).
    LogL = 32844,
    /// Pixar `LogLuv` (`PHOTOMETRIC_LOGLUV = 32845`).
    LogLuv = 32845,
    /// `LinearRaw` (`PHOTOMETRIC_LINEARRAW = 34892`).
    LinearRaw = 34892,
}

impl Photometric {
    /// Parses a numeric `PhotometricInterpretation` value.
    pub const fn from_u16(v: u16) -> Result<Self> {
        match v {
            0 => Ok(Self::MinIsWhite),
            1 => Ok(Self::MinIsBlack),
            2 => Ok(Self::Rgb),
            3 => Ok(Self::Palette),
            4 => Ok(Self::Mask),
            5 => Ok(Self::Separated),
            6 => Ok(Self::YCbCr),
            8 => Ok(Self::CieLab),
            9 => Ok(Self::IccLab),
            10 => Ok(Self::ItuLab),
            32803 => Ok(Self::Cfa),
            32844 => Ok(Self::LogL),
            32845 => Ok(Self::LogLuv),
            34892 => Ok(Self::LinearRaw),
            _ => Err(TiffError::InvalidTag(262)),
        }
    }
}

/// Canonical `Compression` (`259`) scheme constants for all 21 TIFF codecs.
pub mod compression {
    /// No compression (`COMPRESSION_NONE = 1`).
    pub const NONE: u16 = 1;
    /// CCITT modified Huffman RLE (`COMPRESSION_CCITTRLE = 2`).
    pub const CCITT_RLE: u16 = 2;
    /// CCITT Group 3 fax encoding (`COMPRESSION_CCITTFAX3 = 3`).
    pub const CCITT_FAX3: u16 = 3;
    /// CCITT Group 4 fax encoding (`COMPRESSION_CCITTFAX4 = 4`).
    pub const CCITT_FAX4: u16 = 4;
    /// Lempel-Ziv & Welch (`COMPRESSION_LZW = 5`).
    pub const LZW: u16 = 5;
    /// Old-style JPEG (`COMPRESSION_OJPEG = 6`).
    pub const OJPEG: u16 = 6;
    /// JPEG DCT compression (`COMPRESSION_JPEG = 7`).
    pub const JPEG: u16 = 7;
    /// Adobe Deflate (`COMPRESSION_ADOBE_DEFLATE = 8`).
    pub const ADOBE_DEFLATE: u16 = 8;
    /// JBIG on black and white (`COMPRESSION_T85 = 9`).
    pub const T85: u16 = 9;
    /// JBIG on color (`COMPRESSION_T43 = 10`).
    pub const T43: u16 = 10;
    /// `NeXT` 2-bit RLE (`COMPRESSION_NEXT = 32766`).
    pub const NEXT: u16 = 32766;
    /// CCITT RLE with word alignment (`COMPRESSION_CCITTRLEW = 32771`).
    pub const CCITT_RLEW: u16 = 32771;
    /// Macintosh `PackBits` RLE (`COMPRESSION_PACKBITS = 32773`).
    pub const PACKBITS: u16 = 32773;
    /// `ThunderScan` RLE (`COMPRESSION_THUNDERSCAN = 32809`).
    pub const THUNDERSCAN: u16 = 32809;
    /// Pixar 11-bit log luminance (`COMPRESSION_PIXARLOG = 32909`).
    pub const PIXARLOG: u16 = 32909;
    /// Legacy Deflate (`COMPRESSION_DEFLATE = 32946`).
    pub const DEFLATE: u16 = 32946;
    /// ISO JBIG (`COMPRESSION_JBIG = 34661`).
    pub const JBIG: u16 = 34661;
    /// SGI Log Luminance RLE (`COMPRESSION_SGILOG = 34676`).
    pub const SGILOG: u16 = 34676;
    /// SGI Log 24-bit packed (`COMPRESSION_SGILOG24 = 34677`).
    pub const SGILOG24: u16 = 34677;
    /// Esri LERC (`COMPRESSION_LERC = 34887`).
    pub const LERC: u16 = 34887;
    /// LZMA2 / XZ (`COMPRESSION_LZMA = 34925`).
    pub const LZMA: u16 = 34925;
    /// Zstandard (`COMPRESSION_ZSTD = 50000`).
    pub const ZSTD: u16 = 50000;
    /// WebP (`COMPRESSION_WEBP = 50001`).
    pub const WEBP: u16 = 50001;
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    struct DummyIo(Vec<u8>);

    impl TiffIo for DummyIo {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            let off = offset as usize;
            let end = off
                .checked_add(buf.len())
                .ok_or(TiffError::Overflow("end"))?;
            let slice = self
                .0
                .get(off..end)
                .ok_or_else(|| TiffError::Io(String::from("short read")))?;
            buf.copy_from_slice(slice);
            Ok(())
        }

        fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
            let off = offset as usize;
            let end = off
                .checked_add(buf.len())
                .ok_or(TiffError::Overflow("end"))?;
            if end > self.0.len() {
                self.0.resize(end, 0);
            }
            self.0[off..end].copy_from_slice(buf);
            Ok(())
        }

        fn len(&self) -> Result<u64> {
            Ok(self.0.len() as u64)
        }

        fn truncate(&mut self, len: u64) -> Result<()> {
            self.0.truncate(len as usize);
            Ok(())
        }

        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct FailLenIo;

    impl TiffIo for FailLenIo {
        fn read_at(&self, _o: u64, _b: &mut [u8]) -> Result<()> {
            Err(TiffError::ReadOnly)
        }
        fn write_at(&mut self, _o: u64, _b: &[u8]) -> Result<()> {
            Err(TiffError::ReadOnly)
        }
        fn len(&self) -> Result<u64> {
            Err(TiffError::Io("fail".into()))
        }
        fn truncate(&mut self, _l: u64) -> Result<()> {
            Err(TiffError::ReadOnly)
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn byte_order_and_header_kind_cover_all_variants() {
        let _ = ByteOrder::native();
        assert_eq!(ByteOrder::Little.magic_bytes(), [b'I', b'I']);
        assert_eq!(ByteOrder::Big.magic_bytes(), [b'M', b'M']);
        assert_eq!(
            ByteOrder::from_magic_bytes([b'I', b'I']),
            Ok(ByteOrder::Little)
        );
        assert_eq!(
            ByteOrder::from_magic_bytes([b'M', b'M']),
            Ok(ByteOrder::Big)
        );
        assert_eq!(
            ByteOrder::from_magic_bytes([b'E', b'P']),
            Err(TiffError::InvalidMagic(0x4550))
        );

        assert_eq!(ByteOrder::Little.write_u16(0x1234), [0x34, 0x12]);
        assert_eq!(ByteOrder::Big.write_u16(0x1234), [0x12, 0x34]);
        assert_eq!(ByteOrder::Little.read_u16([0x34, 0x12]), 0x1234);
        assert_eq!(ByteOrder::Big.read_u16([0x12, 0x34]), 0x1234);
        assert_eq!(ByteOrder::Little.read_i16([0xFF, 0xFF]), -1);

        let u32_le = ByteOrder::Little.write_u32(0x1234_5678);
        let u32_be = ByteOrder::Big.write_u32(0x1234_5678);
        assert_eq!(ByteOrder::Little.read_u32(u32_le), 0x1234_5678);
        assert_eq!(ByteOrder::Big.read_u32(u32_be), 0x1234_5678);
        assert_eq!(ByteOrder::Little.read_i32((-5i32).to_le_bytes()), -5);
        assert_eq!(
            ByteOrder::Big.read_f32(1.5f32.to_be_bytes()).to_bits(),
            1.5f32.to_bits()
        );

        let u64_le = ByteOrder::Little.write_u64(0x0123_4567_89AB_CDEF);
        let u64_be = ByteOrder::Big.write_u64(0x0123_4567_89AB_CDEF);
        assert_eq!(ByteOrder::Little.read_u64(u64_le), 0x0123_4567_89AB_CDEF);
        assert_eq!(ByteOrder::Big.read_u64(u64_be), 0x0123_4567_89AB_CDEF);
        assert_eq!(ByteOrder::Little.read_i64((-9i64).to_le_bytes()), -9);
        assert_eq!(
            ByteOrder::Little
                .read_f64((-2.25f64).to_le_bytes())
                .to_bits(),
            (-2.25f64).to_bits()
        );

        assert!(!HeaderKind::Classic.is_bigtiff());
        assert!(HeaderKind::BigTiff.is_bigtiff());
        assert!(!HeaderKind::Mdi.is_bigtiff());
        assert_eq!(HeaderKind::Classic.version_number(), 42);
        assert_eq!(HeaderKind::Mdi.version_number(), 42);
        assert_eq!(HeaderKind::BigTiff.version_number(), 43);
    }

    #[test]
    fn data_types_and_enums_cover_all_variants() {
        let valid_codes = [
            (0u16, 0u8, false, false),
            (1, 1, false, false),
            (2, 1, false, false),
            (3, 2, false, false),
            (4, 4, false, false),
            (5, 8, false, false),
            (6, 1, false, false),
            (7, 1, false, false),
            (8, 2, false, false),
            (9, 4, false, false),
            (10, 8, false, false),
            (11, 4, false, false),
            (12, 8, false, false),
            (13, 4, false, true),
            (16, 8, true, false),
            (17, 8, true, false),
            (18, 8, true, true),
        ];
        for (code, width, big_only, is_ifd) in valid_codes {
            let dt = TiffDataType::from_u16(code).expect("known data type");
            assert_eq!(dt.as_u16(), code);
            assert_eq!(dt.byte_width(), width);
            assert_eq!(dt.is_bigtiff_only(), big_only);
            assert_eq!(dt.is_ifd_offset_type(), is_ifd);
        }
        assert!(TiffDataType::from_u16(14).is_none());
        assert!(TiffDataType::from_u16(15).is_none());
        assert!(TiffDataType::from_u16(99).is_none());

        assert_eq!(PlanarConfig::from_u16(1), Ok(PlanarConfig::Contig));
        assert_eq!(PlanarConfig::from_u16(2), Ok(PlanarConfig::Separate));
        assert!(PlanarConfig::from_u16(3).is_err());

        assert_eq!(FillOrder::from_u16(1), Ok(FillOrder::Msb2Lsb));
        assert_eq!(FillOrder::from_u16(2), Ok(FillOrder::Lsb2Msb));
        assert!(FillOrder::from_u16(0).is_err());

        for c in 1..=6u16 {
            assert!(SampleFormat::from_u16(c).is_ok());
        }
        assert!(SampleFormat::from_u16(7).is_err());

        assert_eq!(PredictorKind::from_u16(1), Ok(PredictorKind::None));
        assert_eq!(PredictorKind::from_u16(2), Ok(PredictorKind::Horizontal));
        assert_eq!(PredictorKind::from_u16(3), Ok(PredictorKind::FloatingPoint));
        assert!(PredictorKind::from_u16(4).is_err());

        for valid in [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 32803, 32844, 32845, 34892] {
            assert!(Photometric::from_u16(valid).is_ok());
        }
        assert!(Photometric::from_u16(7).is_err());
        assert!(Photometric::from_u16(999).is_err());
    }

    #[test]
    fn errors_tracker_and_io_trait_defaults() {
        let errs = [
            TiffError::Io("disk".into()),
            TiffError::InvalidHeader("bad"),
            TiffError::InvalidMagic(1),
            TiffError::UnsupportedVersion(44),
            TiffError::InvalidTag(256),
            TiffError::InvalidDataType(99),
            TiffError::CorruptIfd("bad".into()),
            TiffError::CycleDetected(8),
            TiffError::Overflow("mul"),
            TiffError::AllocationLimitExceeded {
                requested: 10,
                limit: 5,
            },
            TiffError::CompressionBomb {
                actual_ratio: 500.0,
                max_ratio: 100.0,
            },
            TiffError::UnsupportedCodec(999),
            TiffError::CodecError("corrupt".into()),
            TiffError::InvalidDimensions("0x0".into()),
            TiffError::OutOfBounds("tile".into()),
            TiffError::ReadOnly,
            TiffError::InvalidParameter("null".into()),
        ];
        for e in errs {
            assert!(!e.to_string().is_empty());
        }

        let opts = OpenOptions {
            max_single_mem_alloc: Some(100),
            max_cumulated_mem_alloc: Some(150),
            max_compression_ratio: Some(10.0),
            strip_chop: true,
        };
        let tracker = AllocTracker::new(&opts);
        assert!(tracker.check_single(100).is_ok());
        assert!(tracker.check_single(101).is_err());
        let r1 = tracker.try_alloc(80).expect("r1 fits");
        assert_eq!(r1.bytes(), 80);
        assert_eq!(tracker.used_bytes(), 80);
        assert!(tracker.try_alloc(80).is_err());
        drop(r1);
        assert_eq!(tracker.used_bytes(), 0);
        assert!(tracker.try_alloc(u64::MAX).is_err());

        let unlimited = AllocTracker::new(&OpenOptions::default());
        let r2 = unlimited.try_alloc(64).expect("unlimited");
        assert!(unlimited.try_alloc(u64::MAX).is_err());
        drop(r2);

        assert!(tracker.check_decompression_ratio(10, 0).is_ok());
        assert!(tracker.check_decompression_ratio(10, 100).is_ok());
        assert!(tracker.check_decompression_ratio(10, 101).is_err());
        assert!(tracker.check_decompression_ratio(0, 1).is_err());

        let nan_tracker = AllocTracker::new(&OpenOptions {
            max_compression_ratio: Some(f64::NAN),
            ..OpenOptions::default()
        });
        assert!(nan_tracker.check_decompression_ratio(10, 10).is_err());
        let zero_tracker = AllocTracker::new(&OpenOptions {
            max_compression_ratio: Some(0.0),
            ..OpenOptions::default()
        });
        assert!(zero_tracker.check_decompression_ratio(10, 0).is_err());
        assert!(
            AllocTracker::try_new(&OpenOptions {
                max_compression_ratio: Some(-1.0),
                ..OpenOptions::default()
            })
            .is_err()
        );
        let precise_tracker = AllocTracker::new(&OpenOptions {
            max_compression_ratio: Some(1.0),
            ..OpenOptions::default()
        });
        let base = (1u64 << 53) + 1;
        assert!(
            precise_tracker
                .check_decompression_ratio(base, base)
                .is_ok()
        );
        assert!(
            precise_tracker
                .check_decompression_ratio(base, base + 1)
                .is_err()
        );

        let mut io = DummyIo(Vec::new());
        assert_eq!(io.is_empty(), Ok(true));
        assert!(io.mapped_slice(0, 0).is_none());
        io.write_at(0, b"hello").unwrap();
        assert!(io.write_at(u64::MAX, b"x").is_err());
        assert_eq!(io.is_empty(), Ok(false));
        let mut buf = [0u8; 5];
        io.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"hello");
        assert!(io.read_at(u64::MAX, &mut buf).is_err());
        assert!(io.read_at(100, &mut buf).is_err());
        io.truncate(2).unwrap();
        assert_eq!(io.len(), Ok(2));
        io.flush().unwrap();
        io.set_mmap_enabled(true);

        let mut failing = FailLenIo;
        assert!(failing.is_empty().is_err());
        assert!(failing.read_at(0, &mut []).is_err());
        assert!(failing.write_at(0, &[]).is_err());
        assert!(failing.truncate(0).is_err());
        assert!(failing.flush().is_ok());
    }

    #[test]
    fn alloc_tracker_owned_reservation_cas_contention_and_io_alignment() {
        let tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        assert!(tracker.is_capped());
        assert_eq!(tracker.remaining_cumulated(), Some(4096));

        let mut res = tracker.try_alloc_owned(64).unwrap();
        assert_eq!(res.bytes(), 64);
        assert_eq!(tracker.used_bytes(), 64);
        assert_eq!(tracker.remaining_cumulated(), Some(4032));
        // Same-size resize is a no-op; shrink and grow update deltas accurately.
        res.resize(64).unwrap();
        res.resize(32).unwrap();
        assert_eq!(res.bytes(), 32);
        assert_eq!(tracker.used_bytes(), 32);
        res.resize(128).unwrap();
        assert_eq!(res.bytes(), 128);
        assert_eq!(tracker.used_bytes(), 128);
        res.release_all();
        assert_eq!(res.bytes(), 0);
        res.release_all();
        assert_eq!(tracker.used_bytes(), 0);
        drop(res);

        // Multi-threaded contention exercises compare_exchange_weak retry paths in reserve/release.
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                let t = Arc::clone(&tracker);
                let b = &barrier;
                s.spawn(move || {
                    b.wait();
                    for _ in 0..1000 {
                        let r = t.try_alloc(8).unwrap();
                        let mut owned = t.try_alloc_owned(16).unwrap();
                        owned.resize(24).unwrap();
                        owned.release_all();
                        drop(r);
                    }
                });
            }
        });
        assert_eq!(tracker.used_bytes(), 0);

        // Odd-length stream alignment pads 1 byte even for empty payload; even length is unchanged.
        let mut io = DummyIo(vec![0xAA]);
        io.set_alloc_tracker(Arc::clone(&tracker));
        assert_eq!(io.append_aligned(&[]).unwrap(), 2);
        assert_eq!(io.len().unwrap(), 2);
        assert_eq!(io.0, vec![0xAA, 0x00]);
        assert_eq!(io.append_aligned(&[]).unwrap(), 2);
        assert_eq!(io.len().unwrap(), 2);
        io.write_at(2, &[0xBB]).unwrap();
        assert_eq!(io.len().unwrap(), 3);
        assert_eq!(io.append_aligned(b"XY").unwrap(), 4);
        assert_eq!(io.0, vec![0xAA, 0x00, 0xBB, 0x00, b'X', b'Y']);
    }

    #[test]
    fn tiff_io_default_methods_overwrite_and_alignment_errors() {
        use crate::codecs::test_asserts::{ExpectedErr, assert_err, assert_overflow};

        struct OddMaxIo(u64);
        impl TiffIo for OddMaxIo {
            fn len(&self) -> Result<u64> {
                Ok(self.0)
            }
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<()> {
                Err(TiffError::InvalidTag(0))
            }
            fn write_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<()> {
                Err(TiffError::InvalidTag(1))
            }
            fn truncate(&mut self, _len: u64) -> Result<()> {
                Ok(())
            }
            fn flush(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let mut io = DummyIo(Vec::new());
        assert!(io.is_empty().unwrap());
        io.set_mmap_enabled(false);
        io.write_at(0, &[1, 2, 3]).unwrap();
        assert!(!io.is_empty().unwrap());
        // Overwrite strictly inside existing length without resizing (`L857`).
        io.write_at(1, &[9]).unwrap();
        assert_eq!(io.0, vec![1, 9, 3]);

        let mut max_odd = OddMaxIo(u64::MAX);
        assert_overflow(max_odd.append_aligned(&[1]));
        let mut scratch = [0u8; 1];
        assert_err(max_odd.read_at(0, &mut scratch), ExpectedErr::InvalidTag(0));
        max_odd.truncate(0).unwrap();
        max_odd.flush().unwrap();

        let mut fail_pad = OddMaxIo(1);
        assert_err(fail_pad.append_aligned(&[]), ExpectedErr::InvalidTag(1));
        assert_err(fail_pad.append_aligned(&[1]), ExpectedErr::InvalidTag(1));

        // Direct coverage for aggregate guard/replace/disarm helpers.
        let agg_t = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        }));
        let mut g = agg_t.try_alloc_aggregate(48).unwrap();
        assert_eq!(g.disarm(), 48);
        assert_eq!(agg_t.used_bytes(), 48);
        agg_t.release(48);

        let mut owned = agg_t.try_alloc_owned_aggregate(40).unwrap();
        let tmp = agg_t.try_alloc(12).unwrap();
        owned.prepare_replace_aggregate(48, Some(&tmp)).unwrap();
        owned.prepare_replace_aggregate(52, Some(&tmp)).unwrap();
        assert!(matches!(
            owned.prepare_replace_aggregate(80, Some(&tmp)),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        assert!(matches!(
            owned.prepare_replace_aggregate(80, None),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        owned.commit_replace_aggregate(52, Some(tmp));
        assert_eq!(owned.bytes(), 52);
        assert_eq!(agg_t.used_bytes(), 52);
        owned.prepare_replace_aggregate(20, None).unwrap();
        owned.commit_replace_aggregate(20, None);
        assert_eq!(owned.bytes(), 20);
        assert_eq!(agg_t.used_bytes(), 20);
    }
}
