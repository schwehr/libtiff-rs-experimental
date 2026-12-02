// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Checked integer arithmetic mirroring `libtiff`'s `_TIFFMultiply64` /
//! `_TIFFAdd64` / `_TIFFMultiplySSize` / `_TIFFAddSSize` /
//! `_TIFFComputeRowSize64` helpers, safe checked casts, and resource budget
//! enforcement integrated with [`crate::common::{OpenOptions, AllocTracker}`].

use core::ops::{Deref, DerefMut};

use crate::common::{AllocReservation, AllocTracker, OpenOptions, Result, TiffError};

/// Checked `u32` multiplication matching `_TIFFMultiply32`.
pub fn multiply32(a: u32, b: u32) -> Result<u32> {
    a.checked_mul(b)
        .ok_or(TiffError::Overflow("u32 multiplication"))
}

/// Checked `u64` multiplication matching `_TIFFMultiply64`.
pub fn multiply64(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(TiffError::Overflow("u64 multiplication"))
}

/// Checked `u64` addition matching `_TIFFAdd64`.
pub fn add64(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(TiffError::Overflow("u64 addition"))
}

/// Checked non-negative signed-size multiplication matching `_TIFFMultiplySSize`.
///
/// Negative operands are rejected to prevent signed wrap/allocation confusion.
pub fn multiply_ssize(a: isize, b: isize) -> Result<isize> {
    if a < 0 || b < 0 {
        return Err(TiffError::Overflow(
            "negative operand in signed size multiplication",
        ));
    }
    a.checked_mul(b)
        .ok_or(TiffError::Overflow("isize multiplication"))
}

/// Checked non-negative signed-size addition matching `_TIFFAddSSize`.
///
/// Negative operands are rejected to prevent signed wrap/allocation confusion.
pub fn add_ssize(a: isize, b: isize) -> Result<isize> {
    if a < 0 || b < 0 {
        return Err(TiffError::Overflow(
            "negative operand in signed size addition",
        ));
    }
    a.checked_add(b)
        .ok_or(TiffError::Overflow("isize addition"))
}

/// Computes packed row byte size `ceil(width * samples_per_pixel * bits_per_sample / 8)`
/// matching `_TIFFComputeRowSize64` without `(bits + 7) / 8` wraparound.
pub fn compute_row_size64(width: u64, samples_per_pixel: u32, bits_per_sample: u16) -> Result<u64> {
    let bits = compute_bit_offset(width, samples_per_pixel, bits_per_sample)?;
    Ok(bits.div_ceil(8))
}

/// Computes total bit offset `x * samples_per_pixel * bits_per_sample`
/// matching `_TIFFComputeBitOffset`.
pub fn compute_bit_offset(x: u64, samples_per_pixel: u32, bits_per_sample: u16) -> Result<u64> {
    let samples = multiply64(x, u64::from(samples_per_pixel))?;
    multiply64(samples, u64::from(bits_per_sample))
}

/// Computes signed byte offset `row * row_size` matching `_TIFFComputeRowOffset`.
pub fn compute_row_offset(row: u32, row_size: isize) -> Result<isize> {
    if row == 0 {
        if row_size < 0 {
            return Err(TiffError::Overflow("negative row_size in row offset"));
        }
        return Ok(0);
    }
    #[cfg(target_pointer_width = "64")]
    #[allow(clippy::cast_possible_wrap)]
    let row_ss = {
        const {
            assert!(isize::BITS > 32);
        }
        row as isize
    };
    #[cfg(not(target_pointer_width = "64"))]
    let row_ss = isize::try_from(row).map_err(|_| TiffError::Overflow("row index to isize"))?;
    multiply_ssize(row_ss, row_size)
}

/// Converts a `u64` into `u32`, returning `TiffError::Overflow` on truncation.
pub fn cast_u64_to_u32(val: u64) -> Result<u32> {
    u32::try_from(val).map_err(|_| TiffError::Overflow("u64 exceeds u32::MAX"))
}

/// Converts a `u64` into `usize`, returning `TiffError::Overflow` on truncation.
#[allow(clippy::cast_possible_truncation)]
pub fn cast_u64_to_usize(val: u64) -> Result<usize> {
    #[cfg(target_pointer_width = "64")]
    {
        const {
            assert!(usize::BITS == 64);
        }
        // On 64-bit targets `usize` is exact 64 bits; avoid an unreachable Err branch.
        Ok(val as usize)
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        usize::try_from(val).map_err(|_| TiffError::Overflow("u64 exceeds usize::MAX"))
    }
}

/// Converts a `u64` into `isize`, returning `TiffError::Overflow` on wraparound.
pub fn cast_u64_to_isize(val: u64) -> Result<isize> {
    isize::try_from(val).map_err(|_| TiffError::Overflow("u64 exceeds isize::MAX"))
}

/// Converts a `usize` into `u32`, returning `TiffError::Overflow` on truncation.
pub fn cast_usize_to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|_| TiffError::Overflow("usize exceeds u32::MAX"))
}

/// Converts a `usize` into `isize`, returning `TiffError::Overflow` on wraparound.
pub fn cast_usize_to_isize(val: usize) -> Result<isize> {
    isize::try_from(val).map_err(|_| TiffError::Overflow("usize exceeds isize::MAX"))
}

/// Converts an `isize` into `usize`, rejecting negative values.
pub fn cast_isize_to_usize(val: isize) -> Result<usize> {
    usize::try_from(val).map_err(|_| TiffError::Overflow("negative isize to usize"))
}

/// Losslessly widens a `usize` into `u64` on 16/32/64-bit platforms.
#[must_use]
pub const fn cast_usize_to_u64(val: usize) -> u64 {
    const {
        assert!(
            usize::BITS <= 64,
            "platforms with >64-bit usize are unsupported"
        );
    }
    val as u64
}

/// Clamps an `f64` value into `[0, u32::MAX]` safely (mapping `NaN` and
/// `>= u32::MAX as f64` to `u32::MAX`, and values `<= 0.0` to `0`).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn clamp_f64_to_u32(val: f64) -> u32 {
    if val.is_nan() || val >= f64::from(u32::MAX) {
        u32::MAX
    } else if val <= 0.0 {
        0
    } else {
        val as u32
    }
}

/// Computes `ceil(num / denom)` without overflow on `num + denom - 1`.
pub fn how_many_u64(num: u64, denom: u64) -> Result<u64> {
    if denom == 0 {
        return Err(TiffError::InvalidParameter(String::from(
            "divisor must be non-zero",
        )));
    }
    Ok(num.div_ceil(denom))
}

/// Rounds `val` up to the smallest multiple of `align` (`>= val`).
pub fn align_up_u64(val: u64, align: u64) -> Result<u64> {
    if align == 0 {
        return Err(TiffError::InvalidParameter(String::from(
            "alignment must be non-zero",
        )));
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        add64(val, align - rem)
    }
}

/// Validates [`OpenOptions`] fields (such as rejecting non-positive or non-finite
/// `max_compression_ratio`).
pub fn validate_open_options(opts: &OpenOptions) -> Result<()> {
    if let Some(ratio) = opts.max_compression_ratio
        && (!ratio.is_finite() || ratio <= 0.0)
    {
        return Err(TiffError::InvalidParameter(format!(
            "invalid max_compression_ratio {ratio}: must be finite and > 0"
        )));
    }
    Ok(())
}

/// Validates `opts` and constructs an [`AllocTracker`].
pub fn validated_tracker(opts: &OpenOptions) -> Result<AllocTracker> {
    validate_open_options(opts)?;
    Ok(AllocTracker::new(opts))
}

/// Computes `count * elem_size` in bytes with overflow checking.
pub fn checked_array_bytes(count: u64, elem_size: u64) -> Result<u64> {
    multiply64(count, elem_size)
}

/// Computes `count * elem_size`, verifies `tracker.check_single(bytes)`, and
/// returns the checked `usize` allocation length without reserving cumulative budget.
pub fn checked_alloc_size(count: u64, elem_size: u64, tracker: &AllocTracker) -> Result<usize> {
    let bytes = checked_array_bytes(count, elem_size)?;
    tracker.check_single(bytes)?;
    cast_u64_to_usize(bytes)
}

/// Computes `count * elem_size` and reserves the bytes in `tracker`.
pub fn check_alloc_budget(
    tracker: &AllocTracker,
    count: u64,
    elem_size: u64,
) -> Result<AllocReservation<'_>> {
    let bytes = checked_array_bytes(count, elem_size)?;
    tracker.try_alloc(bytes)
}

/// Verifies `max_compression_ratio` for `(compressed, uncompressed)` and
/// reserves `uncompressed` bytes against `tracker`.
pub fn check_decompression_budget(
    tracker: &AllocTracker,
    compressed: u64,
    uncompressed: u64,
) -> Result<AllocReservation<'_>> {
    tracker.check_decompression_ratio(compressed, uncompressed)?;
    tracker.try_alloc(uncompressed)
}

/// Owned byte buffer paired with an RAII [`AllocReservation`] that releases its
/// budget from [`AllocTracker`] when dropped.
#[derive(Debug)]
pub struct BudgetedBuffer<'a> {
    buf: Vec<u8>,
    reservation: AllocReservation<'a>,
}

impl BudgetedBuffer<'_> {
    /// Returns the buffer length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when the buffer length is `0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the number of reserved bytes tracked by [`AllocTracker`].
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// Returns an immutable byte slice view.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Returns a mutable byte slice view.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }
}

impl Deref for BudgetedBuffer<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl DerefMut for BudgetedBuffer<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buf
    }
}

/// Allocates a zero-initialized [`BudgetedBuffer`] of `count * elem_size` bytes
/// after overflow, `AllocTracker`, and fallible `Vec::try_reserve_exact` checks.
pub fn alloc_budgeted_bytes(
    tracker: &AllocTracker,
    count: u64,
    elem_size: u64,
) -> Result<BudgetedBuffer<'_>> {
    let bytes = checked_array_bytes(count, elem_size)?;
    let len = cast_u64_to_usize(bytes)?;
    let reservation = tracker.try_alloc(bytes)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: bytes,
            limit: isize::MAX as u64,
        })?;
    buf.resize(len, 0);
    Ok(BudgetedBuffer { buf, reservation })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_arithmetic_and_overflow_boundaries() {
        assert_eq!(multiply32(6, 7), Ok(42));
        assert_eq!(
            multiply32(u32::MAX, 2),
            Err(TiffError::Overflow("u32 multiplication"))
        );

        assert_eq!(multiply64(0, u64::MAX), Ok(0));
        assert_eq!(multiply64(1 << 20, 1 << 20), Ok(1 << 40));
        assert_eq!(
            multiply64(1 << 40, 1 << 40),
            Err(TiffError::Overflow("u64 multiplication"))
        );

        assert_eq!(add64(u64::MAX - 1, 1), Ok(u64::MAX));
        assert_eq!(add64(u64::MAX, 1), Err(TiffError::Overflow("u64 addition")));

        assert_eq!(multiply_ssize(0, 9), Ok(0));
        assert_eq!(multiply_ssize(7, 9), Ok(63));
        assert_eq!(
            multiply_ssize(-1, 9),
            Err(TiffError::Overflow(
                "negative operand in signed size multiplication"
            ))
        );
        assert_eq!(
            multiply_ssize(7, -1),
            Err(TiffError::Overflow(
                "negative operand in signed size multiplication"
            ))
        );
        assert_eq!(
            multiply_ssize(isize::MAX, 2),
            Err(TiffError::Overflow("isize multiplication"))
        );

        assert_eq!(add_ssize(0, 9), Ok(9));
        assert_eq!(add_ssize(isize::MAX - 1, 1), Ok(isize::MAX));
        assert_eq!(
            add_ssize(-1, 9),
            Err(TiffError::Overflow(
                "negative operand in signed size addition"
            ))
        );
        assert_eq!(
            add_ssize(9, -1),
            Err(TiffError::Overflow(
                "negative operand in signed size addition"
            ))
        );
        assert_eq!(
            add_ssize(isize::MAX, 1),
            Err(TiffError::Overflow("isize addition"))
        );
    }

    #[test]
    fn row_size_bit_offset_casts_and_alignment() {
        assert_eq!(compute_row_size64(0, 3, 8), Ok(0));
        assert_eq!(compute_row_size64(1, 1, 1), Ok(1));
        assert_eq!(compute_row_size64(8, 1, 1), Ok(1));
        assert_eq!(compute_row_size64(9, 1, 1), Ok(2));
        assert_eq!(compute_row_size64(10, 3, 12), Ok(45));
        assert_eq!(
            compute_row_size64(u64::from(u32::MAX), 1, 1),
            Ok(u64::from(u32::MAX).div_ceil(8))
        );
        assert_eq!(
            compute_row_size64(0x1FFF_FFFF, 0xFFFF, 0x8000),
            Ok((0x1FFF_FFFFu64 * 0xFFFF * 0x8000).div_ceil(8))
        );
        assert_eq!(
            compute_row_size64(u64::MAX, 3, 8),
            Err(TiffError::Overflow("u64 multiplication"))
        );

        assert_eq!(compute_bit_offset(5, 3, 16), Ok(240));
        assert_eq!(
            compute_bit_offset(1 << 40, 1 << 20, 16),
            Err(TiffError::Overflow("u64 multiplication"))
        );

        assert_eq!(compute_row_offset(0, 128), Ok(0));
        assert_eq!(
            compute_row_offset(0, -1),
            Err(TiffError::Overflow("negative row_size in row offset"))
        );
        assert_eq!(compute_row_offset(10, 128), Ok(1280));
        assert_eq!(
            compute_row_offset(u32::MAX, isize::MAX),
            Err(TiffError::Overflow("isize multiplication"))
        );

        assert_eq!(cast_u64_to_u32(u64::from(u32::MAX)), Ok(u32::MAX));
        assert_eq!(
            cast_u64_to_u32(u64::from(u32::MAX) + 1),
            Err(TiffError::Overflow("u64 exceeds u32::MAX"))
        );
        assert_eq!(cast_u64_to_usize(1234), Ok(1234));
        assert_eq!(cast_u64_to_isize(isize::MAX as u64), Ok(isize::MAX));
        assert_eq!(
            cast_u64_to_isize((isize::MAX as u64) + 1),
            Err(TiffError::Overflow("u64 exceeds isize::MAX"))
        );
        assert_eq!(cast_usize_to_u32(42), Ok(42));
        assert_eq!(
            cast_usize_to_u32(usize::MAX),
            Err(TiffError::Overflow("usize exceeds u32::MAX"))
        );
        assert_eq!(cast_usize_to_isize(99), Ok(99));
        assert_eq!(
            cast_usize_to_isize(usize::MAX),
            Err(TiffError::Overflow("usize exceeds isize::MAX"))
        );
        assert_eq!(cast_isize_to_usize(99), Ok(99));
        assert_eq!(
            cast_isize_to_usize(-1),
            Err(TiffError::Overflow("negative isize to usize"))
        );
        assert_eq!(cast_usize_to_u64(77), 77);

        assert_eq!(clamp_f64_to_u32(-5.0), 0);
        assert_eq!(clamp_f64_to_u32(f64::NAN), u32::MAX);
        assert_eq!(clamp_f64_to_u32(-f64::NAN), u32::MAX);
        assert_eq!(clamp_f64_to_u32(123.9), 123);
        assert_eq!(clamp_f64_to_u32(1e20), u32::MAX);

        assert_eq!(how_many_u64(0, 8), Ok(0));
        assert_eq!(how_many_u64(u64::MAX, 8), Ok(u64::MAX.div_ceil(8)));
        assert_eq!(
            how_many_u64(1, 0),
            Err(TiffError::InvalidParameter(String::from(
                "divisor must be non-zero"
            )))
        );

        assert_eq!(align_up_u64(0, 2), Ok(0));
        assert_eq!(align_up_u64(5, 2), Ok(6));
        assert_eq!(align_up_u64(8, 4), Ok(8));
        assert_eq!(
            align_up_u64(1, 0),
            Err(TiffError::InvalidParameter(String::from(
                "alignment must be non-zero"
            )))
        );
        assert_eq!(
            align_up_u64(u64::MAX, 4),
            Err(TiffError::Overflow("u64 addition"))
        );
    }

    #[test]
    fn resource_budget_helpers_enforce_limits_and_compression_ratios() {
        for bad_ratio in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -0.5] {
            let bad = OpenOptions {
                max_compression_ratio: Some(bad_ratio),
                ..OpenOptions::default()
            };
            assert!(
                validated_tracker(&bad)
                    .unwrap_err()
                    .to_string()
                    .contains("max_compression_ratio"),
                "expected rejection for max_compression_ratio={bad_ratio}"
            );
        }

        let opts = OpenOptions {
            max_single_mem_alloc: Some(128),
            max_cumulated_mem_alloc: Some(192),
            max_compression_ratio: Some(8.0),
            strip_chop: true,
        };
        let tracker = validated_tracker(&opts).unwrap();

        assert_eq!(checked_alloc_size(16, 8, &tracker), Ok(128));
        assert_eq!(
            checked_alloc_size(16, 9, &tracker),
            Err(TiffError::AllocationLimitExceeded {
                requested: 144,
                limit: 128
            })
        );
        assert_eq!(
            checked_alloc_size(u64::MAX, 2, &tracker),
            Err(TiffError::Overflow("u64 multiplication"))
        );

        let mut buf = alloc_budgeted_bytes(&tracker, 16, 8).unwrap();
        assert_eq!(buf.len(), 128);
        assert!(!buf.is_empty());
        assert_eq!(buf.reserved_bytes(), 128);
        assert_eq!(buf.as_slice().len(), 128);
        buf.as_mut_slice()[0] = 0xAB;
        assert_eq!(buf[0], 0xAB);
        buf[1] = 0xCD;
        assert_eq!(buf.as_slice()[1], 0xCD);
        assert!(!format!("{buf:?}").is_empty());
        assert_eq!(tracker.used_bytes(), 128);

        assert_eq!(
            check_alloc_budget(&tracker, 65, 1).unwrap_err(),
            TiffError::AllocationLimitExceeded {
                requested: 193,
                limit: 192
            }
        );
        let r2 = check_alloc_budget(&tracker, 8, 8).unwrap();
        assert_eq!(tracker.used_bytes(), 192);
        drop(r2);
        drop(buf);
        assert_eq!(tracker.used_bytes(), 0);

        let empty_buf = alloc_budgeted_bytes(&tracker, 0, 8).unwrap();
        assert!(empty_buf.is_empty());

        let decomp_ok = check_decompression_budget(&tracker, 16, 128).unwrap();
        assert_eq!(tracker.used_bytes(), 128);
        drop(decomp_ok);

        assert_eq!(
            check_decompression_budget(&tracker, 10, 81).unwrap_err(),
            TiffError::CompressionBomb {
                actual_ratio: 8.1,
                max_ratio: 8.0
            }
        );
        assert_eq!(
            check_decompression_budget(&tracker, 0, 1).unwrap_err(),
            TiffError::CompressionBomb {
                actual_ratio: f64::INFINITY,
                max_ratio: 8.0
            }
        );
        assert_eq!(
            check_decompression_budget(&tracker, 100, 129).unwrap_err(),
            TiffError::AllocationLimitExceeded {
                requested: 129,
                limit: 128
            }
        );

        let unlimited = validated_tracker(&OpenOptions::default()).unwrap();
        assert_eq!(
            alloc_budgeted_bytes(&unlimited, isize::MAX as u64, 1).unwrap_err(),
            TiffError::AllocationLimitExceeded {
                requested: isize::MAX as u64,
                limit: isize::MAX as u64
            }
        );
        assert!(check_alloc_budget(&tracker, u64::MAX, 2).is_err());
        assert!(alloc_budgeted_bytes(&tracker, u64::MAX, 2).is_err());
        assert!(alloc_budgeted_bytes(&tracker, 256, 1).is_err());
    }
}
