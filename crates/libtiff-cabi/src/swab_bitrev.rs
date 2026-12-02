// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Byte-swapping and bit-reversal C ABI exports backed by `tiff-simd`.

use std::ffi::c_int;

use tiff_simd::swab::{bit_rev_table, reverse_bits, swab_u16, swab_u32, swab_u64};

use crate::abi_types::TmsizeT;
use crate::core_bridge::catch_c;

/// Byte-swaps `n` contiguous `T`-sized integers at `ptr` via `simd_fn`, handling both
/// naturally aligned pointers (zero-copy) and unaligned C buffers safely.
///
/// # Safety
///
/// `ptr` must be non-null and valid for reads and writes of `n * size_of::<T>()` bytes.
unsafe fn swab_array_with<T: Copy, const CHUNK: usize>(
    ptr: *mut u8,
    n: usize,
    zero: T,
    simd_fn: fn(&mut [T]),
) {
    let elem_size = size_of::<T>();
    let Some(total_bytes) = n.checked_mul(elem_size) else {
        return;
    };
    if total_bytes > isize::MAX.cast_unsigned() {
        return;
    }
    if ptr.cast::<T>().is_aligned() {
        // SAFETY: Alignment was verified above and caller guarantees `n` readable/writable elements.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<T>(), n) };
        simd_fn(slice);
        return;
    }
    let mut scratch = [zero; CHUNK];
    let mut done = 0usize;
    while done < n {
        let take = (n - done).min(CHUNK);
        let byte_off = done * elem_size;
        let byte_len = take * elem_size;
        // SAFETY: `ptr + byte_off` holds `byte_len` valid bytes and `scratch` is stack-allocated.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.add(byte_off),
                scratch.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
        simd_fn(&mut scratch[..take]);
        // SAFETY: Copy byte-swapped elements back to `ptr + byte_off`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                scratch.as_ptr().cast::<u8>(),
                ptr.add(byte_off),
                byte_len,
            );
        }
        done += take;
    }
}

/// Returns a pointer to a 256-byte bit-reversal (or identity) lookup table.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFGetBitRevTable(reversed: c_int) -> *const u8 {
    catch_c(std::ptr::null(), || bit_rev_table(reversed != 0).as_ptr())
}

/// Reverses the bit order of `n` bytes starting at `cp`.
///
/// # Safety
///
/// If `n > 0` and `cp` is non-null, `cp` must be valid for reads and writes of `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReverseBits(cp: *mut u8, n: TmsizeT) {
    catch_c((), || {
        if cp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `cp` is valid for reads and writes of `n` bytes (`n > 0`).
        let slice = unsafe { std::slice::from_raw_parts_mut(cp, n.cast_unsigned()) };
        reverse_bits(slice);
    });
}

/// Byte-swaps a single 16-bit integer in place.
///
/// # Safety
///
/// `wp` must be null or valid for unaligned reads and writes of 2 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabShort(wp: *mut u16) {
    // SAFETY: Caller guarantees `wp` is null or valid for 1 `u16`.
    unsafe { TIFFSwabArrayOfShort(wp, 1) };
}

/// Byte-swaps a single 32-bit integer in place.
///
/// # Safety
///
/// `lp` must be null or valid for unaligned reads and writes of 4 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabLong(lp: *mut u32) {
    // SAFETY: Caller guarantees `lp` is null or valid for 1 `u32`.
    unsafe { TIFFSwabArrayOfLong(lp, 1) };
}

/// Byte-swaps a single 64-bit integer in place.
///
/// # Safety
///
/// `lp` must be null or valid for unaligned reads and writes of 8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabLong8(lp: *mut u64) {
    // SAFETY: Caller guarantees `lp` is null or valid for 1 `u64`.
    unsafe { TIFFSwabArrayOfLong8(lp, 1) };
}

/// Byte-swaps a single 32-bit IEEE float in place.
///
/// # Safety
///
/// `fp` must be null or valid for unaligned reads and writes of 4 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabFloat(fp: *mut f32) {
    // SAFETY: Caller guarantees `fp` is null or valid for 1 `f32`.
    unsafe { TIFFSwabArrayOfFloat(fp, 1) };
}

/// Byte-swaps a single 64-bit IEEE double in place.
///
/// # Safety
///
/// `dp` must be null or valid for unaligned reads and writes of 8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabDouble(dp: *mut f64) {
    // SAFETY: Caller guarantees `dp` is null or valid for 1 `f64`.
    unsafe { TIFFSwabArrayOfDouble(dp, 1) };
}

/// Byte-swaps an array of `n` 16-bit integers in place.
///
/// # Safety
///
/// If `n > 0` and `wp` is non-null, `wp` must be valid for `2 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfShort(wp: *mut u16, n: TmsizeT) {
    catch_c((), || {
        if wp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `wp` is valid for `2 * n` bytes (`n > 0`).
        unsafe { swab_array_with::<u16, 1024>(wp.cast::<u8>(), n.cast_unsigned(), 0, swab_u16) };
    });
}

/// Byte-swaps an array of `n` 24-bit triples in place (`[a, b, c]` -> `[c, b, a]`).
///
/// # Safety
///
/// If `n > 0` and `tp` is non-null, `tp` must be valid for `3 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfTriples(tp: *mut u8, n: TmsizeT) {
    catch_c((), || {
        if tp.is_null() || n <= 0 {
            return;
        }
        let Some(byte_len) = n
            .cast_unsigned()
            .checked_mul(3)
            .filter(|&len| len <= isize::MAX.cast_unsigned())
        else {
            return;
        };
        // SAFETY: Caller guarantees `tp` is valid for `3 * n` bytes (`n > 0`).
        let bytes = unsafe { std::slice::from_raw_parts_mut(tp, byte_len) };
        for chunk in bytes.chunks_exact_mut(3) {
            chunk.swap(0, 2);
        }
    });
}

/// Byte-swaps an array of `n` 32-bit integers in place.
///
/// # Safety
///
/// If `n > 0` and `lp` is non-null, `lp` must be valid for `4 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfLong(lp: *mut u32, n: TmsizeT) {
    catch_c((), || {
        if lp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `lp` is valid for `4 * n` bytes (`n > 0`).
        unsafe { swab_array_with::<u32, 512>(lp.cast::<u8>(), n.cast_unsigned(), 0, swab_u32) };
    });
}

/// Byte-swaps an array of `n` 64-bit integers in place.
///
/// # Safety
///
/// If `n > 0` and `lp` is non-null, `lp` must be valid for `8 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfLong8(lp: *mut u64, n: TmsizeT) {
    catch_c((), || {
        if lp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `lp` is valid for `8 * n` bytes (`n > 0`).
        unsafe { swab_array_with::<u64, 256>(lp.cast::<u8>(), n.cast_unsigned(), 0, swab_u64) };
    });
}

/// Byte-swaps an array of `n` 32-bit floats in place.
///
/// # Safety
///
/// If `n > 0` and `fp` is non-null, `fp` must be valid for `4 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfFloat(fp: *mut f32, n: TmsizeT) {
    catch_c((), || {
        if fp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `fp` is valid for `4 * n` bytes (`n > 0`).
        unsafe { swab_array_with::<u32, 512>(fp.cast::<u8>(), n.cast_unsigned(), 0, swab_u32) };
    });
}

/// Byte-swaps an array of `n` 64-bit doubles in place.
///
/// # Safety
///
/// If `n > 0` and `dp` is non-null, `dp` must be valid for `8 * n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSwabArrayOfDouble(dp: *mut f64, n: TmsizeT) {
    catch_c((), || {
        if dp.is_null() || n <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `dp` is valid for `8 * n` bytes (`n > 0`).
        unsafe { swab_array_with::<u64, 256>(dp.cast::<u8>(), n.cast_unsigned(), 0, swab_u64) };
    });
}
