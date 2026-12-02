// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Memory allocator wrappers and checked integer arithmetic C ABI exports.

use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use crate::abi_types::{Tiff, TmsizeT};
use crate::core_bridge::catch_c;
use crate::errors::emit_tif_error;
use crate::ffi_externs::{c_calloc, c_free, c_malloc, c_memcmp, c_memcpy, c_memset, c_realloc};
use crate::options::tif_max_single_mem_alloc;

fn cstr_or_fallback(ptr: *const c_char, fallback: &str) -> String {
    if ptr.is_null() {
        return fallback.to_owned();
    }
    // SAFETY: Caller guarantees non-null `ptr` is a NUL-terminated C string.
    let s = unsafe { std::ffi::CStr::from_ptr(ptr) };
    s.to_string_lossy().into_owned()
}

fn checked_mul_ssize_inner(
    tif: *mut Tiff,
    first: TmsizeT,
    second: TmsizeT,
    where_str: *const c_char,
    default_loc: &str,
) -> TmsizeT {
    if first <= 0 || second <= 0 {
        if first < 0 || second < 0 {
            let loc = cstr_or_fallback(where_str, default_loc);
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
        }
        return 0;
    }
    let Some(v) = first.checked_mul(second) else {
        let loc = cstr_or_fallback(where_str, default_loc);
        emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
        return 0;
    };
    v
}

fn free_and_null(p: *mut c_void) -> *mut c_void {
    if !p.is_null() {
        // SAFETY: Caller guarantees `p` is a live host C heap allocation.
        unsafe { c_free(p) };
    }
    ptr::null_mut()
}

fn compute_bit_offset_inner(
    _tif: *mut Tiff,
    col: u32,
    spp: u16,
    bps: u16,
    _where_str: *const c_char,
) -> u64 {
    // `u32::MAX * u16::MAX * u16::MAX = 0xFFFD_FFFE_0001_FFFF < u64::MAX`, so overflow is impossible.
    u64::from(col) * u64::from(spp) * u64::from(bps)
}

/// Allocates `s` bytes via the host C heap. Returns null when `s <= 0`.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFmalloc(s: TmsizeT) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if s <= 0 {
            return ptr::null_mut();
        }
        c_malloc(s.cast_unsigned())
    })
}

/// Allocates zero-initialized array of `nmemb * siz` bytes via the host C heap.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFcalloc(nmemb: TmsizeT, siz: TmsizeT) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if nmemb <= 0 || siz <= 0 {
            return ptr::null_mut();
        }
        c_calloc(nmemb.cast_unsigned(), siz.cast_unsigned())
    })
}

/// Resizes a host C allocation `p` to `s` bytes, freeing when `s <= 0`.
///
/// # Safety
///
/// `p` must be null or a live pointer previously allocated by `_TIFFmalloc`/`_TIFFcalloc`/`_TIFFrealloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFrealloc(p: *mut c_void, s: TmsizeT) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if s <= 0 {
            return free_and_null(p);
        }
        // SAFETY: Caller guarantees `p` is null or a live host C heap allocation.
        unsafe { c_realloc(p, s.cast_unsigned()) }
    })
}

/// Frees a host C allocation `p` (no-op for null).
///
/// # Safety
///
/// `p` must be null or a live pointer previously allocated by `_TIFFmalloc`/`_TIFFcalloc`/`_TIFFrealloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFfree(p: *mut c_void) {
    catch_c((), || {
        let _ = free_and_null(p);
    });
}

/// Fills `c` bytes at `p` with byte value `v`.
///
/// # Safety
///
/// If `p` is non-null and `c > 0`, `p` must be valid for writes of `c` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFmemset(p: *mut c_void, v: c_int, c: TmsizeT) {
    catch_c((), || {
        if p.is_null() || c <= 0 {
            return;
        }
        // SAFETY: Caller guarantees `p` is valid for writes of `c` bytes (`c > 0`).
        unsafe { c_memset(p, v, c.cast_unsigned()) };
    });
}

/// Copies `c` bytes from `s` to `d`.
///
/// # Safety
///
/// If `d` and `s` are non-null and `c > 0`, both must be valid for `c` non-overlapping bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFmemcpy(d: *mut c_void, s: *const c_void, c: TmsizeT) {
    catch_c((), || {
        if d.is_null() || s.is_null() || c <= 0 {
            return;
        }
        // SAFETY: Caller guarantees non-overlapping `s` and `d` valid for `c` bytes (`c > 0`).
        unsafe { c_memcpy(d, s, c.cast_unsigned()) };
    });
}

/// Compares `c` bytes between `p1` and `p2`.
///
/// # Safety
///
/// If `p1` and `p2` are non-null and `c > 0`, both must be valid for reads of `c` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFmemcmp(p1: *const c_void, p2: *const c_void, c: TmsizeT) -> c_int {
    catch_c(0, || {
        if p1.is_null() || p2.is_null() || c <= 0 {
            return 0;
        }
        // SAFETY: Caller guarantees `p1` and `p2` are valid for reads of `c` bytes (`c > 0`).
        unsafe { c_memcmp(p1, p2, c.cast_unsigned()) }
    })
}

/// Checked `u32` multiplication returning `0` and emitting an error on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFMultiply32(
    tif: *mut Tiff,
    first: u32,
    second: u32,
    where_str: *const c_char,
) -> u32 {
    catch_c(0, || {
        if let Some(v) = first.checked_mul(second) {
            v
        } else {
            let loc = cstr_or_fallback(where_str, "_TIFFMultiply32");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            0
        }
    })
}

/// Checked `u64` multiplication returning `0` and emitting an error on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFMultiply64(
    tif: *mut Tiff,
    first: u64,
    second: u64,
    where_str: *const c_char,
) -> u64 {
    catch_c(0, || {
        if let Some(v) = first.checked_mul(second) {
            v
        } else {
            let loc = cstr_or_fallback(where_str, "_TIFFMultiply64");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            0
        }
    })
}

/// Checked `u64` addition returning `0` and emitting an error on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFAdd64(
    tif: *mut Tiff,
    first: u64,
    second: u64,
    where_str: *const c_char,
) -> u64 {
    catch_c(0, || {
        if let Some(v) = first.checked_add(second) {
            v
        } else {
            let loc = cstr_or_fallback(where_str, "_TIFFAdd64");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            0
        }
    })
}

/// Checked non-negative `tmsize_t` multiplication returning `0` on negative or overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFMultiplySSize(
    tif: *mut Tiff,
    first: TmsizeT,
    second: TmsizeT,
    where_str: *const c_char,
) -> TmsizeT {
    catch_c(0, || {
        checked_mul_ssize_inner(tif, first, second, where_str, "_TIFFMultiplySSize")
    })
}

/// Checked non-negative `tmsize_t` addition returning `0` on negative or overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFAddSSize(
    tif: *mut Tiff,
    first: TmsizeT,
    second: TmsizeT,
    where_str: *const c_char,
) -> TmsizeT {
    catch_c(0, || {
        if first < 0 || second < 0 {
            let loc = cstr_or_fallback(where_str, "_TIFFAddSSize");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            return 0;
        }
        if let Some(v) = first.checked_add(second) {
            v
        } else {
            let loc = cstr_or_fallback(where_str, "_TIFFAddSSize");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            0
        }
    })
}

/// Casts `u64` to signed `tmsize_t`, returning `0` and emitting an error on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFCastUInt64ToSSize(
    tif: *mut Tiff,
    val: u64,
    module: *const c_char,
) -> TmsizeT {
    catch_c(0, || {
        if let Ok(v) = TmsizeT::try_from(val) {
            v
        } else {
            let loc = cstr_or_fallback(module, "_TIFFCastUInt64ToSSize");
            emit_tif_error(
                tif,
                &loc,
                "Integer overflow: 64-bit value cannot fit in tmsize_t",
                &[],
            );
            0
        }
    })
}

/// Casts `u64` to `u32`, returning `0` and emitting an error on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFCastUInt64ToUInt32(tif: *mut Tiff, val: u64, module: *const c_char) -> u32 {
    catch_c(0, || {
        if let Ok(v) = u32::try_from(val) {
            v
        } else {
            let loc = cstr_or_fallback(module, "_TIFFCastUInt64ToUInt32");
            emit_tif_error(
                tif,
                &loc,
                "Integer overflow: 64-bit value cannot fit in uint32_t",
                &[],
            );
            0
        }
    })
}

/// Checked overflow-safe `malloc(nmemb * elem_size)` respecting `max_single_mem_alloc`.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFCheckMalloc(
    tif: *mut Tiff,
    nmemb: TmsizeT,
    elem_size: TmsizeT,
    what: *const c_char,
) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if nmemb == 0 || elem_size == 0 {
            return ptr::null_mut();
        }
        let what_str = cstr_or_fallback(what, "buffer");
        let bytes = checked_mul_ssize_inner(tif, nmemb, elem_size, what, "_TIFFCheckMalloc");
        if bytes <= 0 {
            return ptr::null_mut();
        }
        if let Some(limit) = tif_max_single_mem_alloc(tif)
            && limit > 0
            && bytes.cast_unsigned() as u64 > limit
        {
            emit_tif_error(
                tif,
                "_TIFFCheckMalloc",
                "Memory limit (%llu bytes) exceeded for %s",
                &[&limit.to_string(), &what_str],
            );
            return ptr::null_mut();
        }
        let out = c_malloc(bytes.cast_unsigned());
        if out.is_null() {
            emit_tif_error(tif, "_TIFFCheckMalloc", "No space for %s", &[&what_str]);
        }
        out
    })
}

/// Checked overflow-safe `realloc(buffer, nmemb * elem_size)` respecting `max_single_mem_alloc`.
///
/// # Safety
///
/// `buffer` must be null or a live host C heap pointer from `_TIFFmalloc`/`_TIFFrealloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _TIFFCheckRealloc(
    tif: *mut Tiff,
    buffer: *mut c_void,
    nmemb: TmsizeT,
    elem_size: TmsizeT,
    what: *const c_char,
) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if nmemb == 0 || elem_size == 0 {
            return free_and_null(buffer);
        }
        let what_str = cstr_or_fallback(what, "buffer");
        let bytes = checked_mul_ssize_inner(tif, nmemb, elem_size, what, "_TIFFCheckRealloc");
        if bytes <= 0 {
            return ptr::null_mut();
        }
        if let Some(limit) = tif_max_single_mem_alloc(tif)
            && limit > 0
            && bytes.cast_unsigned() as u64 > limit
        {
            emit_tif_error(
                tif,
                "_TIFFCheckRealloc",
                "Memory limit (%llu bytes) exceeded for %s",
                &[&limit.to_string(), &what_str],
            );
            return ptr::null_mut();
        }
        // SAFETY: Caller guarantees `buffer` is null or live host C heap allocation.
        let out = unsafe { c_realloc(buffer, bytes.cast_unsigned()) };
        if out.is_null() {
            emit_tif_error(tif, "_TIFFCheckRealloc", "No space for %s", &[&what_str]);
        }
        out
    })
}

/// Computes `rowstride * row` with checked `tmsize_t` arithmetic, returning `0` on negative/overflow.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFComputeRowOffset(
    tif: *mut Tiff,
    rowstride: TmsizeT,
    row: u32,
    where_str: *const c_char,
) -> TmsizeT {
    catch_c(0, || {
        if rowstride < 0 {
            let loc = cstr_or_fallback(where_str, "_TIFFComputeRowOffset");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            return 0;
        }
        if row == 0 || rowstride == 0 {
            return 0;
        }
        #[cfg(target_pointer_width = "32")]
        let Ok(row_s) = TmsizeT::try_from(row) else {
            let loc = cstr_or_fallback(where_str, "_TIFFComputeRowOffset");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            return 0;
        };
        #[cfg(not(target_pointer_width = "32"))]
        #[allow(clippy::cast_possible_wrap)]
        let row_s = row as TmsizeT;
        if let Some(v) = rowstride.checked_mul(row_s) {
            v
        } else {
            let loc = cstr_or_fallback(where_str, "_TIFFComputeRowOffset");
            emit_tif_error(tif, &loc, "Integer overflow in %s", &[&loc]);
            0
        }
    })
}

/// Computes `col * spp * bps` bit offset as `u64`.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFComputeBitOffset(
    tif: *mut Tiff,
    col: u32,
    spp: u16,
    bps: u16,
    where_str: *const c_char,
) -> u64 {
    catch_c(0, || {
        compute_bit_offset_inner(tif, col, spp, bps, where_str)
    })
}

/// Computes `ceil(width * spp * bps / 8)` byte row size as `u64`.
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFComputeRowSize64(
    tif: *mut Tiff,
    width: u32,
    spp: u16,
    bps: u16,
    where_str: *const c_char,
) -> u64 {
    catch_c(0, || {
        let bits = compute_bit_offset_inner(tif, width, spp, bps, where_str);
        bits.div_ceil(8)
    })
}

/// Clamps `f64` to `[0, u32::MAX]`, matching `LibTIFF` (`NaN` / `>= u32::MAX` -> `u32::MAX`, `< 0` -> `0`).
#[unsafe(no_mangle)]
pub extern "C" fn _TIFFClampDoubleToUInt32(val: f64) -> u32 {
    catch_c(u32::MAX, || {
        if val < 0.0 {
            0
        } else if val < f64::from(u32::MAX) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                val as u32
            }
        } else {
            u32::MAX
        }
    })
}
