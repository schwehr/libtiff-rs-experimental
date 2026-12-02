// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Low-level memory allocation helpers and `_gtiff_size` ABI table (`geo_tiffp.h`).

use core::ffi::{c_char, c_void};

use crate::abi_types::{GTIFF_SIZE, GsizeT};
use crate::catch_ffi;
use crate::ffi_externs::{alloc_c_zeroed, c_free, c_realloc, copy_bytes};

/// Byte sizes of `tagtype_t` entries (`0..=11`) exported as `_gtiff_size[]`.
#[unsafe(no_mangle)]
pub static _gtiff_size: [GsizeT; 12] = GTIFF_SIZE;

/// Allocates `size` zero-initialized bytes (`_GTIFcalloc`).
#[unsafe(no_mangle)]
pub extern "C" fn _GTIFcalloc(size: GsizeT) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        let Ok(bytes) = usize::try_from(size) else {
            return core::ptr::null_mut();
        };
        alloc_c_zeroed(bytes)
    })
}

/// Reallocates `ptr` to `size` bytes (`_GTIFrealloc`).
#[unsafe(no_mangle)]
pub extern "C" fn _GTIFrealloc(ptr: *mut c_void, size: GsizeT) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        let Ok(bytes) = usize::try_from(size) else {
            return core::ptr::null_mut();
        };
        c_realloc(ptr, bytes)
    })
}

/// Releases memory allocated by `_GTIFcalloc` or `_GTIFrealloc` (`_GTIFFree`).
#[unsafe(no_mangle)]
pub extern "C" fn _GTIFFree(data: *mut c_void) {
    catch_ffi((), || {
        c_free(data);
    });
}

/// Copies `size` bytes from `src` to `out` (`_GTIFmemcpy`).
#[unsafe(no_mangle)]
pub extern "C" fn _GTIFmemcpy(out: *mut c_void, src: *const c_void, size: GsizeT) {
    catch_ffi((), || {
        if let Ok(bytes) = usize::try_from(size) {
            copy_bytes(out, src, bytes);
        }
    });
}

/// Frees a `LibGeoTIFF`-allocated string or heap buffer (`GTIFFreeMemory`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFFreeMemory(buffer: *mut c_char) {
    catch_ffi((), || {
        c_free(buffer.cast::<c_void>());
    });
}
