// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! C runtime FFI declarations (`malloc`, `calloc`, `realloc`, `free`, and `stdio`)
//! plus checked Rust wrappers used across `libgeotiff-cabi`.

use core::ffi::{CStr, c_char, c_int, c_void};
use std::io::Write as _;

use crate::abi_types::CFile;

// SAFETY: Standard C runtime allocator and stdio functions provided by the host `libc` / CRT.
unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn fgets(s: *mut c_char, size: c_int, stream: *mut CFile) -> *mut c_char;
    fn fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut CFile) -> usize;
    fn fflush(stream: *mut CFile) -> c_int;
}

/// Allocates `bytes` zeroed bytes using the C allocator (`calloc`).
#[must_use]
pub(crate) fn alloc_c_zeroed(bytes: usize) -> *mut c_void {
    // SAFETY: `calloc(1, size)` is thread-safe and returns either null or a zeroed allocation freeable with `free`.
    unsafe { calloc(1, bytes) }
}

/// Allocates `bytes` uninitialized bytes using the C allocator (`malloc`).
#[must_use]
pub(crate) fn alloc_c_uninit(bytes: usize) -> *mut c_void {
    // SAFETY: `malloc(size)` returns null or an allocation valid for `bytes` bytes and freeable with `free`.
    unsafe { malloc(bytes) }
}

/// Resizes a C allocation using `realloc`.
#[must_use]
pub(crate) fn c_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    // SAFETY: Caller passes either null or a live C-allocated pointer; `realloc` returns the resized pointer or null.
    unsafe { realloc(ptr, size) }
}

/// Releases a C allocation using `free` (null-safe no-op).
pub(crate) fn c_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        // SAFETY: `ptr` is non-null and came from the system C allocator (`malloc`/`calloc`/`realloc`).
        unsafe { free(ptr) };
    }
}

fn alloc_c_copied_slice(bytes: &[u8], sanitize_interior_nul: bool) -> *mut c_void {
    let total = bytes.len().saturating_add(1);
    let raw = alloc_c_uninit(total).cast::<u8>();
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `raw` points to a fresh allocation of `bytes.len() + 1` bytes.
    unsafe {
        if sanitize_interior_nul {
            for (i, &b) in bytes.iter().enumerate() {
                raw.add(i).write(if b == 0 { b'?' } else { b });
            }
        } else if !bytes.is_empty() {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), raw, bytes.len());
        }
        raw.add(bytes.len()).write(0);
    }
    raw.cast::<c_void>()
}

/// Allocates a C-owned, NUL-terminated copy of `bytes` (replacing interior NULs with `b'?'`).
#[must_use]
pub(crate) fn alloc_c_bytes_sanitized(bytes: &[u8]) -> *mut c_char {
    alloc_c_copied_slice(bytes, true).cast::<c_char>()
}

/// Allocates a C-owned, NUL-terminated copy of `s` (freeable via `GTIFFreeMemory` / `free`).
#[must_use]
pub(crate) fn alloc_c_str(s: &str) -> *mut c_char {
    alloc_c_bytes_sanitized(s.as_bytes())
}

/// Allocates a C-owned raw byte buffer copied verbatim plus a trailing safety NUL byte.
#[must_use]
pub(crate) fn alloc_c_raw_plus_nul(bytes: &[u8]) -> *mut c_void {
    alloc_c_copied_slice(bytes, false)
}

/// Allocates a C-owned zero-initialized buffer of `bytes.max(1)` bytes copied bytewise
/// from `src` (safe for unaligned C pointers when `bytes > 0`).
///
/// # Safety
/// When `bytes > 0`, `src` must be non-null and readable for `bytes` bytes.
#[must_use]
pub(crate) unsafe fn alloc_c_unaligned_bytes(src: *const u8, bytes: usize) -> *mut c_void {
    let raw = alloc_c_zeroed(bytes.max(1));
    if !raw.is_null() && bytes > 0 {
        // SAFETY: Caller guarantees `src` is readable for `bytes` bytes; `raw` has at least `bytes` allocated.
        unsafe {
            core::ptr::copy_nonoverlapping(src, raw.cast::<u8>(), bytes);
        }
    }
    raw
}

/// Copies `text` bytes into `buf` (sanitizing interior NULs to `b'?'`, always NUL-terminating).
pub(crate) fn write_c_str_bytes(buf: &mut [u8], text: &str) -> *mut c_char {
    debug_assert!(!buf.is_empty());
    let src = text.as_bytes();
    let max_copy = src.len().min(buf.len() - 1);
    for (i, &b) in src[..max_copy].iter().enumerate() {
        buf[i] = if b == 0 { b'?' } else { b };
    }
    buf[max_copy] = 0;
    buf.as_mut_ptr().cast::<c_char>()
}

/// Copies `bytes` bytes from `src` to `dst` when both pointers are non-null and `bytes > 0`.
pub(crate) fn copy_bytes(dst: *mut c_void, src: *const c_void, bytes: usize) {
    if dst.is_null() || src.is_null() || bytes == 0 {
        return;
    }
    // SAFETY: Both `dst` and `src` are non-null; `copy` safely handles potential overlap.
    unsafe {
        core::ptr::copy(src.cast::<u8>(), dst.cast::<u8>(), bytes);
    }
}

/// Reads a nullable C string pointer into an owned UTF-8 `String` (lossy).
#[must_use]
pub(crate) fn cstr_to_string_lossy(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    Some(cstr.to_string_lossy().into_owned())
}

/// Reads a nullable C string pointer as raw bytes (excluding the NUL terminator).
#[must_use]
pub(crate) fn cstr_bytes<'a>(ptr: *const c_char) -> Option<&'a [u8]> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    Some(unsafe { CStr::from_ptr(ptr) }.to_bytes())
}

/// Writes `bytes` to `stream` (or `std::io::stdout()` when `stream` is null) and flushes.
pub(crate) fn write_c_stream(stream: *mut CFile, bytes: &[u8]) -> bool {
    if stream.is_null() {
        let mut out = std::io::stdout().lock();
        return out.write_all(bytes).is_ok() && out.flush().is_ok();
    }
    // SAFETY: `stream` is a non-null `FILE *` and `bytes.as_ptr()` is valid for `bytes.len()` bytes (and 0-byte `fwrite` is a valid no-op).
    let written = unsafe { fwrite(bytes.as_ptr().cast::<c_void>(), 1, bytes.len(), stream) };
    // SAFETY: `stream` is a non-null `FILE *`.
    let _ = unsafe { fflush(stream) };
    written == bytes.len()
}

/// Reads one arbitrary-length line (including any trailing `\n`) from `stream` via `fgets`.
/// Returns `None` on null `stream` or immediate EOF before any byte is read.
pub(crate) fn read_c_line_raw(stream: *mut CFile) -> Option<Vec<u8>> {
    if stream.is_null() {
        return None;
    }
    let mut line = Vec::new();
    let mut chunk = [0_u8; 512];
    loop {
        let buf_len = c_int::try_from(chunk.len()).unwrap_or(512);
        // SAFETY: `chunk` holds 512 writable bytes (`c_int` max) and `stream` is a valid `FILE *`.
        let res = unsafe { fgets(chunk.as_mut_ptr().cast::<c_char>(), buf_len, stream) };
        if res.is_null() {
            return if line.is_empty() { None } else { Some(line) };
        }
        let end = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
        line.extend_from_slice(&chunk[..end]);
        if line.ends_with(b"\n") {
            return Some(line);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        alloc_c_bytes_sanitized, alloc_c_unaligned_bytes, c_free, write_c_str_bytes, write_c_stream,
    };

    #[test]
    fn ffi_extern_helpers_cover_empty_and_interior_nul() {
        let nul_copy = alloc_c_bytes_sanitized(b"a\0b");
        assert!(!nul_copy.is_null());
        c_free(nul_copy.cast());

        let empty_copy = alloc_c_bytes_sanitized(b"");
        assert!(!empty_copy.is_null());
        c_free(empty_copy.cast());

        // SAFETY: Empty read passes `bytes == 0`.
        let empty_arr = unsafe { alloc_c_unaligned_bytes(core::ptr::null(), 0) };
        assert!(!empty_arr.is_null());
        c_free(empty_arr);

        assert!(write_c_stream(core::ptr::null_mut(), b""));

        let mut buf = [0_u8; 8];
        let _ = write_c_str_bytes(&mut buf, "x\0y");
        assert_eq!(&buf[..4], b"x?y\0");
    }
}
