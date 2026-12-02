// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Tightly scoped raw C runtime and POSIX FFI bindings.
//!
//! All direct libc / stdio / POSIX descriptor declarations live exclusively in
//! this module so the crate has zero external `libc` dependency and every raw
//! C boundary is audited in one place.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::ManuallyDrop;

use crate::abi_types::CFile;

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) mod posix_consts {
    use std::ffi::c_int;

    pub(crate) const O_RDONLY: c_int = 0;
    pub(crate) const O_WRONLY: c_int = 1;
    pub(crate) const O_RDWR: c_int = 2;
    pub(crate) const O_CREAT: c_int = 0o100;
    pub(crate) const O_TRUNC: c_int = 0o1000;
    pub(crate) const O_APPEND: c_int = 0o2000;

    pub(crate) const SEEK_SET: c_int = 0;
    pub(crate) const SEEK_CUR: c_int = 1;
    pub(crate) const SEEK_END: c_int = 2;
}

#[cfg(target_os = "macos")]
pub(crate) mod posix_consts {
    use std::ffi::c_int;

    pub(crate) const O_RDONLY: c_int = 0;
    pub(crate) const O_WRONLY: c_int = 1;
    pub(crate) const O_RDWR: c_int = 2;
    pub(crate) const O_APPEND: c_int = 0x0008;
    pub(crate) const O_CREAT: c_int = 0x0200;
    pub(crate) const O_TRUNC: c_int = 0x0400;

    pub(crate) const SEEK_SET: c_int = 0;
    pub(crate) const SEEK_CUR: c_int = 1;
    pub(crate) const SEEK_END: c_int = 2;
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
pub(crate) mod posix_consts {
    use std::ffi::c_int;

    pub(crate) const O_RDONLY: c_int = 0;
    pub(crate) const O_WRONLY: c_int = 1;
    pub(crate) const O_RDWR: c_int = 2;
    pub(crate) const O_APPEND: c_int = 0x0008;
    pub(crate) const O_CREAT: c_int = 0x0200;
    pub(crate) const O_TRUNC: c_int = 0x0400;

    pub(crate) const SEEK_SET: c_int = 0;
    pub(crate) const SEEK_CUR: c_int = 1;
    pub(crate) const SEEK_END: c_int = 2;
}

// SAFETY: Standard C runtime and POSIX I/O functions linked from the host libc.
unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn memset(dest: *mut c_void, c: c_int, n: usize) -> *mut c_void;
    fn memcpy(dest: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
    fn memcmp(s1: *const c_void, s2: *const c_void, n: usize) -> c_int;
    fn fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut CFile) -> usize;
    fn fflush(stream: *mut CFile) -> c_int;

    #[cfg(unix)]
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    #[cfg(unix)]
    fn close(fd: c_int) -> c_int;
    #[cfg(unix)]
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    #[cfg(unix)]
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    #[cfg(unix)]
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;

    #[cfg(windows)]
    fn _read(fd: c_int, buf: *mut c_void, count: u32) -> c_int;
    #[cfg(windows)]
    fn _write(fd: c_int, buf: *const c_void, count: u32) -> c_int;
    #[cfg(windows)]
    fn _lseeki64(fd: c_int, offset: i64, whence: c_int) -> i64;
    #[cfg(windows)]
    fn _close(fd: c_int) -> c_int;
    #[cfg(windows)]
    fn _filelengthi64(fd: c_int) -> i64;
}

/// Allocates `size` bytes via the host C runtime `malloc`.
pub(crate) fn c_malloc(size: usize) -> *mut c_void {
    // SAFETY: `malloc` accepts any byte count `size` (including 0) and returns
    // either null or a valid host C heap allocation.
    unsafe { malloc(size) }
}

/// Allocates zero-initialized array via the host C runtime `calloc`.
pub(crate) fn c_calloc(nmemb: usize, size: usize) -> *mut c_void {
    // SAFETY: `calloc` accepts arbitrary element/size counts and safely checks overflow internally.
    unsafe { calloc(nmemb, size) }
}

/// Reallocates `ptr` to `size` bytes via the host C runtime `realloc`.
///
/// # Safety
///
/// `ptr` must be null or a pointer previously returned by `c_malloc`/`c_calloc`/`c_realloc`
/// that has not yet been freed.
pub(crate) unsafe fn c_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    // SAFETY: Caller guarantees `ptr` is null or a live C runtime heap allocation.
    unsafe { realloc(ptr, size) }
}

/// Frees a pointer via the host C runtime `free`.
///
/// # Safety
///
/// `ptr` must be null or a live pointer previously allocated by `c_malloc`/`c_calloc`/`c_realloc`.
pub(crate) unsafe fn c_free(ptr: *mut c_void) {
    // SAFETY: Caller guarantees `ptr` is null or a live C runtime heap allocation.
    unsafe { free(ptr) };
}

/// Fills `count` bytes at `ptr` with byte value `val`.
///
/// # Safety
///
/// If `count > 0`, `ptr` must be valid for writes of `count` bytes.
pub(crate) unsafe fn c_memset(ptr: *mut c_void, val: c_int, count: usize) {
    if count == 0 {
        return;
    }
    // SAFETY: Caller guarantees `ptr` is valid for writes of `count` bytes.
    unsafe {
        let _ = memset(ptr, val, count);
    }
}

/// Copies `count` non-overlapping bytes from `src` to `dst`.
///
/// # Safety
///
/// If `count > 0`, `src` must be valid for reads of `count` bytes and `dst`
/// must be valid for writes of `count` bytes without overlap.
pub(crate) unsafe fn c_memcpy(dst: *mut c_void, src: *const c_void, count: usize) {
    if count == 0 {
        return;
    }
    // SAFETY: Caller guarantees non-overlapping `src` and `dst` valid for `count` bytes.
    unsafe {
        let _ = memcpy(dst, src, count);
    }
}

/// Compares `count` bytes between `s1` and `s2`.
///
/// # Safety
///
/// If `count > 0`, both `s1` and `s2` must be valid for reads of `count` bytes.
pub(crate) unsafe fn c_memcmp(s1: *const c_void, s2: *const c_void, count: usize) -> c_int {
    if count == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees both `s1` and `s2` are valid for reads of `count` bytes.
    unsafe { memcmp(s1, s2, count) }
}

/// Writes `bytes` to a host `FILE*` stream and flushes it.
///
/// # Safety
///
/// `stream` must be a valid non-null open `FILE*` pointer owned by the host C runtime.
pub(crate) unsafe fn c_fwrite_and_flush(stream: *mut CFile, bytes: &[u8]) {
    if stream.is_null() {
        return;
    }
    if !bytes.is_empty() {
        // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes and `stream` is a live `FILE*`.
        unsafe {
            let _ = fwrite(bytes.as_ptr().cast::<c_void>(), 1, bytes.len(), stream);
        }
    }
    // SAFETY: `stream` is a live `FILE*` pointer.
    unsafe {
        let _ = fflush(stream);
    }
}

/// Writes diagnostic bytes to POSIX descriptor `fd` or stderr on non-Unix.
fn write_fd_bytes(#[cfg_attr(not(unix), allow(unused_variables))] fd: c_int, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    #[cfg(unix)]
    {
        let mut written = 0usize;
        while written < bytes.len() {
            let rem = &bytes[written..];
            // SAFETY: `rem.as_ptr()` is valid for `rem.len()` bytes.
            let n = unsafe { write(fd, rem.as_ptr().cast::<c_void>(), rem.len()) };
            if n <= 0 {
                break;
            }
            written += n.cast_unsigned();
        }
    }
    #[cfg(not(unix))]
    {
        use std::io::Write;
        let _ = std::io::stderr().write_all(bytes);
    }
}

/// Writes diagnostic bytes directly to standard error without relying on platform `stderr` symbols.
pub(crate) fn write_stderr_bytes(bytes: &[u8]) {
    write_fd_bytes(2, bytes);
}

/// Opens a POSIX file descriptor using raw `open(path, flags, mode)`.
#[cfg(unix)]
pub(crate) fn posix_open(path: &CStr, flags: c_int, mode: u32) -> c_int {
    // SAFETY: `path.as_ptr()` is a NUL-terminated C string; `open` accepts `c_int` flags and `c_uint`/`c_int` mode.
    unsafe { open(path.as_ptr(), flags, mode.cast_signed()) }
}

/// Closes a POSIX file descriptor.
#[cfg(unix)]
pub(crate) fn posix_close(fd: c_int) -> c_int {
    // SAFETY: Calling `close` on an integer fd returns -1/EBADF if invalid without UB.
    unsafe { close(fd) }
}

/// Reads up to `buf.len()` bytes from a POSIX file descriptor.
#[cfg(unix)]
pub(crate) fn posix_read(fd: c_int, buf: &mut [u8]) -> isize {
    if buf.is_empty() {
        return 0;
    }
    // SAFETY: `buf.as_mut_ptr()` is valid for writes of `buf.len()` bytes.
    unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) }
}

/// Writes up to `buf.len()` bytes to a POSIX file descriptor.
#[cfg(unix)]
pub(crate) fn posix_write(fd: c_int, buf: &[u8]) -> isize {
    if buf.is_empty() {
        return 0;
    }
    // SAFETY: `buf.as_ptr()` is valid for reads of `buf.len()` bytes.
    unsafe { write(fd, buf.as_ptr().cast::<c_void>(), buf.len()) }
}

/// Seeks a POSIX file descriptor (`whence`: `SEEK_SET`/`SEEK_CUR`/`SEEK_END`).
#[cfg(unix)]
pub(crate) fn posix_lseek(fd: c_int, offset: i64, whence: c_int) -> i64 {
    // SAFETY: `lseek` returns `-1` on invalid descriptor/whence without memory unsafety.
    unsafe { lseek(fd, offset, whence) }
}

/// Queries the size of an open POSIX file descriptor via `fstat` (`File::metadata`)
/// without closing the descriptor or altering its seek offset.
#[cfg(unix)]
pub(crate) fn posix_fd_size(fd: c_int) -> Option<u64> {
    use std::os::unix::io::FromRawFd;
    if fd < 0 {
        return None;
    }
    // SAFETY: `ManuallyDrop` ensures Rust will never close the borrowed `fd`.
    let file = unsafe { ManuallyDrop::new(std::fs::File::from_raw_fd(fd)) };
    file.metadata().ok().map(|meta| meta.len())
}

/// Positionally reads from a POSIX file descriptor via `pread(2)` (`FileExt::read_at`)
/// without changing the kernel file offset.
#[cfg(unix)]
pub(crate) fn posix_pread(fd: c_int, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    use std::os::unix::io::FromRawFd;
    if fd < 0 {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
    }
    if buf.is_empty() {
        return Ok(0);
    }
    // SAFETY: `ManuallyDrop` ensures Rust will never close the borrowed `fd`.
    let file = unsafe { ManuallyDrop::new(std::fs::File::from_raw_fd(fd)) };
    loop {
        match file.read_at(buf, offset) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Closes a Windows C runtime file descriptor (`_close`).
#[cfg(windows)]
pub(crate) fn win_crt_close(fd: c_int) -> c_int {
    // SAFETY: Calling `_close` on a CRT fd returns -1 without UB when invalid.
    unsafe { _close(fd) }
}

/// Reads up to `u32::MAX` bytes from a Windows CRT file descriptor (`_read`).
#[cfg(windows)]
pub(crate) fn win_crt_read(fd: c_int, buf: &mut [u8]) -> isize {
    if fd < 0 || buf.is_empty() {
        return 0;
    }
    let count = u32::try_from(buf.len().min(i32::MAX as usize)).unwrap_or(i32::MAX as u32);
    // SAFETY: `buf.as_mut_ptr()` is writable for `count` bytes.
    unsafe { _read(fd, buf.as_mut_ptr().cast::<c_void>(), count) as isize }
}

/// Writes up to `i32::MAX` bytes to a Windows CRT file descriptor (`_write`).
#[cfg(windows)]
pub(crate) fn win_crt_write(fd: c_int, buf: &[u8]) -> isize {
    if fd < 0 || buf.is_empty() {
        return 0;
    }
    let count = u32::try_from(buf.len().min(i32::MAX as usize)).unwrap_or(i32::MAX as u32);
    // SAFETY: `buf.as_ptr()` is readable for `count` bytes.
    unsafe { _write(fd, buf.as_ptr().cast::<c_void>(), count) as isize }
}

/// Seeks a Windows CRT file descriptor (`_lseeki64`).
#[cfg(windows)]
pub(crate) fn win_crt_lseek(fd: c_int, offset: i64, whence: c_int) -> i64 {
    if fd < 0 {
        return -1;
    }
    // SAFETY: `_lseeki64` validates `fd` and `whence` safely.
    unsafe { _lseeki64(fd, offset, whence) }
}

/// Queries the byte length of a Windows CRT file descriptor (`_filelengthi64`).
#[cfg(windows)]
pub(crate) fn win_crt_fd_size(fd: c_int) -> Option<u64> {
    if fd < 0 {
        return None;
    }
    // SAFETY: `_filelengthi64` returns `-1` on invalid descriptor without closing it.
    let len = unsafe { _filelengthi64(fd) };
    (len >= 0).then(|| len.cast_unsigned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_len_and_invalid_fd_guards() {
        let mut buf = [1u8; 4];
        // SAFETY: Allocates, initializes, resizes, compares, and frees valid host heap buffers.
        unsafe {
            c_memset(std::ptr::null_mut(), 0, 0);
            c_memcpy(std::ptr::null_mut(), std::ptr::null(), 0);
            assert_eq!(c_memcmp(std::ptr::null(), std::ptr::null(), 0), 0);
            c_fwrite_and_flush(std::ptr::null_mut(), b"ignored");
            write_fd_bytes(-1, b"err");
            #[cfg(unix)]
            {
                unsafe extern "C" {
                    fn fdopen(fd: c_int, mode: *const std::ffi::c_char) -> *mut CFile;
                    fn fclose(stream: *mut CFile) -> c_int;
                }
                let devnull = fdopen(
                    posix_open(c"/dev/null", posix_consts::O_WRONLY, 0),
                    c"w".as_ptr(),
                );
                assert!(!devnull.is_null());
                c_fwrite_and_flush(devnull, &[]);
                c_fwrite_and_flush(devnull, b"ok");
                let _ = fclose(devnull);
            }

            let p = c_malloc(8);
            assert!(!p.is_null());
            c_memset(p, 0x41, 8);
            let p2 = c_calloc(2, 4);
            assert!(!p2.is_null());
            c_memcpy(p2, p, 8);
            assert_eq!(c_memcmp(p, p2, 8), 0);
            let p3 = c_realloc(p2, 16);
            assert!(!p3.is_null());
            c_free(p);
            c_free(p3);
        }
        write_stderr_bytes(&[]);
        assert_eq!(posix_read(-1, &mut []), 0);
        assert_eq!(posix_write(-1, &[]), 0);
        assert_eq!(posix_fd_size(-1), None);
        assert_eq!(posix_fd_size(999_999), None);
        let _ = buf[0];
        let _ = posix_read(-1, &mut buf);
        let tpath = std::env::temp_dir().join(format!("ffi_ext_{}.bin", std::process::id()));
        let tc = std::ffi::CString::new(tpath.to_str().unwrap()).unwrap();
        let fd = posix_open(
            &tc,
            posix_consts::O_RDWR | posix_consts::O_CREAT | posix_consts::O_TRUNC,
            0o600,
        );
        assert!(fd >= 0);
        assert_eq!(posix_write(fd, b"abcd"), 4);
        assert_eq!(posix_lseek(fd, 0, posix_consts::SEEK_SET), 0);
        assert_eq!(posix_read(fd, &mut buf), 4);
        assert_eq!(posix_pread(fd, 1, &mut buf[..2]).unwrap(), 2);
        assert_eq!(&buf[..2], b"bc");
        assert_eq!(posix_pread(fd, 0, &mut []).unwrap(), 0);
        assert!(posix_pread(-1, 0, &mut buf).is_err());
        assert_eq!(posix_fd_size(fd), Some(4));
        assert_eq!(posix_close(fd), 0);
        let _ = std::fs::remove_file(tpath);
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let (sock, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
            let _ = posix_fd_size(sock.as_raw_fd());
        }
    }
}
