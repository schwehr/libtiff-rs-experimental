// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Read-only memory-mapped file view backed by OS virtual-memory primitives
//! (`mmap`/`munmap` on Unix; NT 6.1 Win32 `CreateFileMappingW`/`MapViewOfFile` on Windows)
//! with zero external crate dependencies.

use core::fmt;
use core::ptr::NonNull;
use std::fs::File;

/// Read-only memory mapping of a file's contents.
///
/// The mapped byte slice remains valid and immutable for the lifetime of `self`
/// and is unmapped on [`Drop`].
pub struct ReadOnlyMmap {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `ReadOnlyMmap` owns an immutable `PROT_READ` / `FILE_MAP_READ` virtual-memory
// mapping whose backing pointer and length are never mutated until `Drop`.
unsafe impl Send for ReadOnlyMmap {}
// SAFETY: Shared references only expose an immutable `&[u8]` view of read-only mapped pages.
unsafe impl Sync for ReadOnlyMmap {}

impl fmt::Debug for ReadOnlyMmap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadOnlyMmap")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

impl ReadOnlyMmap {
    /// Creates a read-only memory mapping covering `len` bytes of `file` starting at offset `0`.
    ///
    /// Returns `None` if `len == 0`, `len > isize::MAX as u64`, `len` exceeds the current file
    /// length reported by `file.metadata()`, the platform does not support read-only mappings, or
    /// the OS mapping call fails.
    ///
    /// # Safety
    /// The caller must ensure that the backing file is neither truncated below `len` nor mutated
    /// (by this process or any external process) for the entire lifetime of the returned
    /// [`ReadOnlyMmap`]. Violating this precondition can cause `SIGBUS` or undefined behavior when
    /// reading through [`ReadOnlyMmap::as_slice`].
    #[must_use]
    pub unsafe fn from_file(file: &File, len: u64) -> Option<Self> {
        if len == 0 || len > isize::MAX.cast_unsigned() as u64 {
            return None;
        }
        let actual_file_len = file.metadata().ok()?.len();
        if len > actual_file_len {
            return None;
        }
        let map_len = usize::try_from(len).ok()?;
        imp::map_read_only(file, len, map_len).map(|ptr| Self { ptr, len: map_len })
    }

    /// Returns the mapped file bytes as an immutable slice.
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` was returned by a successful OS read-only mapping of `self.len`
        // bytes (`1 <= self.len <= isize::MAX`) and stays valid until `Drop`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        imp::unmap_read_only(self.ptr, self.len);
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod imp {
    use core::ffi::c_void;
    use core::ptr::{self, NonNull};
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut c_void = (-1isize) as *mut c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub(super) fn map_read_only(file: &File, _len_u64: u64, map_len: usize) -> Option<NonNull<u8>> {
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is an open file descriptor borrowed from `file`; `map_len` is in
        // `1..=isize::MAX`; `addr` is null so the kernel selects a fresh private read-only mapping.
        let ptr = unsafe { mmap(ptr::null_mut(), map_len, PROT_READ, MAP_PRIVATE, fd, 0) };
        if ptr == MAP_FAILED || ptr.is_null() {
            return None;
        }
        NonNull::new(ptr.cast::<u8>())
    }

    pub(super) fn unmap_read_only(ptr: NonNull<u8>, len: usize) {
        // SAFETY: `ptr` and `len` were returned by `mmap` in `map_read_only` and have not
        // previously been unmapped.
        let _ = unsafe { munmap(ptr.as_ptr().cast::<c_void>(), len) };
    }
}

#[cfg(windows)]
mod imp {
    use core::ffi::c_void;
    use core::ptr::{self, NonNull};
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    // Only NT 6.1 (Windows 7 / Server 2008 R2) kernel32 APIs are imported so
    // `scripts/check_win2011_imports.py` passes cleanly.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) fn map_read_only(file: &File, len_u64: u64, map_len: usize) -> Option<NonNull<u8>> {
        let handle = file.as_raw_handle();
        let high = (len_u64 >> 32) as u32;
        let low = len_u64 as u32;
        // SAFETY: `handle` is an open Win32 file handle borrowed from `file`; `PAGE_READONLY`
        // creates an anonymous read-only section object sized to `len_u64`.
        let mapping = unsafe {
            CreateFileMappingW(handle, ptr::null(), PAGE_READONLY, high, low, ptr::null())
        };
        if mapping.is_null() {
            return None;
        }
        // SAFETY: `mapping` is a valid non-null section handle and `map_len` bytes are mapped
        // read-only from offset `0`.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, map_len) };
        // SAFETY: `mapping` is closed immediately; Windows keeps the section alive while the
        // mapped view remains open until `UnmapViewOfFile`.
        let _ = unsafe { CloseHandle(mapping) };
        NonNull::new(view.cast::<u8>())
    }

    pub(super) fn unmap_read_only(ptr: NonNull<u8>, _len: usize) {
        // SAFETY: `ptr` is the base address returned by `MapViewOfFile` in `map_read_only`.
        let _ = unsafe { UnmapViewOfFile(ptr.as_ptr().cast::<c_void>()) };
    }
}

#[cfg(not(any(all(unix, target_pointer_width = "64"), windows)))]
mod imp {
    use core::ptr::NonNull;
    use std::fs::File;

    pub(super) fn map_read_only(
        _file: &File,
        _len_u64: u64,
        _map_len: usize,
    ) -> Option<NonNull<u8>> {
        None
    }

    pub(super) fn unmap_read_only(_ptr: NonNull<u8>, _len: usize) {}
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn from_file_validates_bounds_and_maps_safely() {
        let path = std::env::temp_dir().join(format!(
            "tiff_simd_mmap_unit_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let payload = b"0123456789ABCDEF";
        {
            let mut f = File::create(&path).expect("create unit temp file");
            f.write_all(payload).expect("write unit temp file");
        }
        let file = File::open(&path).expect("open unit temp file");

        // SAFETY: Test owns the read-only temp file and does not modify or truncate it while mapped.
        unsafe {
            assert!(ReadOnlyMmap::from_file(&file, 0).is_none());
            assert!(ReadOnlyMmap::from_file(&file, (payload.len() as u64) + 1).is_none());
            assert!(ReadOnlyMmap::from_file(&file, (isize::MAX as u64) + 1).is_none());
            let mmap =
                ReadOnlyMmap::from_file(&file, payload.len() as u64).expect("valid mmap succeeds");
            assert_eq!(mmap.as_slice(), payload);
            assert!(format!("{mmap:?}").contains("ReadOnlyMmap"));
        }

        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            let dir = File::open(std::env::temp_dir()).expect("open temp dir");
            // SAFETY: Directory fd is not modified; `mmap` fails cleanly and returns `None`.
            assert!(unsafe { ReadOnlyMmap::from_file(&dir, 1) }.is_none());
        }

        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
