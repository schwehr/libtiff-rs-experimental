// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! C callback, POSIX file-descriptor, and cross-platform `std::fs::File` [`TiffIo`] adapter.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
#[cfg(any(test, not(unix)))]
use std::fs::{File, OpenOptions as FsOpenOptions};
#[cfg(any(test, not(unix)))]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(any(test, not(unix)))]
use std::path::Path;
#[cfg(any(test, not(unix)))]
use std::sync::Arc;
use std::sync::Mutex;

use tiff_simd::mmap::ReadOnlyMmap;

use crate::abi_types::{
    ThandleT, TiffCloseProc, TiffMapFileProc, TiffReadWriteProc, TiffSeekProc, TiffSizeProc,
    TiffUnmapFileProc, TmsizeT, ToffT,
};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{Result, TiffError, TiffIo};
#[cfg(unix)]
use crate::ffi_externs::{
    posix_close, posix_consts, posix_fd_size, posix_lseek, posix_open, posix_pread, posix_read,
    posix_write,
};
#[cfg(windows)]
use crate::ffi_externs::{
    win_crt_close, win_crt_fd_size, win_crt_lseek, win_crt_read, win_crt_write,
};

#[derive(Debug)]
pub(crate) struct ClientIoInner {
    pub(crate) fd: c_int,
    pub(crate) clientdata: ThandleT,
    pub(crate) read_proc: TiffReadWriteProc,
    pub(crate) write_proc: TiffReadWriteProc,
    pub(crate) seek_proc: TiffSeekProc,
    pub(crate) close_proc: TiffCloseProc,
    pub(crate) size_proc: TiffSizeProc,
    pub(crate) map_proc: TiffMapFileProc,
    pub(crate) unmap_proc: TiffUnmapFileProc,
    pub(crate) mapped_base: *mut c_void,
    pub(crate) mapped_size: u64,
    pub(crate) cursor: u64,
    pub(crate) written_end: u64,
    pub(crate) closed: bool,
    pub(crate) is_default_unix_fd: bool,
    #[cfg(any(test, not(unix)))]
    pub(crate) std_file: Option<Arc<Mutex<File>>>,
}

// SAFETY: Access to `ClientIoInner` raw pointers and C callback state is strictly serialized
// behind `CabiIo::inner` (`Mutex`), matching LibTIFF's per-handle single-owner thread safety.
unsafe impl Send for ClientIoInner {}

/// Positional random-access stream wrapping mmap, POSIX/CRT fd procs, `File`, or `TIFFClientOpen` hooks.
#[derive(Debug)]
pub(crate) struct CabiIo {
    inner: Mutex<ClientIoInner>,
    owned_mmap: Option<ReadOnlyMmap>,
}

// SAFETY: All interior mutation and raw handle access go through `self.inner.lock()`.
unsafe impl Sync for CabiIo {}

fn io_err(err: impl std::fmt::Display) -> TiffError {
    TiffError::Io(err.to_string())
}

fn missing_seek_err() -> TiffError {
    TiffError::Io(String::from("missing TIFFSeekProc"))
}

fn missing_rw_err() -> TiffError {
    TiffError::Io(String::from("missing TIFFReadWriteProc"))
}

impl CabiIo {
    #[allow(clippy::too_many_arguments)]
    fn new_with_procs(
        fd: c_int,
        clientdata: ThandleT,
        read_proc: TiffReadWriteProc,
        write_proc: TiffReadWriteProc,
        seek_proc: TiffSeekProc,
        close_proc: TiffCloseProc,
        size_proc: TiffSizeProc,
        map_proc: TiffMapFileProc,
        unmap_proc: TiffUnmapFileProc,
        mapped_base: *mut c_void,
        mapped_size: u64,
        is_default_unix_fd: bool,
        owned_mmap: Option<ReadOnlyMmap>,
    ) -> Self {
        Self {
            inner: Mutex::new(ClientIoInner {
                fd,
                clientdata,
                read_proc,
                write_proc,
                seek_proc,
                close_proc,
                size_proc,
                map_proc,
                unmap_proc,
                mapped_base,
                mapped_size,
                cursor: 0,
                written_end: 0,
                closed: false,
                is_default_unix_fd,
                #[cfg(any(test, not(unix)))]
                std_file: None,
            }),
            owned_mmap,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_client_procs(
        fd: c_int,
        clientdata: ThandleT,
        read_proc: TiffReadWriteProc,
        write_proc: TiffReadWriteProc,
        seek_proc: TiffSeekProc,
        close_proc: TiffCloseProc,
        size_proc: TiffSizeProc,
        map_proc: TiffMapFileProc,
        unmap_proc: TiffUnmapFileProc,
        allow_mmap: bool,
    ) -> Self {
        let mut mapped_base = std::ptr::null_mut();
        let mut mapped_size = 0u64;
        if allow_mmap && let Some(mp) = map_proc {
            let mut base: *mut c_void = std::ptr::null_mut();
            let mut sz: ToffT = 0;
            // SAFETY: Caller provides `map_proc` matching `TIFFMapFileProc` signature.
            let ok = unsafe { mp(clientdata, &raw mut base, &raw mut sz) };
            if ok != 0 && !base.is_null() {
                mapped_base = base;
                mapped_size = sz;
            }
        }
        Self::new_with_procs(
            fd,
            clientdata,
            read_proc,
            write_proc,
            seek_proc,
            close_proc,
            size_proc,
            map_proc,
            unmap_proc,
            mapped_base,
            mapped_size,
            false,
            None,
        )
    }

    #[cfg(unix)]
    pub(crate) fn from_fd_with_mode(fd: c_int, allow_mmap: bool) -> Self {
        use std::mem::ManuallyDrop;
        use std::os::unix::io::FromRawFd;

        let owned_mmap = if allow_mmap && fd >= 0 {
            // SAFETY: `ManuallyDrop` borrows `fd` without closing it; `allow_mmap` is true only
            // for immutable read-only opens (`'r'` / `'rM'`).
            let file = unsafe { ManuallyDrop::new(std::fs::File::from_raw_fd(fd)) };
            file.metadata().ok().and_then(|meta| {
                // SAFETY: File is opened read-only without `'m'`/`'+'`; mapping stays read-only until Drop.
                unsafe { ReadOnlyMmap::from_file(&file, meta.len()) }
            })
        } else {
            None
        };
        let clientdata = (fd as isize) as ThandleT;
        Self::new_with_procs(
            fd,
            clientdata,
            Some(unix_read_proc),
            Some(unix_write_proc),
            Some(unix_seek_proc),
            Some(unix_close_proc),
            Some(unix_size_proc),
            Some(unix_dummy_map_proc),
            Some(unix_dummy_unmap_proc),
            std::ptr::null_mut(),
            0,
            true,
            owned_mmap,
        )
    }

    #[cfg(windows)]
    pub(crate) fn from_fd_with_mode(fd: c_int, _allow_mmap: bool) -> Self {
        let clientdata = (fd as isize) as ThandleT;
        Self::from_client_procs(
            fd,
            clientdata,
            Some(win_crt_read_proc),
            Some(win_crt_write_proc),
            Some(win_crt_seek_proc),
            Some(win_crt_close_proc),
            Some(win_crt_size_proc),
            None,
            None,
            false,
        )
    }

    #[cfg(not(any(unix, windows)))]
    pub(crate) fn from_fd_with_mode(fd: c_int, _allow_mmap: bool) -> Self {
        let clientdata = (fd as isize) as ThandleT;
        Self::from_client_procs(
            fd, clientdata, None, None, None, None, None, None, None, false,
        )
    }

    #[cfg(any(test, not(unix)))]
    pub(crate) fn from_std_file(file: File, allow_mmap: bool) -> Self {
        let owned_mmap = if allow_mmap {
            file.metadata().ok().and_then(|meta| {
                // SAFETY: `allow_mmap` is true only for immutable read-only opens.
                unsafe { ReadOnlyMmap::from_file(&file, meta.len()) }
            })
        } else {
            None
        };
        Self {
            inner: Mutex::new(ClientIoInner {
                fd: -1,
                clientdata: std::ptr::null_mut(),
                read_proc: None,
                write_proc: None,
                seek_proc: None,
                close_proc: None,
                size_proc: None,
                map_proc: None,
                unmap_proc: None,
                mapped_base: std::ptr::null_mut(),
                mapped_size: 0,
                cursor: 0,
                written_end: 0,
                closed: false,
                is_default_unix_fd: false,
                std_file: Some(Arc::new(Mutex::new(file))),
            }),
            owned_mmap,
        }
    }

    pub(crate) fn fd(&self) -> c_int {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fd
    }

    pub(crate) fn set_fd(&self, fd: c_int) -> c_int {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.fd;
        guard.fd = fd;
        prev
    }

    pub(crate) fn clientdata(&self) -> ThandleT {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clientdata
    }

    pub(crate) fn set_clientdata(&self, data: ThandleT) -> ThandleT {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.clientdata;
        guard.clientdata = data;
        prev
    }

    pub(crate) fn read_proc(&self) -> TiffReadWriteProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .read_proc
    }

    pub(crate) fn write_proc(&self) -> TiffReadWriteProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .write_proc
    }

    pub(crate) fn seek_proc(&self) -> TiffSeekProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .seek_proc
    }

    pub(crate) fn close_proc(&self) -> TiffCloseProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .close_proc
    }

    pub(crate) fn size_proc(&self) -> TiffSizeProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .size_proc
    }

    pub(crate) fn map_proc(&self) -> TiffMapFileProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map_proc
    }

    pub(crate) fn unmap_proc(&self) -> TiffUnmapFileProc {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unmap_proc
    }

    fn unmap_locked(guard: &mut ClientIoInner) {
        if !guard.mapped_base.is_null() {
            if let Some(unmap) = guard.unmap_proc {
                // SAFETY: `mapped_base` and `mapped_size` were returned by `map_proc`.
                unsafe { unmap(guard.clientdata, guard.mapped_base, guard.mapped_size) };
            }
            guard.mapped_base = std::ptr::null_mut();
            guard.mapped_size = 0;
        }
    }

    pub(crate) fn unmap_stream(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::unmap_locked(&mut guard);
    }

    fn close_locked(guard: &mut ClientIoInner) {
        if guard.closed {
            return;
        }
        guard.closed = true;
        Self::unmap_locked(guard);
        #[cfg(any(test, not(unix)))]
        {
            guard.std_file = None;
        }
        if let Some(close) = guard.close_proc {
            // SAFETY: Caller registered `close_proc` matching `TIFFCloseProc`.
            let _ = unsafe { close(guard.clientdata) };
        }
    }

    #[cfg(test)]
    pub(crate) fn close_stream(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::close_locked(&mut guard);
    }

    pub(crate) fn close_stream_owned(mut self) {
        // Unmap before closing the backing fd, matching libtiff's cleanup order,
        // and access `Mutex` exclusively via `get_mut` without locking.
        drop(self.owned_mmap.take());
        let inner = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::close_locked(inner);
    }

    /// Writes `buf` at exact `offset` through whichever stream backing is active.
    pub(crate) fn write_bytes_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end_off = offset
            .checked_add(buf.len() as u64)
            .ok_or(TiffError::Overflow("write cursor overflow"))?;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        #[cfg(any(test, not(unix)))]
        if let Some(ref std_file) = guard.std_file {
            {
                let mut file = std_file
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                file.seek(SeekFrom::Start(offset)).map_err(io_err)?;
                file.write_all(buf).map_err(io_err)?;
            }
            guard.cursor = end_off;
            guard.written_end = guard.written_end.max(guard.cursor);
            return Ok(());
        }

        let seek = guard.seek_proc.ok_or_else(missing_seek_err)?;
        let write = guard.write_proc.ok_or_else(missing_rw_err)?;

        // SAFETY: `seek` is a valid C `TIFFSeekProc`.
        let sought = unsafe { seek(guard.clientdata, offset, 0) };
        if sought == u64::MAX {
            return Err(TiffError::Io(format!("seek to offset {offset} failed")));
        }

        let mut done = 0usize;
        while done < buf.len() {
            let rem = &buf[done..];
            let chunk_len = TmsizeT::try_from(rem.len()).unwrap_or(TmsizeT::MAX);
            // SAFETY: `rem.as_ptr()` is valid for reads of `chunk_len` bytes; `TIFFReadWriteProc` takes `*mut c_void` even on writes.
            let wrote = unsafe {
                write(
                    guard.clientdata,
                    rem.as_ptr().cast_mut().cast::<c_void>(),
                    chunk_len,
                )
            };
            if wrote <= 0 || wrote > chunk_len {
                return Err(TiffError::Io(format!(
                    "write failed at offset {offset}: wrote {done} of {}",
                    buf.len()
                )));
            }
            done += wrote.cast_unsigned();
        }
        guard.cursor = end_off;
        guard.written_end = guard.written_end.max(guard.cursor);
        Ok(())
    }

    /// Flushes buffered `std::fs::File` output when backed by a host `File`.
    #[cfg_attr(all(not(test), unix), allow(clippy::unused_self))]
    pub(crate) fn flush_stream(&self) {
        #[cfg(any(test, not(unix)))]
        {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(ref std_file) = guard.std_file {
                let mut file = std_file
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = file.flush();
            }
        }
    }
}

impl Drop for CabiIo {
    fn drop(&mut self) {
        let inner = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::unmap_locked(inner);
        self.owned_mmap = None;
    }
}

impl CabiIo {
    /// Returns the read-only memory-mapped byte slice without locking, if active.
    #[inline]
    pub(crate) fn mapped_bytes(&self) -> Option<&[u8]> {
        self.owned_mmap.as_ref().map(ReadOnlyMmap::as_slice)
    }
}

impl TiffIo for CabiIo {
    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let mmap = self.owned_mmap.as_ref()?;
        #[cfg(target_pointer_width = "64")]
        #[allow(clippy::cast_possible_truncation)]
        let start = offset as usize;
        #[cfg(not(target_pointer_width = "64"))]
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        mmap.as_slice().get(start..end)
    }

    fn set_mmap_enabled(&mut self, enabled: bool) {
        if !enabled {
            self.owned_mmap = None;
            self.unmap_stream();
        }
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        // Read small file-header probes at offset 0 via pread rather than faulting page 0
        // of `owned_mmap`, avoiding kernel PTE setup/teardown overhead on open-only workloads
        // whose IFD sits later in the file.
        #[cfg(unix)]
        if offset == 0 && buf.len() <= 16 && self.owned_mmap.is_some() {
            let guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.fd >= 0
                && let Ok(n) = crate::ffi_externs::posix_pread(guard.fd, 0, buf)
                && n == buf.len()
            {
                return Ok(());
            }
        }
        let end_off = offset
            .checked_add(buf.len() as u64)
            .ok_or(TiffError::Overflow("read cursor overflow"))?;
        if let Some(src) = self.mapped_slice(offset, buf.len()) {
            buf.copy_from_slice(src);
            return Ok(());
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.mapped_base.is_null() && end_off <= guard.mapped_size {
            #[cfg(not(target_pointer_width = "64"))]
            let off_usize = usize::try_from(offset)
                .map_err(|_| TiffError::Overflow("mapped offset exceeds usize"))?;
            #[cfg(target_pointer_width = "64")]
            #[allow(clippy::cast_possible_truncation)]
            let off_usize = offset as usize;
            // SAFETY: `mapped_base` was returned by `map_proc` for `mapped_size` bytes and `offset + len <= mapped_size`.
            let src = unsafe {
                std::slice::from_raw_parts(guard.mapped_base.cast::<u8>().add(off_usize), buf.len())
            };
            buf.copy_from_slice(src);
            return Ok(());
        }

        #[cfg(any(test, not(unix)))]
        if let Some(ref std_file) = guard.std_file {
            {
                let mut file = std_file
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                file.seek(SeekFrom::Start(offset)).map_err(io_err)?;
                file.read_exact(buf).map_err(io_err)?;
            }
            guard.cursor = end_off;
            return Ok(());
        }

        #[cfg(unix)]
        if guard.is_default_unix_fd && guard.fd >= 0 {
            let mut done = 0usize;
            while done < buf.len() {
                let cur_off = offset + (done as u64);
                let got = posix_pread(guard.fd, cur_off, &mut buf[done..]).map_err(io_err)?;
                if got == 0 {
                    return Err(TiffError::Io(format!(
                        "short read at offset {offset}: wanted {}, got {done}",
                        buf.len()
                    )));
                }
                done += got;
            }
            guard.cursor = end_off;
            return Ok(());
        }

        let seek = guard.seek_proc.ok_or_else(missing_seek_err)?;
        let read = guard.read_proc.ok_or_else(missing_rw_err)?;

        // SAFETY: `seek` is a valid C `TIFFSeekProc`.
        let sought = unsafe { seek(guard.clientdata, offset, 0) };
        if sought == u64::MAX {
            return Err(TiffError::Io(format!("seek to offset {offset} failed")));
        }

        let mut done = 0usize;
        while done < buf.len() {
            let rem = &mut buf[done..];
            let chunk_len = TmsizeT::try_from(rem.len()).unwrap_or(TmsizeT::MAX);
            // SAFETY: `rem.as_mut_ptr()` is valid for writes of `chunk_len` bytes.
            let got = unsafe {
                read(
                    guard.clientdata,
                    rem.as_mut_ptr().cast::<c_void>(),
                    chunk_len,
                )
            };
            if got <= 0 || got > chunk_len {
                return Err(TiffError::Io(format!(
                    "short read at offset {offset}: wanted {}, got {done}",
                    buf.len()
                )));
            }
            done += got.cast_unsigned();
        }
        guard.cursor = end_off;
        Ok(())
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        self.write_bytes_at(offset, buf)
    }

    fn len(&self) -> Result<u64> {
        if let Some(ref mmap) = self.owned_mmap {
            return Ok(mmap.as_slice().len() as u64);
        }
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.mapped_base.is_null() {
            return Ok(guard.mapped_size);
        }
        #[cfg(any(test, not(unix)))]
        if let Some(ref std_file) = guard.std_file {
            let file = std_file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let meta_len = file.metadata().map_err(io_err)?.len();
            return Ok(meta_len.max(guard.written_end));
        }
        let mut size_from_proc = None;
        if let Some(size_proc) = guard.size_proc {
            // SAFETY: Caller supplied `size_proc` matching `TIFFSizeProc`.
            let sz = unsafe { size_proc(guard.clientdata) };
            if sz != u64::MAX {
                if guard.fd >= 0 || (sz > 0 && sz >= guard.written_end) {
                    return Ok(sz);
                }
                size_from_proc = Some(sz);
            }
        }
        if let Some(seek) = guard.seek_proc {
            // SAFETY: Query current stream offset via `SEEK_CUR (1)`.
            let cur = unsafe { seek(guard.clientdata, 0, 1) };
            // SAFETY: Probe stream end offset via `SEEK_END (2)`.
            let end = unsafe { seek(guard.clientdata, 0, 2) };
            let restore = if cur == u64::MAX { guard.cursor } else { cur };
            if restore != end {
                // SAFETY: Restore previous stream offset via `SEEK_SET (0)`.
                let _ = unsafe { seek(guard.clientdata, restore, 0) };
            }
            if end != u64::MAX {
                return Ok(end.max(guard.written_end));
            }
        }
        if let Some(sz) = size_from_proc {
            return Ok(sz.max(guard.written_end));
        }
        Err(TiffError::Io(String::from(
            "unable to determine stream length",
        )))
    }

    fn append_aligned(&mut self, buf: &[u8]) -> Result<u64> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        #[cfg(any(test, not(unix)))]
        if let Some(ref std_file) = guard.std_file {
            let (end, new_cur) = {
                let mut file = std_file
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut end = file.seek(SeekFrom::End(0)).map_err(io_err)?;
                if (end & 1) != 0 {
                    file.write_all(&[0u8]).map_err(io_err)?;
                    end += 1;
                }
                let new_cur = end
                    .checked_add(buf.len() as u64)
                    .ok_or(TiffError::Overflow("append cursor overflow"))?;
                file.write_all(buf).map_err(io_err)?;
                (end, new_cur)
            };
            guard.cursor = new_cur;
            guard.written_end = guard.written_end.max(guard.cursor);
            return Ok(end);
        }

        let seek = guard.seek_proc.ok_or_else(missing_seek_err)?;
        let write = guard.write_proc.ok_or_else(missing_rw_err)?;
        // SAFETY: `seek` is a valid C `TIFFSeekProc`; `whence = 2` is `SEEK_END`, matching C `TIFFAppendToStrip`.
        let mut end = unsafe { seek(guard.clientdata, 0, 2) };
        if end == u64::MAX {
            return Err(TiffError::Io(String::from("seek to SEEK_END failed")));
        }
        if (end & 1) != 0 {
            let mut pad = 0u8;
            // SAFETY: 1-byte pad buffer is valid for `TIFFReadWriteProc`.
            let wrote_pad = unsafe { write(guard.clientdata, (&raw mut pad).cast::<c_void>(), 1) };
            if wrote_pad != 1 {
                return Err(TiffError::Io(String::from("alignment pad write failed")));
            }
            end += 1;
        }
        let end_off = end
            .checked_add(buf.len() as u64)
            .ok_or(TiffError::Overflow("append cursor overflow"))?;
        let mut done = 0usize;
        while done < buf.len() {
            let rem = &buf[done..];
            let chunk_len = TmsizeT::try_from(rem.len()).unwrap_or(TmsizeT::MAX);
            // SAFETY: `rem.as_ptr()` is valid for reads of `chunk_len` bytes.
            let wrote = unsafe {
                write(
                    guard.clientdata,
                    rem.as_ptr().cast_mut().cast::<c_void>(),
                    chunk_len,
                )
            };
            if wrote <= 0 || wrote > chunk_len {
                return Err(TiffError::Io(format!(
                    "append write failed at offset {end}: wrote {done} of {}",
                    buf.len()
                )));
            }
            done += wrote.cast_unsigned();
        }
        guard.cursor = end_off;
        guard.written_end = guard.written_end.max(guard.cursor);
        Ok(end)
    }

    fn truncate(&mut self, _len: u64) -> Result<()> {
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(unix)]
unsafe extern "C" fn unix_read_proc(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    catch_c(-1, || {
        if buf.is_null() || size <= 0 {
            return 0;
        }
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        // SAFETY: Caller guarantees `buf` is valid for writes of `size` bytes (`size > 0`).
        let slice =
            unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), size.cast_unsigned()) };
        posix_read(raw_fd, slice) as TmsizeT
    })
}

#[cfg(unix)]
unsafe extern "C" fn unix_write_proc(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    catch_c(-1, || {
        if buf.is_null() || size <= 0 {
            return 0;
        }
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        // SAFETY: Caller guarantees `buf` is valid for reads of `size` bytes (`size > 0`).
        let slice = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), size.cast_unsigned()) };
        posix_write(raw_fd, slice) as TmsizeT
    })
}

#[cfg(unix)]
unsafe extern "C" fn unix_seek_proc(fd: ThandleT, off: ToffT, whence: c_int) -> ToffT {
    catch_c(u64::MAX, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return u64::MAX;
        };
        let Ok(signed_off) = i64::try_from(off) else {
            return u64::MAX;
        };
        let pos = posix_lseek(raw_fd, signed_off, whence);
        if pos < 0 {
            u64::MAX
        } else {
            pos.cast_unsigned()
        }
    })
}

#[cfg(unix)]
unsafe extern "C" fn unix_close_proc(fd: ThandleT) -> c_int {
    catch_c(-1, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        posix_close(raw_fd)
    })
}

#[cfg(unix)]
unsafe extern "C" fn unix_size_proc(fd: ThandleT) -> ToffT {
    catch_c(u64::MAX, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return u64::MAX;
        };
        posix_fd_size(raw_fd).unwrap_or(u64::MAX)
    })
}

#[cfg(unix)]
unsafe extern "C" fn unix_dummy_map_proc(
    _fd: ThandleT,
    _base: *mut *mut c_void,
    _size: *mut ToffT,
) -> c_int {
    0
}

#[cfg(unix)]
unsafe extern "C" fn unix_dummy_unmap_proc(_fd: ThandleT, _base: *mut c_void, _size: ToffT) {}

/// Opens a file descriptor on Unix using `LibTIFF`'s C mode string rules.
#[cfg(unix)]
pub(crate) fn open_unix_path(path: &CStr, mode: &str) -> std::result::Result<c_int, String> {
    let flags = match mode.as_bytes().first().copied() {
        Some(b'r') => {
            if mode.contains('+') {
                posix_consts::O_RDWR
            } else {
                posix_consts::O_RDONLY
            }
        }
        Some(b'w') => posix_consts::O_RDWR | posix_consts::O_CREAT | posix_consts::O_TRUNC,
        Some(b'a') => posix_consts::O_RDWR | posix_consts::O_CREAT,
        _ => return Err(format!("invalid TIFFOpen mode `{mode}`")),
    };
    let fd = posix_open(path, flags, 0o666);
    if fd < 0 {
        let name = path.to_string_lossy();
        return Err(format!("{name}: Cannot open"));
    }
    Ok(fd)
}

/// Opens a file on non-Unix targets (and tests) using `LibTIFF`'s C mode string rules.
#[cfg(any(test, not(unix)))]
pub(crate) fn open_std_file_with_mode(
    path: &Path,
    mode: &str,
) -> std::result::Result<File, String> {
    let mut opts = FsOpenOptions::new();
    match mode.as_bytes().first().copied() {
        Some(b'r') => {
            opts.read(true).write(mode.contains('+'));
        }
        Some(b'w') => {
            opts.read(true).write(true).create(true).truncate(true);
        }
        Some(b'a') => {
            opts.read(true).write(true).create(true);
        }
        _ => return Err(format!("invalid TIFFOpen mode `{mode}`")),
    }
    opts.open(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(windows)]
unsafe extern "C" fn win_crt_read_proc(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    catch_c(-1, || {
        if buf.is_null() || size <= 0 {
            return 0;
        }
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        // SAFETY: Caller guarantees `buf` is valid for writes of `size` bytes (`size > 0`).
        let slice =
            unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), size.cast_unsigned()) };
        win_crt_read(raw_fd, slice) as TmsizeT
    })
}

#[cfg(windows)]
unsafe extern "C" fn win_crt_write_proc(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    catch_c(-1, || {
        if buf.is_null() || size <= 0 {
            return 0;
        }
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        // SAFETY: Caller guarantees `buf` is valid for reads of `size` bytes (`size > 0`).
        let slice = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), size.cast_unsigned()) };
        win_crt_write(raw_fd, slice) as TmsizeT
    })
}

#[cfg(windows)]
unsafe extern "C" fn win_crt_seek_proc(fd: ThandleT, off: ToffT, whence: c_int) -> ToffT {
    catch_c(u64::MAX, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return u64::MAX;
        };
        let Ok(signed_off) = i64::try_from(off) else {
            return u64::MAX;
        };
        let pos = win_crt_lseek(raw_fd, signed_off, whence);
        if pos < 0 {
            u64::MAX
        } else {
            pos.cast_unsigned()
        }
    })
}

#[cfg(windows)]
unsafe extern "C" fn win_crt_close_proc(fd: ThandleT) -> c_int {
    catch_c(-1, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return -1;
        };
        win_crt_close(raw_fd)
    })
}

#[cfg(windows)]
unsafe extern "C" fn win_crt_size_proc(fd: ThandleT) -> ToffT {
    catch_c(u64::MAX, || {
        let Ok(raw_fd) = c_int::try_from(fd as isize) else {
            return u64::MAX;
        };
        win_crt_fd_size(raw_fd).unwrap_or(u64::MAX)
    })
}

/// Converts a C `*const c_char` into a Rust `String`, returning `None` for null.
///
/// # Safety
///
/// `ptr` must be null or a valid NUL-terminated C string.
pub(crate) unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Converts a Rust string slice into a `CString`, truncating at any interior NUL.
pub(crate) fn to_cstring_lossy(s: &str) -> CString {
    if let Ok(c) = CString::new(s) {
        c
    } else {
        let clean: Vec<u8> = s.bytes().take_while(|&b| b != 0).collect();
        CString::new(clean).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    static MAP_FAIL: AtomicBool = AtomicBool::new(false);
    static SEEK_FAIL: AtomicBool = AtomicBool::new(false);
    static SHORT_RW: AtomicBool = AtomicBool::new(false);
    static MAP_BUF: [u8; 4] = [1, 2, 3, 4];

    // SAFETY: Test C callbacks return deterministic test buffers/errors without touching pointers unsafely.
    unsafe extern "C" fn test_map(_h: ThandleT, base: *mut *mut c_void, sz: *mut ToffT) -> c_int {
        if MAP_FAIL.load(Ordering::Relaxed) {
            return 0;
        }
        // SAFETY: Test passes valid `base` and `sz` out-pointers.
        unsafe {
            *base = MAP_BUF.as_ptr().cast_mut().cast();
            *sz = MAP_BUF.len() as ToffT;
        }
        1
    }

    // SAFETY: Test C unmap callback no-op.
    unsafe extern "C" fn test_unmap(_h: ThandleT, _b: *mut c_void, _s: ToffT) {}

    // SAFETY: Test C seek callback returns `off` or `u64::MAX` / `8` on `SEEK_END`.
    unsafe extern "C" fn test_seek(_h: ThandleT, off: ToffT, whence: c_int) -> ToffT {
        if SEEK_FAIL.load(Ordering::Relaxed) {
            return u64::MAX;
        }
        if whence == 2 { 8 } else { off }
    }

    // SAFETY: Test C read callback fills buffer or returns `0` when `SHORT_RW` is set.
    unsafe extern "C" fn test_read(_h: ThandleT, buf: *mut c_void, sz: TmsizeT) -> TmsizeT {
        if SHORT_RW.load(Ordering::Relaxed) {
            return 0;
        }
        let n = usize::try_from(sz.max(0)).unwrap_or(0);
        if !buf.is_null() {
            // SAFETY: Caller passes writable `buf` of `sz` bytes.
            unsafe { std::ptr::write_bytes(buf.cast::<u8>(), 0x5A, n) };
        }
        sz
    }

    // SAFETY: Test C write callback accepts `sz` or returns `0` when `SHORT_RW` is set.
    unsafe extern "C" fn test_write(_h: ThandleT, _buf: *mut c_void, sz: TmsizeT) -> TmsizeT {
        if SHORT_RW.load(Ordering::Relaxed) {
            return 0;
        }
        sz
    }

    // SAFETY: Test C close callback returns `0`.
    unsafe extern "C" fn test_close(_h: ThandleT) -> c_int {
        0
    }

    // SAFETY: Test C size callback returns `u64::MAX` to exercise seek fallback.
    unsafe extern "C" fn test_hide_size(_h: ThandleT) -> ToffT {
        u64::MAX
    }

    #[test]
    fn io_adapter_edge_and_error_paths() {
        MAP_FAIL.store(false, Ordering::Relaxed);
        SEEK_FAIL.store(false, Ordering::Relaxed);
        SHORT_RW.store(false, Ordering::Relaxed);

        let mut mapped_io = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            Some(test_read),
            Some(test_write),
            Some(test_seek),
            Some(test_close),
            Some(test_hide_size),
            Some(test_map),
            Some(test_unmap),
            true,
        );
        let mut rbuf = [0u8; 4];
        assert!(mapped_io.read_at(0, &mut rbuf).is_ok());
        assert_eq!(rbuf, [1, 2, 3, 4]);
        assert!(mapped_io.read_at(4, &mut rbuf).is_ok());
        assert_eq!(rbuf, [0x5A; 4]);
        assert!(mapped_io.write_at(0, b"ab").is_ok());
        assert_eq!(mapped_io.len().unwrap(), 4);
        assert!(mapped_io.read_at(0, &mut []).is_ok());
        assert!(mapped_io.write_at(0, &[]).is_ok());
        SHORT_RW.store(true, Ordering::Relaxed);
        assert!(mapped_io.read_at(4, &mut rbuf).is_err());
        assert!(mapped_io.write_at(0, b"ab").is_err());
        SHORT_RW.store(false, Ordering::Relaxed);
        SEEK_FAIL.store(true, Ordering::Relaxed);
        assert!(mapped_io.read_at(4, &mut rbuf).is_err());
        assert!(mapped_io.write_at(0, b"ab").is_err());
        SEEK_FAIL.store(false, Ordering::Relaxed);
        mapped_io.close_stream();

        let rw_io = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            Some(test_read),
            Some(test_write),
            Some(test_seek),
            Some(test_close),
            Some(test_hide_size),
            None,
            None,
            false,
        );
        assert_eq!(rw_io.len().unwrap(), 8);
        SEEK_FAIL.store(true, Ordering::Relaxed);
        assert!(rw_io.len().is_err());
        SEEK_FAIL.store(false, Ordering::Relaxed);

        MAP_FAIL.store(true, Ordering::Relaxed);
        let mut none_io = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            None,
            None,
            None,
            None,
            None,
            Some(test_map),
            None,
            true,
        );
        assert!(none_io.read_at(0, &mut rbuf).is_err());
        assert!(none_io.write_at(0, b"a").is_err());
        assert!(none_io.len().is_err());
        MAP_FAIL.store(false, Ordering::Relaxed);
        // SAFETY: Passing null buffer exercises the early `!buf.is_null()` false branch safely.
        assert_eq!(
            unsafe { test_read((-1isize) as ThandleT, std::ptr::null_mut(), 4) },
            4
        );
        let mapped_no_unmap = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            Some(test_read),
            None,
            None,
            None,
            None,
            Some(test_map),
            None,
            true,
        );
        assert!(mapped_no_unmap.read_at(0, &mut rbuf).is_ok());
        mapped_no_unmap.close_stream();
        let mut no_rw_io = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            None,
            None,
            Some(test_seek),
            None,
            None,
            None,
            None,
            false,
        );
        assert!(no_rw_io.read_at(0, &mut rbuf).is_err());
        assert!(no_rw_io.write_at(0, b"a").is_err());

        let apath = std::env::temp_dir().join(format!("cabi_io_append_{}.tif", std::process::id()));
        let acpath = to_cstring_lossy(apath.to_str().unwrap_or("/tmp/a.tif"));
        let afd = open_unix_path(&acpath, "a").unwrap();
        // SAFETY: `afd` is an open read/write file descriptor from `open_unix_path("a")`.
        unsafe {
            let h = (afd as isize) as ThandleT;
            let mut wdata = [0x42u8; 4];
            assert_eq!(unix_write_proc(h, wdata.as_mut_ptr().cast(), 4), 4);
            assert_eq!(unix_seek_proc(h, 0, 0), 0);
            let mut rdata = [0u8; 4];
            assert_eq!(unix_read_proc(h, rdata.as_mut_ptr().cast(), 4), 4);
            assert_eq!(rdata, [0x42u8; 4]);
            assert_eq!(unix_size_proc(h), 4);
            assert_eq!(unix_close_proc(h), 0);
        }
        let _ = std::fs::remove_file(apath);

        // SAFETY: Null pointers, invalid fds, and out-of-range sizes safely return error sentinels.
        unsafe {
            assert_eq!(
                unix_read_proc(std::ptr::null_mut(), std::ptr::null_mut(), 4),
                0
            );
            assert_eq!(
                unix_read_proc((-1isize) as ThandleT, [0u8; 2].as_mut_ptr().cast(), 0),
                0
            );
            #[allow(clippy::cast_possible_truncation)]
            let big_fd = (i64::from(c_int::MAX) + 1) as isize as ThandleT;
            assert_eq!(unix_read_proc(big_fd, [0u8; 2].as_mut_ptr().cast(), 2), -1);
            assert_eq!(
                unix_write_proc(std::ptr::null_mut(), std::ptr::null_mut(), 4),
                0
            );
            assert_eq!(unix_write_proc(big_fd, [0u8; 2].as_mut_ptr().cast(), 2), -1);
            assert_eq!(unix_seek_proc(big_fd, 0, 0), u64::MAX);
            assert_eq!(unix_seek_proc((-1isize) as ThandleT, u64::MAX, 0), u64::MAX);
            assert_eq!(unix_seek_proc((-1isize) as ThandleT, 0, 0), u64::MAX);
            assert_eq!(unix_close_proc(big_fd), -1);
            assert_eq!(unix_size_proc(big_fd), u64::MAX);
        }

        assert!(open_unix_path(c"/dev/null", "z").is_err());
        assert_eq!(to_cstring_lossy("ab\0cd").to_bytes(), b"ab");

        // Exercise bounded `got > chunk_len` / `wrote > chunk_len` client proc rejection.
        let mut over_io = {
            // SAFETY: Test C proc intentionally over-reports read/write count to test bounds guard.
            unsafe extern "C" fn test_over_rw(
                _h: ThandleT,
                _buf: *mut c_void,
                sz: TmsizeT,
            ) -> TmsizeT {
                sz.saturating_add(1)
            }
            CabiIo::from_client_procs(
                -1,
                std::ptr::null_mut(),
                Some(test_over_rw),
                Some(test_over_rw),
                Some(test_seek),
                Some(test_close),
                None,
                None,
                None,
                false,
            )
        };
        assert!(over_io.read_at(0, &mut rbuf).is_err());
        assert!(over_io.write_bytes_at(0, b"xy").is_err());
        assert!(over_io.append_aligned(b"xy").is_err());

        // Exercise `from_fd_with_mode` with read-only mmap enabled and with pread fallback, plus `std_file`.
        let rpath = std::env::temp_dir().join(format!("cabi_io_mmap_{}.tif", std::process::id()));
        {
            let wf = open_std_file_with_mode(&rpath, "w").unwrap();
            let mut wio = CabiIo::from_std_file(wf, false);
            assert!(wio.write_bytes_at(0, b"12345").is_ok());
            assert_eq!(wio.append_aligned(b"67").unwrap(), 6);
            assert_eq!(wio.len().unwrap(), 8);
            assert!(wio.write_bytes_at(u64::MAX, b"x").is_err());
            assert!(wio.read_at(u64::MAX, &mut [0u8; 2]).is_err());
            wio.flush_stream();
            wio.close_stream();
        }
        {
            let rf = open_std_file_with_mode(&rpath, "r").unwrap();
            let mut rio = CabiIo::from_std_file(rf, true);
            assert_eq!(rio.mapped_slice(0, 4), Some(&b"1234"[..]));
            assert!(rio.mapped_slice(u64::MAX, 1).is_none());
            assert!(rio.mapped_slice((usize::MAX - 2) as u64, 8).is_none());
            rio.set_mmap_enabled(false);
            let mut out = [0u8; 4];
            assert!(rio.read_at(2, &mut out).is_ok());
            assert_eq!(&out, b"345\0");
            assert!(rio.read_at(100, &mut out).is_err());
            // Write on read-only std_file hits EBADF `.map_err(...)` error paths cleanly.
            assert!(rio.write_bytes_at(0, b"ab").is_err());
            assert!(rio.append_aligned(b"ab").is_err());
            rio.close_stream();
        }
        assert!(open_std_file_with_mode(&rpath, "r+").is_ok());
        assert!(open_std_file_with_mode(&rpath, "a").is_ok());
        assert!(open_std_file_with_mode(&rpath, "z").is_err());
        assert!(
            open_std_file_with_mode(
                &std::env::temp_dir().join("nonexistent_cabi_std_file_missing_xyz.tif"),
                "r",
            )
            .is_err()
        );

        let rcpath = to_cstring_lossy(rpath.to_str().unwrap_or("/tmp/r.tif"));
        let fd_mmap = open_unix_path(&rcpath, "r").unwrap();
        let mut mio = CabiIo::from_fd_with_mode(fd_mmap, true);
        assert_eq!(mio.len().unwrap(), 8);
        assert_eq!(mio.mapped_slice(2, 4), Some(&b"345\0"[..]));
        let mut mbuf = [0u8; 4];
        assert!(mio.read_at(0, &mut mbuf).is_ok());
        assert_eq!(&mbuf, b"1234");
        assert_eq!(to_cstring_lossy("ab\0cd").to_bytes(), b"ab");
        mio.set_mmap_enabled(true);
        mio.set_mmap_enabled(false);
        assert!(mio.mapped_slice(0, 4).is_none());
        assert!(mio.read_at(4, &mut mbuf).is_ok());
        assert_eq!(mbuf, [b'5', 0, b'6', b'7']);
        assert!(mio.read_at(99, &mut mbuf).is_err());
        mio.close_stream();
        mio.close_stream();

        let fd_pread = open_unix_path(&rcpath, "r").unwrap();
        let pio = CabiIo::from_fd_with_mode(fd_pread, false);
        assert!(pio.mapped_slice(0, 4).is_none());
        assert!(pio.read_at(1, &mut mbuf).is_ok());
        assert_eq!(&mbuf, b"2345");
        assert!(pio.read_at(99, &mut mbuf).is_err());
        assert!(pio.read_at(u64::MAX, &mut mbuf).is_err());
        pio.close_stream();
        // Closed fd after `close_stream()` triggers `EBADF` in `posix_pread`.
        assert!(pio.read_at(0, &mut mbuf).is_err());

        // Exercise `size_from_proc` fallback when `seek_proc` is absent & `append_aligned` missing procs.
        let mut no_procs = {
            unsafe extern "C" fn test_small_size(_h: ThandleT) -> ToffT {
                0
            }
            CabiIo::from_client_procs(
                -1,
                std::ptr::null_mut(),
                None,
                None,
                None,
                None,
                Some(test_small_size),
                None,
                None,
                false,
            )
        };
        assert_eq!(no_procs.len().unwrap(), 0);
        assert!(no_procs.append_aligned(b"x").is_err());
        let overflow_io = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            Some(test_read),
            Some(test_write),
            Some(test_seek),
            Some(test_close),
            None,
            None,
            None,
            false,
        );
        assert!(overflow_io.read_at(u64::MAX - 1, &mut [0u8; 4]).is_err());
        assert!(overflow_io.write_bytes_at(u64::MAX - 1, b"abcd").is_err());
        let mut no_write = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            None,
            None,
            Some(test_seek),
            None,
            None,
            None,
            None,
            false,
        );
        assert!(no_write.append_aligned(b"x").is_err());
        assert!(no_write.write_bytes_at(0, b"x").is_err());
        assert!(no_procs.write_bytes_at(0, b"x").is_err());
        let mut end_ovf_io = {
            unsafe extern "C" fn max_end_seek(_h: ThandleT, _off: ToffT, _whence: c_int) -> ToffT {
                u64::MAX - 2
            }
            CabiIo::from_client_procs(
                -1,
                std::ptr::null_mut(),
                None,
                Some(test_write),
                Some(max_end_seek),
                None,
                None,
                None,
                None,
                false,
            )
        };
        assert!(end_ovf_io.append_aligned(b"abcd").is_err());
        let ro_f = open_std_file_with_mode(&rpath, "r").unwrap();
        let mut ro_io = CabiIo::from_std_file(ro_f, false);
        assert!(ro_io.write_bytes_at(0, b"x").is_err());
        assert!(ro_io.append_aligned(b"x").is_err());
        assert!(ro_io.write_bytes_at(u64::MAX - 1, b"abcd").is_err());
        assert!(ro_io.read_at(u64::MAX - 1, &mut [0u8; 4]).is_err());
        let _ = std::fs::remove_file(rpath);
    }
}
