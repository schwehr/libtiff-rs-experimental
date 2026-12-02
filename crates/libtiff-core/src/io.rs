// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Positional stream adapters implementing [`crate::common::TiffIo`] (`MemIo`,
//! `FileIo`, `CustomIo`, `FaultyIo`) together with checked sub-slice helpers.

use core::ops::Range;
use std::fs::{File, OpenOptions as FsOpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(unix)]
use std::os::unix::fs::FileExt as UnixFileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt as WindowsFileExt;

use crate::common::{AllocTracker, OwnedAllocReservation, Result, TiffError, TiffIo};

use crate::math::{cast_u64_to_usize, cast_usize_to_u64};

fn map_io_err<T>(res: std::io::Result<T>) -> Result<T> {
    res.map_err(|e| TiffError::Io(e.to_string()))
}

/// Validates that `[offset .. offset + len]` fits within `total_len` and returns
/// the checked `usize` [`Range`].
pub fn checked_range(offset: u64, len: usize, total_len: usize) -> Result<Range<usize>> {
    let start = cast_u64_to_usize(offset)?;
    let end = start
        .checked_add(len)
        .ok_or(TiffError::Overflow("sub-slice end offset"))?;
    if end > total_len {
        return Err(TiffError::OutOfBounds(format!(
            "range {start}..{end} exceeds buffer length {total_len}"
        )));
    }
    Ok(start..end)
}

/// Returns an immutable sub-slice `&data[offset .. offset + len]` with checked
/// overflow and bounds validation.
pub fn checked_subslice(data: &[u8], offset: u64, len: usize) -> Result<&[u8]> {
    let range = checked_range(offset, len, data.len())?;
    Ok(&data[range])
}

/// Returns a mutable sub-slice `&mut data[offset .. offset + len]` with checked
/// overflow and bounds validation.
pub fn checked_subslice_mut(data: &mut [u8], offset: u64, len: usize) -> Result<&mut [u8]> {
    let range = checked_range(offset, len, data.len())?;
    Ok(&mut data[range])
}

/// Reads an exact fixed-size array `[u8; N]` from `io` at `offset`.
pub fn read_exact_at<const N: usize>(io: &dyn TiffIo, offset: u64) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    io.read_at(offset, &mut buf)?;
    Ok(buf)
}

/// Returns a zero-copy slice from [`TiffIo::mapped_slice`] when available,
/// otherwise reads `len` bytes into `scratch` and returns it.
pub fn view_or_read<'a>(
    io: &'a dyn TiffIo,
    offset: u64,
    len: usize,
    scratch: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    if let Some(slice) = io.mapped_slice(offset, len) {
        return Ok(slice);
    }
    let len_u64 = cast_usize_to_u64(len);
    let end = offset
        .checked_add(len_u64)
        .ok_or(TiffError::Overflow("stream read end offset"))?;
    let total = io.len()?;
    if end > total {
        return Err(TiffError::OutOfBounds(format!(
            "read range {offset}..{end} exceeds stream length {total}"
        )));
    }
    scratch.clear();
    if len > scratch.capacity() {
        scratch
            .try_reserve_exact(len)
            .map_err(|_| TiffError::AllocationLimitExceeded {
                requested: len_u64,
                limit: len_u64,
            })?;
    }
    scratch.resize(len, 0);
    io.read_at(offset, scratch)?;
    Ok(scratch.as_slice())
}

/// Drives a partial/interruptible read operation until `buf` is completely
/// filled, handling `ErrorKind::Interrupted` and rejecting premature EOF.
pub fn read_exact_loop<F>(offset: u64, buf: &mut [u8], mut op: F) -> Result<()>
where
    F: FnMut(u64, &mut [u8]) -> std::io::Result<usize>,
{
    read_exact_loop_dyn(offset, buf, &mut op)
}

fn read_exact_loop_dyn(
    mut offset: u64,
    mut buf: &mut [u8],
    op: &mut dyn FnMut(u64, &mut [u8]) -> std::io::Result<usize>,
) -> Result<()> {
    while !buf.is_empty() {
        match op(offset, buf) {
            Ok(0) => {
                return Err(TiffError::Io(format!(
                    "unexpected EOF at offset {offset} ({} bytes remaining)",
                    buf.len()
                )));
            }
            Ok(n) => {
                if n > buf.len() {
                    return Err(TiffError::Io(format!(
                        "reader returned {n} bytes for {}-byte buffer",
                        buf.len()
                    )));
                }
                offset = offset
                    .checked_add(cast_usize_to_u64(n))
                    .ok_or(TiffError::Overflow("stream read offset"))?;
                buf = &mut buf[n..];
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return map_io_err(Err(err)),
        }
    }
    Ok(())
}

/// Drives a partial/interruptible write operation until all bytes of `buf` are
/// written, handling `ErrorKind::Interrupted` and short-write `Ok(0)` errors.
pub fn write_all_loop<F>(offset: u64, buf: &[u8], mut op: F) -> Result<()>
where
    F: FnMut(u64, &[u8]) -> std::io::Result<usize>,
{
    write_all_loop_dyn(offset, buf, &mut op)
}

fn write_all_loop_dyn(
    mut offset: u64,
    mut buf: &[u8],
    op: &mut dyn FnMut(u64, &[u8]) -> std::io::Result<usize>,
) -> Result<()> {
    while !buf.is_empty() {
        match op(offset, buf) {
            Ok(0) => {
                return Err(TiffError::Io(format!(
                    "short write (0 bytes) at offset {offset}"
                )));
            }
            Ok(n) => {
                if n > buf.len() {
                    return Err(TiffError::Io(format!(
                        "writer accepted {n} bytes for {}-byte buffer",
                        buf.len()
                    )));
                }
                offset = offset
                    .checked_add(cast_usize_to_u64(n))
                    .ok_or(TiffError::Overflow("stream write offset"))?;
                buf = &buf[n..];
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return map_io_err(Err(err)),
        }
    }
    Ok(())
}

/// In-memory positional stream backed by a `Vec<u8>`.
///
/// Supports read-write buffers, read-only buffers, gap zero-filling on sparse
/// writes, and zero-copy [`TiffIo::mapped_slice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemIo {
    data: Vec<u8>,
    read_only: bool,
    expose_mapped_slice: bool,
}

impl Default for MemIo {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            read_only: false,
            expose_mapped_slice: true,
        }
    }
}

impl MemIo {
    /// Creates an empty writable [`MemIo`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty writable [`MemIo`] with pre-allocated capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            data: Vec::with_capacity(capacity),
            read_only: false,
            expose_mapped_slice: true,
        }
    }

    /// Wraps an existing byte vector as a writable [`MemIo`].
    #[must_use]
    pub fn from_vec(data: Vec<u8>) -> Self {
        Self {
            data,
            read_only: false,
            expose_mapped_slice: true,
        }
    }

    /// Wraps an existing byte vector as a read-only [`MemIo`].
    #[must_use]
    pub fn read_only(data: Vec<u8>) -> Self {
        Self {
            data,
            read_only: true,
            expose_mapped_slice: true,
        }
    }

    /// Configures whether [`TiffIo::mapped_slice`] exposes zero-copy slices.
    #[must_use]
    pub const fn with_mapped_slice(mut self, enabled: bool) -> Self {
        self.expose_mapped_slice = enabled;
        self
    }

    /// Returns `true` if mutations (`write_at` / `truncate`) are disallowed.
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Returns a view of the entire backing buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Consumes `self` and returns the inner `Vec<u8>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

impl TiffIo for MemIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let range = checked_range(offset, buf.len(), self.data.len()).map_err(|err| match err {
            TiffError::OutOfBounds(msg) => TiffError::Io(format!("unexpected EOF: {msg}")),
            other => other,
        })?;
        buf.copy_from_slice(&self.data[range]);
        Ok(())
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        let start = cast_u64_to_usize(offset)?;
        let end = start
            .checked_add(buf.len())
            .ok_or(TiffError::Overflow("MemIo write end"))?;
        let max_len = isize::MAX.cast_unsigned();
        if end > max_len {
            return Err(TiffError::AllocationLimitExceeded {
                requested: end as u64,
                limit: max_len as u64,
            });
        }
        if end > self.data.len() {
            let additional = end - self.data.len();
            self.data.try_reserve_exact(additional).map_err(|_| {
                TiffError::AllocationLimitExceeded {
                    requested: end as u64,
                    limit: max_len as u64,
                }
            })?;
            self.data.resize(end, 0);
        }
        self.data[start..end].copy_from_slice(buf);
        Ok(())
    }

    fn len(&self) -> Result<u64> {
        Ok(cast_usize_to_u64(self.data.len()))
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        let target = cast_u64_to_usize(len)?;
        let max_len = isize::MAX.cast_unsigned();
        if target > max_len {
            return Err(TiffError::AllocationLimitExceeded {
                requested: target as u64,
                limit: max_len as u64,
            });
        }
        if target > self.data.len() {
            let additional = target - self.data.len();
            self.data.try_reserve_exact(additional).map_err(|_| {
                TiffError::AllocationLimitExceeded {
                    requested: target as u64,
                    limit: max_len as u64,
                }
            })?;
        }
        self.data.resize(target, 0);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline]
    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        if !self.expose_mapped_slice {
            return None;
        }
        checked_subslice(&self.data, offset, len).ok()
    }

    fn set_mmap_enabled(&mut self, enabled: bool) {
        self.expose_mapped_slice = enabled;
    }
}

const FILE_IO_LEN_UNINIT: u64 = u64::MAX;
const READ_WIN_INIT: usize = 8 * 1024;
const READ_WIN_MID: usize = 64 * 1024;
const READ_WIN_MAX: usize = 256 * 1024;
const READ_WIN_SEQ_GAP: u64 = 64;
const WRITE_BUF_CAP: usize = 64 * 1024;

#[derive(Debug, Default)]
struct ReadWindow {
    start: u64,
    valid: usize,
    buf: Vec<u8>,
    window_size: usize,
    res: Option<OwnedAllocReservation>,
}

impl ReadWindow {
    fn clear_and_release(&mut self) {
        self.buf = Vec::new();
        self.valid = 0;
        self.window_size = 0;
        if let Some(res) = &mut self.res {
            res.release_all();
        }
    }

    fn try_prepare(&mut self, target_size: usize) -> bool {
        if self.buf.len() >= target_size {
            return true;
        }
        let old_res_bytes = self.res.as_ref().map_or(0, OwnedAllocReservation::bytes);
        if let Some(res) = &mut self.res
            && res.resize(cast_usize_to_u64(target_size)).is_err()
        {
            return false;
        }
        let additional = target_size - self.buf.len();
        if self.buf.try_reserve_exact(additional).is_err() {
            if let Some(res) = &mut self.res {
                let _ = res.resize(old_res_bytes);
            }
            return false;
        }
        self.buf.resize(target_size, 0);
        true
    }
}

#[derive(Debug, Default)]
struct WriteBuf {
    start: u64,
    buf: Vec<u8>,
    res: Option<OwnedAllocReservation>,
}

/// Positional OS-file stream backed by [`std::fs::File`] with `AllocTracker`-budgeted
/// adaptive read-ahead and write coalescing.
#[derive(Debug)]
pub struct FileIo {
    #[cfg(unix)]
    file: Option<File>,
    #[cfg(not(unix))]
    file: Mutex<Option<File>>,
    read_only: bool,
    read_ahead_enabled: bool,
    cached_len: AtomicU64,
    tracker: Option<Arc<AllocTracker>>,
    read_window: Mutex<ReadWindow>,
    write_buf: Mutex<WriteBuf>,
    mmap: Option<tiff_simd::mmap::ReadOnlyMmap>,
}

impl Drop for FileIo {
    fn drop(&mut self) {
        if !self.read_only {
            let mut wb = self
                .write_buf
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let _ = self.flush_write_buf_locked(&mut wb);
            wb.res = None;
        }
    }
}

impl FileIo {
    /// Opens an existing file in read-only mode.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path(path.as_ref(), true, false)
    }

    /// Opens an existing file in read-write mode without truncating.
    pub fn open_rw(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path(path.as_ref(), false, false)
    }

    /// Creates or truncates a file in read-write mode.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path(path.as_ref(), false, true)
    }

    fn open_path(path: &Path, read_only: bool, create: bool) -> Result<Self> {
        let mut opts = FsOpenOptions::new();
        opts.read(true);
        if !read_only {
            opts.write(true);
        }
        if create {
            opts.create(true).truncate(true);
        }
        let file = map_io_err(opts.open(path))?;
        let io = Self::from_file(file, read_only);
        if create {
            io.cached_len.store(0, Ordering::Release);
        }
        Ok(io)
    }

    /// Wraps an already-opened [`File`].
    #[must_use]
    pub fn from_file(file: File, read_only: bool) -> Self {
        Self {
            #[cfg(unix)]
            file: Some(file),
            #[cfg(not(unix))]
            file: Mutex::new(Some(file)),
            read_only,
            read_ahead_enabled: read_only,
            cached_len: AtomicU64::new(FILE_IO_LEN_UNINIT),
            tracker: None,
            read_window: Mutex::new(ReadWindow::default()),
            write_buf: Mutex::new(WriteBuf::default()),
            mmap: None,
        }
    }

    /// Wraps an already-opened read-only [`File`] together with a caller-validated
    /// [`tiff_simd::mmap::ReadOnlyMmap`] for zero-copy read slices (`TIFFOpen("r")` semantics).
    #[must_use]
    pub fn from_read_only_mmap(file: File, mmap: tiff_simd::mmap::ReadOnlyMmap) -> Self {
        let mmap_len = cast_usize_to_u64(mmap.as_slice().len());
        Self {
            #[cfg(unix)]
            file: Some(file),
            #[cfg(not(unix))]
            file: Mutex::new(Some(file)),
            read_only: true,
            read_ahead_enabled: true,
            cached_len: AtomicU64::new(mmap_len),
            tracker: None,
            read_window: Mutex::new(ReadWindow::default()),
            write_buf: Mutex::new(WriteBuf::default()),
            mmap: Some(mmap),
        }
    }

    #[cfg(unix)]
    fn file_ref(&self) -> &File {
        self.file.as_ref().expect("FileIo file already taken")
    }

    fn metadata_len(&self) -> Result<u64> {
        #[cfg(unix)]
        let meta = self.file_ref().metadata();
        #[cfg(not(unix))]
        let meta = self
            .file
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .expect("FileIo file already taken")
            .metadata();
        map_io_err(meta).map(|m| m.len())
    }

    fn ensure_cached_len(&self) -> Result<u64> {
        let cached = self.cached_len.load(Ordering::Acquire);
        if cached != FILE_IO_LEN_UNINIT {
            return Ok(cached);
        }
        let len = self.metadata_len()?;
        let _ = self.cached_len.compare_exchange(
            FILE_IO_LEN_UNINIT,
            len,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        Ok(self.cached_len.load(Ordering::Acquire))
    }

    fn prepare_write_buf_locked(&self, wb: &mut WriteBuf) -> bool {
        self.prepare_write_buf_with_cap(wb, WRITE_BUF_CAP)
    }

    fn prepare_write_buf_with_cap(&self, wb: &mut WriteBuf, cap: usize) -> bool {
        if wb.buf.capacity() >= cap {
            return true;
        }
        if let Some(tracker) = &self.tracker
            && tracker.is_capped()
        {
            let res = wb
                .res
                .get_or_insert_with(|| OwnedAllocReservation::zero(Arc::clone(tracker)));
            if res.resize(cast_usize_to_u64(cap)).is_err() {
                return false;
            }
        }
        let additional = cap.saturating_sub(wb.buf.len());
        if wb.buf.try_reserve_exact(additional).is_err() {
            if let Some(res) = &mut wb.res {
                res.release_all();
            }
            return false;
        }
        true
    }

    fn flush_write_buf_locked(&self, wb: &mut WriteBuf) -> Result<()> {
        if wb.buf.is_empty() {
            return Ok(());
        }
        let res = self.write_all_raw(wb.start, &wb.buf);
        if res.is_err() {
            self.cached_len.store(FILE_IO_LEN_UNINIT, Ordering::Release);
        }
        wb.buf.clear();
        res
    }

    fn write_all_raw(&self, offset: u64, buf: &[u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let file = self.file_ref();
            write_all_loop_dyn(offset, buf, &mut |off, slice| file.write_at(slice, off))
        }
        #[cfg(windows)]
        {
            let guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_ref().expect("FileIo file already taken");
            write_all_loop_dyn(offset, buf, &mut |off, slice| file.seek_write(slice, off))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mut guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_mut().expect("FileIo file already taken");
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| TiffError::Io(e.to_string()))?;
            write_all_loop_dyn(offset, buf, &mut |_, slice| file.write(slice))
        }
    }

    fn read_at_partial(&self, offset: u64, dst: &mut [u8], min_bytes: usize) -> Result<usize> {
        let mut filled = 0usize;
        #[cfg(unix)]
        {
            let file = self.file_ref();
            while filled < min_bytes || filled == 0 {
                let pos = offset
                    .checked_add(cast_usize_to_u64(filled))
                    .ok_or(TiffError::Overflow("FileIo read offset"))?;
                match file.read_at(&mut dst[filled..], pos) {
                    Ok(0) => {
                        if filled < min_bytes {
                            return Err(TiffError::Io(format!(
                                "unexpected EOF reading {} bytes at offset {pos}",
                                min_bytes - filled
                            )));
                        }
                        break;
                    }
                    Ok(n) => {
                        filled += n;
                        if filled >= min_bytes {
                            break;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => return map_io_err(Err(e)),
                }
            }
        }
        #[cfg(windows)]
        {
            let guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_ref().expect("FileIo file already taken");
            while filled < min_bytes || filled == 0 {
                let pos = offset
                    .checked_add(cast_usize_to_u64(filled))
                    .ok_or(TiffError::Overflow("FileIo read offset"))?;
                match file.seek_read(&mut dst[filled..], pos) {
                    Ok(0) => {
                        if filled < min_bytes {
                            return Err(TiffError::Io(format!(
                                "unexpected EOF reading {} bytes at offset {pos}",
                                min_bytes - filled
                            )));
                        }
                        break;
                    }
                    Ok(n) => {
                        filled += n;
                        if filled >= min_bytes {
                            break;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => return map_io_err(Err(e)),
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mut guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_mut().expect("FileIo file already taken");
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| TiffError::Io(e.to_string()))?;
            while filled < min_bytes || filled == 0 {
                match file.read(&mut dst[filled..]) {
                    Ok(0) => {
                        if filled < min_bytes {
                            let pos = offset.saturating_add(cast_usize_to_u64(filled));
                            return Err(TiffError::Io(format!(
                                "unexpected EOF reading {} bytes at offset {pos}",
                                min_bytes - filled
                            )));
                        }
                        break;
                    }
                    Ok(n) => {
                        filled += n;
                        if filled >= min_bytes {
                            break;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => return map_io_err(Err(e)),
                }
            }
        }
        Ok(filled)
    }

    fn read_at_uncached(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            self.file_ref().read_exact_at(buf, offset).map_err(|e| {
                if e.kind() == ErrorKind::UnexpectedEof {
                    TiffError::Io(format!(
                        "unexpected EOF reading {} bytes at offset {offset}",
                        buf.len()
                    ))
                } else {
                    TiffError::Io(e.to_string())
                }
            })
        }
        #[cfg(windows)]
        {
            let guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_ref().expect("FileIo file already taken");
            read_exact_loop_dyn(offset, buf, &mut |off, slice| file.seek_read(slice, off))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mut guard = self.file.lock().unwrap_or_else(PoisonError::into_inner);
            let file = guard.as_mut().expect("FileIo file already taken");
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| TiffError::Io(e.to_string()))?;
            read_exact_loop_dyn(offset, buf, &mut |_, slice| file.read(slice))
        }
    }

    /// Returns `true` if the handle was configured as read-only.
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Consumes `self` (flushing any buffered writes and dropping any read-only mapping)
    /// and returns the inner [`File`].
    #[must_use]
    pub fn into_file(mut self) -> File {
        if !self.read_only {
            let _ = self.flush();
        }
        self.mmap = None;
        #[cfg(unix)]
        {
            self.file.take().expect("FileIo file already taken")
        }
        #[cfg(not(unix))]
        {
            self.file
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .expect("FileIo file already taken")
        }
    }
}

fn desired_window_size(current: usize, sequential: bool, min_needed: usize) -> usize {
    let mut next = if !sequential || current == 0 {
        READ_WIN_INIT
    } else if current <= READ_WIN_INIT {
        READ_WIN_MID
    } else {
        READ_WIN_MAX
    };
    if min_needed > next {
        next = if min_needed <= READ_WIN_MID {
            READ_WIN_MID
        } else {
            READ_WIN_MAX
        };
    }
    next
}

impl TiffIo for FileIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let req_end = offset
            .checked_add(cast_usize_to_u64(buf.len()))
            .ok_or(TiffError::Overflow("FileIo read end"))?;

        if let Some(ref mm) = self.mmap {
            let slice =
                checked_subslice(mm.as_slice(), offset, buf.len()).map_err(|err| match err {
                    TiffError::OutOfBounds(msg) => TiffError::Io(format!("unexpected EOF: {msg}")),
                    other => other,
                })?;
            buf.copy_from_slice(slice);
            return Ok(());
        }

        if !self.read_only {
            let mut wb = self
                .write_buf
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !wb.buf.is_empty() {
                self.flush_write_buf_locked(&mut wb)?;
            }
            drop(wb);
            return self.read_at_uncached(offset, buf);
        }

        if !self.read_ahead_enabled || buf.len() >= READ_WIN_MAX {
            return self.read_at_uncached(offset, buf);
        }

        let mut win = self
            .read_window
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let win_end = win.start.saturating_add(cast_usize_to_u64(win.valid));
        if win.valid > 0 && offset >= win.start && req_end <= win_end {
            #[allow(clippy::cast_possible_truncation)]
            let rel = (offset - win.start) as usize;
            buf.copy_from_slice(&win.buf[rel..rel + buf.len()]);
            return Ok(());
        }

        let mut copied = 0usize;
        let mut rem_off = offset;
        let sequential = win.valid > 0
            && offset >= win.start
            && offset <= win_end.saturating_add(READ_WIN_SEQ_GAP);
        if win.valid > 0 && offset >= win.start && offset < win_end {
            #[allow(clippy::cast_possible_truncation)]
            let rel = (offset - win.start) as usize;
            let avail = win.valid - rel;
            copied = avail.min(buf.len());
            buf[..copied].copy_from_slice(&win.buf[rel..rel + copied]);
            rem_off = win_end;
        }

        let rem_len = buf.len() - copied;
        let target_size = desired_window_size(win.window_size, sequential, rem_len);
        let fill_size = if win.try_prepare(target_size) {
            target_size
        } else if win.buf.len() >= rem_len {
            win.buf.len().min(READ_WIN_MAX)
        } else {
            win.valid = 0;
            drop(win);
            return self.read_at_uncached(rem_off, &mut buf[copied..]);
        };

        win.window_size = fill_size;
        let read_res = self.read_at_partial(rem_off, &mut win.buf[..fill_size], rem_len);
        match read_res {
            Ok(filled) => {
                win.start = rem_off;
                win.valid = filled;
                buf[copied..].copy_from_slice(&win.buf[..rem_len]);
                Ok(())
            }
            Err(err) => {
                win.start = rem_off;
                win.valid = 0;
                Err(err)
            }
        }
    }

    #[inline]
    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let mm = self.mmap.as_ref()?;
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        mm.as_slice().get(start..end)
    }

    fn set_mmap_enabled(&mut self, enabled: bool) {
        self.read_ahead_enabled = self.read_only && enabled;
        if !enabled {
            self.mmap = None;
            self.cached_len.store(FILE_IO_LEN_UNINIT, Ordering::Relaxed);
        }
        if !self.read_ahead_enabled {
            let mut win = self
                .read_window
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            win.clear_and_release();
        }
    }

    fn set_alloc_tracker(&mut self, tracker: Arc<AllocTracker>) {
        {
            let mut win = self
                .read_window
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            win.res = None;
            let cap = cast_usize_to_u64(win.buf.capacity());
            let mut res = OwnedAllocReservation::zero(Arc::clone(&tracker));
            if cap > 0 && res.resize(cap).is_err() {
                win.buf = Vec::new();
                win.valid = 0;
                win.window_size = 0;
            }
            win.res = Some(res);
        }
        {
            let mut wb = self
                .write_buf
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            wb.res = None;
            if tracker.is_capped() {
                let cap = cast_usize_to_u64(wb.buf.capacity());
                if cap > 0 {
                    let mut res = OwnedAllocReservation::zero(Arc::clone(&tracker));
                    if res.resize(cap).is_err() {
                        let _ = self.flush_write_buf_locked(&mut wb);
                        wb.buf = Vec::new();
                    }
                    wb.res = Some(res);
                }
            }
        }
        self.tracker = Some(tracker);
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        let end = offset
            .checked_add(cast_usize_to_u64(buf.len()))
            .ok_or(TiffError::Overflow("FileIo write end"))?;
        if buf.is_empty() {
            return Ok(());
        }
        let logical_len = self.ensure_cached_len()?;
        let mut wb = self
            .write_buf
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !wb.buf.is_empty() {
            let wb_end = wb.start.saturating_add(cast_usize_to_u64(wb.buf.len()));
            if offset == wb_end
                && buf.len() <= WRITE_BUF_CAP
                && wb.buf.len() <= WRITE_BUF_CAP - buf.len()
                && wb.buf.capacity() >= WRITE_BUF_CAP
            {
                wb.buf.extend_from_slice(buf);
                if end > logical_len {
                    self.cached_len.store(end, Ordering::Release);
                }
                return Ok(());
            }
            self.flush_write_buf_locked(&mut wb)?;
        }
        if buf.len() < WRITE_BUF_CAP && self.prepare_write_buf_locked(&mut wb) {
            wb.start = offset;
            wb.buf.extend_from_slice(buf);
            if end > logical_len {
                self.cached_len.store(end, Ordering::Release);
            }
            return Ok(());
        }
        drop(wb);

        match self.write_all_raw(offset, buf) {
            Ok(()) => {
                if end > logical_len {
                    self.cached_len.store(end, Ordering::Release);
                }
                Ok(())
            }
            Err(err) => {
                self.cached_len.store(FILE_IO_LEN_UNINIT, Ordering::Release);
                Err(err)
            }
        }
    }

    fn append_aligned(&mut self, buf: &[u8]) -> Result<u64> {
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        let off = self.ensure_cached_len()?;
        let pad = usize::from((off & 1) != 0);
        let aligned = off
            .checked_add(pad as u64)
            .ok_or(TiffError::Overflow("stream offset alignment overflow"))?;
        let total_append = pad
            .checked_add(buf.len())
            .ok_or(TiffError::Overflow("FileIo append_aligned size"))?;
        let end = off
            .checked_add(cast_usize_to_u64(total_append))
            .ok_or(TiffError::Overflow("FileIo append_aligned end"))?;
        if total_append == 0 {
            return Ok(aligned);
        }

        let mut wb = self
            .write_buf
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !wb.buf.is_empty() {
            let wb_end = wb.start.saturating_add(cast_usize_to_u64(wb.buf.len()));
            if off == wb_end
                && total_append <= WRITE_BUF_CAP
                && wb.buf.len() <= WRITE_BUF_CAP - total_append
                && wb.buf.capacity() >= WRITE_BUF_CAP
            {
                if pad != 0 {
                    wb.buf.push(0);
                }
                wb.buf.extend_from_slice(buf);
                self.cached_len.store(end, Ordering::Release);
                return Ok(aligned);
            }
            self.flush_write_buf_locked(&mut wb)?;
        }
        if total_append < WRITE_BUF_CAP && self.prepare_write_buf_locked(&mut wb) {
            wb.start = off;
            if pad != 0 {
                wb.buf.push(0);
            }
            wb.buf.extend_from_slice(buf);
            self.cached_len.store(end, Ordering::Release);
            return Ok(aligned);
        }
        drop(wb);

        let res = if buf.is_empty() {
            self.write_all_raw(off, &[0u8])
        } else {
            self.write_all_raw(aligned, buf)
        };
        match res {
            Ok(()) => {
                self.cached_len.store(end, Ordering::Release);
                Ok(aligned)
            }
            Err(err) => {
                self.cached_len.store(FILE_IO_LEN_UNINIT, Ordering::Release);
                Err(err)
            }
        }
    }

    fn len(&self) -> Result<u64> {
        self.ensure_cached_len()
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        {
            let mut wb = self
                .write_buf
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.flush_write_buf_locked(&mut wb)?;
        }
        #[cfg(unix)]
        let res = self.file_ref().set_len(len);
        #[cfg(not(unix))]
        let res = self
            .file
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .expect("FileIo file already taken")
            .set_len(len);
        match map_io_err(res) {
            Ok(()) => {
                self.cached_len.store(len, Ordering::Release);
                Ok(())
            }
            Err(err) => {
                self.cached_len.store(FILE_IO_LEN_UNINIT, Ordering::Release);
                Err(err)
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.read_only {
            return Ok(());
        }
        {
            let mut wb = self
                .write_buf
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.flush_write_buf_locked(&mut wb)?;
        }
        #[cfg(unix)]
        let res = {
            let mut file = self.file_ref();
            file.flush()
        };
        #[cfg(not(unix))]
        let res = self
            .file
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .expect("FileIo file already taken")
            .flush();
        map_io_err(res)
    }
}

trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

trait ReadWriteSeek: Read + Write + Seek + Send {}
impl<T: Read + Write + Seek + Send> ReadWriteSeek for T {}

type ReadCallback = Box<dyn FnMut(u64, &mut [u8]) -> Result<()> + Send>;
type WriteCallback = Box<dyn FnMut(u64, &[u8]) -> Result<()> + Send>;
type LenCallback = Box<dyn FnMut() -> Result<u64> + Send>;
type TruncateCallback = Box<dyn FnMut(u64) -> Result<()> + Send>;
type FlushCallback = Box<dyn FnMut() -> Result<()> + Send>;

struct CustomInner {
    read_at: ReadCallback,
    write_at: Option<WriteCallback>,
    len: LenCallback,
    truncate: Option<TruncateCallback>,
    flush: Option<FlushCallback>,
}

/// Callback- or `std::io`-backed adapter implementing [`TiffIo`].
pub struct CustomIo {
    inner: Mutex<CustomInner>,
}

impl CustomIo {
    /// Creates a read-only [`CustomIo`] from positional read and length callbacks.
    ///
    /// Chain [`CustomIo::with_writer`], [`CustomIo::with_truncate`], and
    /// [`CustomIo::with_flush`] to enable mutation and flushing.
    #[must_use]
    pub fn from_callbacks<R, L>(read_at: R, len: L) -> Self
    where
        R: FnMut(u64, &mut [u8]) -> Result<()> + Send + 'static,
        L: FnMut() -> Result<u64> + Send + 'static,
    {
        Self::from_boxed_callbacks(Box::new(read_at), Box::new(len))
    }

    fn from_boxed_callbacks(read_at: ReadCallback, len: LenCallback) -> Self {
        Self {
            inner: Mutex::new(CustomInner {
                read_at,
                write_at: None,
                len,
                truncate: None,
                flush: None,
            }),
        }
    }

    /// Attaches a positional write callback to this [`CustomIo`].
    #[must_use]
    pub fn with_writer<W>(self, write_at: W) -> Self
    where
        W: FnMut(u64, &[u8]) -> Result<()> + Send + 'static,
    {
        self.set_writer_boxed(Box::new(write_at))
    }

    fn set_writer_boxed(self, write_at: WriteCallback) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .write_at = Some(write_at);
        self
    }

    /// Attaches a truncate callback to this [`CustomIo`].
    #[must_use]
    pub fn with_truncate<T>(self, truncate: T) -> Self
    where
        T: FnMut(u64) -> Result<()> + Send + 'static,
    {
        self.set_truncate_boxed(Box::new(truncate))
    }

    fn set_truncate_boxed(self, truncate: TruncateCallback) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .truncate = Some(truncate);
        self
    }

    /// Attaches a flush callback to this [`CustomIo`].
    #[must_use]
    pub fn with_flush<F>(self, flush: F) -> Self
    where
        F: FnMut() -> Result<()> + Send + 'static,
    {
        self.set_flush_boxed(Box::new(flush))
    }

    fn set_flush_boxed(self, flush: FlushCallback) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .flush = Some(flush);
        self
    }

    /// Adapts any [`Read`] + [`Seek`] stream into a read-only [`TiffIo`].
    #[must_use]
    pub fn from_reader<R>(reader: R) -> Self
    where
        R: Read + Seek + Send + 'static,
    {
        Self::from_reader_dyn(Box::new(reader))
    }

    fn from_reader_dyn(reader: Box<dyn ReadSeek>) -> Self {
        let shared = Arc::new(Mutex::new(reader));
        let r_read = Arc::clone(&shared);
        let r_len = shared;
        Self::from_boxed_callbacks(
            Box::new(move |offset, buf| {
                let mut guard = r_read.lock().unwrap_or_else(PoisonError::into_inner);
                map_io_err(guard.seek(SeekFrom::Start(offset)))?;
                read_exact_loop_dyn(offset, buf, &mut |_, slice| guard.read(slice))
            }),
            Box::new(move || {
                let mut guard = r_len.lock().unwrap_or_else(PoisonError::into_inner);
                map_io_err(guard.seek(SeekFrom::End(0)))
            }),
        )
    }

    /// Adapts any [`Read`] + [`Write`] + [`Seek`] stream into a writable [`TiffIo`].
    ///
    /// Note that standard `Write` + `Seek` does not expose `set_len`; attach
    /// [`CustomIo::with_truncate`] if truncation is required.
    #[must_use]
    pub fn from_read_writer<RW>(rw: RW) -> Self
    where
        RW: Read + Write + Seek + Send + 'static,
    {
        Self::from_read_writer_dyn(Box::new(rw))
    }

    fn from_read_writer_dyn(rw: Box<dyn ReadWriteSeek>) -> Self {
        let shared = Arc::new(Mutex::new(rw));
        let s_read = Arc::clone(&shared);
        let s_write = Arc::clone(&shared);
        let s_len = Arc::clone(&shared);
        let s_flush = shared;
        Self::from_boxed_callbacks(
            Box::new(move |offset, buf| {
                let mut guard = s_read.lock().unwrap_or_else(PoisonError::into_inner);
                map_io_err(guard.seek(SeekFrom::Start(offset)))?;
                read_exact_loop_dyn(offset, buf, &mut |_, slice| guard.read(slice))
            }),
            Box::new(move || {
                let mut guard = s_len.lock().unwrap_or_else(PoisonError::into_inner);
                map_io_err(guard.seek(SeekFrom::End(0)))
            }),
        )
        .set_writer_boxed(Box::new(move |offset, buf| {
            let mut guard = s_write.lock().unwrap_or_else(PoisonError::into_inner);
            map_io_err(guard.seek(SeekFrom::Start(offset)))?;
            write_all_loop_dyn(offset, buf, &mut |_, slice| guard.write(slice))
        }))
        .set_flush_boxed(Box::new(move || {
            let mut guard = s_flush.lock().unwrap_or_else(PoisonError::into_inner);
            map_io_err(guard.flush())
        }))
    }
}

impl TiffIo for CustomIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        (guard.read_at)(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let write_cb = guard.write_at.as_mut().ok_or(TiffError::ReadOnly)?;
        write_cb(offset, buf)
    }

    fn len(&self) -> Result<u64> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        (guard.len)()
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.write_at.is_none() {
            return Err(TiffError::ReadOnly);
        }
        let trunc_cb = guard
            .truncate
            .as_mut()
            .ok_or_else(|| TiffError::Io(String::from("truncate unsupported by CustomIo")))?;
        trunc_cb(len)
    }

    fn flush(&mut self) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(flush_cb) = guard.flush.as_mut() {
            flush_cb()?;
        }
        Ok(())
    }
}

/// Deterministic fault schedule trigger based on 0-based operation indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultTrigger {
    /// Fail once on the exact 0-based operation index.
    AtOp(u64),
    /// Fail on every operation at or after the given 0-based index.
    FromOp(u64),
}

impl FaultTrigger {
    const fn matches(self, op_idx: u64) -> bool {
        match self {
            Self::AtOp(target) => op_idx == target,
            Self::FromOp(start) => op_idx >= start,
        }
    }
}

/// Operation counters and byte totals recorded by [`FaultyIo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FaultyStats {
    /// Total `read_at` invocations.
    pub read_calls: u64,
    /// Total internal read chunks issued across all `read_at` calls.
    pub read_chunks: u64,
    /// Total bytes transferred into caller read buffers.
    pub bytes_read: u64,
    /// Total `write_at` invocations.
    pub write_calls: u64,
    /// Total bytes written to the inner stream.
    pub bytes_written: u64,
    /// Total `len` invocations.
    pub len_calls: u64,
    /// Total `truncate` invocations.
    pub truncate_calls: u64,
    /// Total `flush` invocations.
    pub flush_calls: u64,
}

#[derive(Debug)]
struct FaultyCore {
    read_only: bool,
    allow_mapped_slice: bool,
    max_read_chunk: Option<usize>,
    eof_offset: Option<u64>,
    fail_read_op: Option<FaultTrigger>,
    fail_read_byte: Option<u64>,
    fail_write_op: Option<FaultTrigger>,
    fail_write_byte: Option<u64>,
    fail_len_op: Option<FaultTrigger>,
    fail_truncate_op: Option<FaultTrigger>,
    fail_flush_op: Option<FaultTrigger>,
    stats: Mutex<FaultyStats>,
}

impl FaultyCore {
    const fn new() -> Self {
        Self {
            read_only: false,
            allow_mapped_slice: false,
            max_read_chunk: None,
            eof_offset: None,
            fail_read_op: None,
            fail_read_byte: None,
            fail_write_op: None,
            fail_write_byte: None,
            fail_len_op: None,
            fail_truncate_op: None,
            fail_flush_op: None,
            stats: Mutex::new(FaultyStats {
                read_calls: 0,
                read_chunks: 0,
                bytes_read: 0,
                write_calls: 0,
                bytes_written: 0,
                len_calls: 0,
                truncate_calls: 0,
                flush_calls: 0,
            }),
        }
    }

    fn earliest_read_stop(&self) -> Option<(u64, &'static str)> {
        match (self.eof_offset, self.fail_read_byte) {
            (None, None) => None,
            (Some(eof), None) => Some((eof, "injected EOF")),
            (None, Some(byte)) => Some((byte, "injected read failure at byte")),
            (Some(eof), Some(byte)) => {
                if eof <= byte {
                    Some((eof, "injected EOF"))
                } else {
                    Some((byte, "injected read failure at byte"))
                }
            }
        }
    }

    fn read_at(&self, inner: &dyn TiffIo, offset: u64, buf: &mut [u8]) -> Result<()> {
        let op_idx = {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = guard.read_calls;
            guard.read_calls += 1;
            idx
        };
        if let Some(trigger) = self.fail_read_op
            && trigger.matches(op_idx)
        {
            return Err(TiffError::Io(format!(
                "injected read failure at op {op_idx}"
            )));
        }

        let _end = offset
            .checked_add(cast_usize_to_u64(buf.len()))
            .ok_or(TiffError::Overflow("FaultyIo read end"))?;
        let step = self.max_read_chunk.unwrap_or(usize::MAX);
        let stop = self.earliest_read_stop();
        let mut done = 0usize;
        while done < buf.len() {
            let cur_off = offset + cast_usize_to_u64(done);
            let remaining = buf.len() - done;
            let mut want = remaining.min(step);
            if let Some((limit, reason)) = stop {
                if cur_off >= limit {
                    return Err(TiffError::Io(format!("{reason} {limit}")));
                }
                let avail = limit - cur_off;
                if avail < cast_usize_to_u64(want) {
                    // Read prefix up to the fault boundary so callers observe partial progress.
                    want = cast_u64_to_usize(avail)?;
                }
            }
            {
                let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
                guard.read_chunks += 1;
            }
            inner.read_at(cur_off, &mut buf[done..done + want])?;
            {
                let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bytes_read += cast_usize_to_u64(want);
            }
            done += want;
        }
        Ok(())
    }

    fn write_at(&mut self, inner: &mut dyn TiffIo, offset: u64, buf: &[u8]) -> Result<()> {
        let op_idx = {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = guard.write_calls;
            guard.write_calls += 1;
            idx
        };
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        if let Some(trigger) = self.fail_write_op
            && trigger.matches(op_idx)
        {
            return Err(TiffError::Io(format!(
                "injected write failure at op {op_idx}"
            )));
        }
        let end = offset
            .checked_add(cast_usize_to_u64(buf.len()))
            .ok_or(TiffError::Overflow("FaultyIo write end"))?;
        if let Some(limit) = self.fail_write_byte
            && end > limit
        {
            if offset < limit {
                let prefix = cast_u64_to_usize(limit - offset)?;
                inner.write_at(offset, &buf[..prefix])?;
                let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
                guard.bytes_written += cast_usize_to_u64(prefix);
            }
            return Err(TiffError::Io(format!(
                "injected write failure at byte {limit}"
            )));
        }
        inner.write_at(offset, buf)?;
        {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            guard.bytes_written += cast_usize_to_u64(buf.len());
        }
        Ok(())
    }

    fn len(&self, inner: &dyn TiffIo) -> Result<u64> {
        let op_idx = {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = guard.len_calls;
            guard.len_calls += 1;
            idx
        };
        if let Some(trigger) = self.fail_len_op
            && trigger.matches(op_idx)
        {
            return Err(TiffError::Io(format!(
                "injected len failure at op {op_idx}"
            )));
        }
        let n = inner.len()?;
        Ok(self.eof_offset.map_or(n, |eof| n.min(eof)))
    }

    fn truncate(&mut self, inner: &mut dyn TiffIo, len: u64) -> Result<()> {
        let op_idx = {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = guard.truncate_calls;
            guard.truncate_calls += 1;
            idx
        };
        if self.read_only {
            return Err(TiffError::ReadOnly);
        }
        if let Some(trigger) = self.fail_truncate_op
            && trigger.matches(op_idx)
        {
            return Err(TiffError::Io(format!(
                "injected truncate failure at op {op_idx}"
            )));
        }
        inner.truncate(len)
    }

    fn flush(&mut self, inner: &mut dyn TiffIo) -> Result<()> {
        let op_idx = {
            let mut guard = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            let idx = guard.flush_calls;
            guard.flush_calls += 1;
            idx
        };
        if let Some(trigger) = self.fail_flush_op
            && trigger.matches(op_idx)
        {
            return Err(TiffError::Io(format!(
                "injected flush failure at op {op_idx}"
            )));
        }
        inner.flush()
    }

    fn mapped_slice<'a>(&self, inner: &'a dyn TiffIo, offset: u64, len: usize) -> Option<&'a [u8]> {
        if self.allow_mapped_slice
            && self.eof_offset.is_none()
            && self.fail_read_byte.is_none()
            && self.fail_read_op.is_none()
        {
            inner.mapped_slice(offset, len)
        } else {
            None
        }
    }
}

/// Deterministic fault-injecting wrapper around any [`TiffIo`] stream.
///
/// Simulates chunked partial reads, premature EOF, read/write failures at exact
/// byte offsets or 0-based operation indices, `len`/`truncate`/`flush` faults,
/// and read-only enforcement.
#[derive(Debug)]
pub struct FaultyIo<T> {
    inner: T,
    core: FaultyCore,
}

impl<T> FaultyIo<T> {
    /// Wraps `inner` with all fault injectors disabled.
    #[must_use]
    pub const fn new(inner: T) -> Self {
        Self {
            inner,
            core: FaultyCore::new(),
        }
    }

    /// Configures whether mutations fail with [`TiffError::ReadOnly`].
    #[must_use]
    pub const fn with_read_only(mut self, read_only: bool) -> Self {
        self.core.read_only = read_only;
        self
    }

    /// Configures whether [`TiffIo::mapped_slice`] forwards to the inner stream.
    #[must_use]
    pub const fn with_mapped_slice_enabled(mut self, enabled: bool) -> Self {
        self.core.allow_mapped_slice = enabled;
        self
    }

    /// Caps each internal read step to at most `chunk_bytes` (clamped to `>= 1`).
    #[must_use]
    pub fn with_max_read_chunk(mut self, chunk_bytes: usize) -> Self {
        self.core.max_read_chunk = Some(chunk_bytes.max(1));
        self
    }

    /// Injects a deterministic EOF boundary at `eof_offset`.
    #[must_use]
    pub const fn with_eof_at(mut self, eof_offset: u64) -> Self {
        self.core.eof_offset = Some(eof_offset);
        self
    }

    /// Fails `read_at` when its 0-based invocation index matches `trigger`.
    #[must_use]
    pub const fn with_read_op_fault(mut self, trigger: FaultTrigger) -> Self {
        self.core.fail_read_op = Some(trigger);
        self
    }

    /// Fails `read_at` once reading reaches or crosses `byte_offset`.
    #[must_use]
    pub const fn with_read_byte_fault(mut self, byte_offset: u64) -> Self {
        self.core.fail_read_byte = Some(byte_offset);
        self
    }

    /// Fails `write_at` when its 0-based invocation index matches `trigger`.
    #[must_use]
    pub const fn with_write_op_fault(mut self, trigger: FaultTrigger) -> Self {
        self.core.fail_write_op = Some(trigger);
        self
    }

    /// Fails `write_at` once writing reaches or crosses `byte_offset`.
    #[must_use]
    pub const fn with_write_byte_fault(mut self, byte_offset: u64) -> Self {
        self.core.fail_write_byte = Some(byte_offset);
        self
    }

    /// Fails `len` when its 0-based invocation index matches `trigger`.
    #[must_use]
    pub const fn with_len_op_fault(mut self, trigger: FaultTrigger) -> Self {
        self.core.fail_len_op = Some(trigger);
        self
    }

    /// Fails `truncate` when its 0-based invocation index matches `trigger`.
    #[must_use]
    pub const fn with_truncate_op_fault(mut self, trigger: FaultTrigger) -> Self {
        self.core.fail_truncate_op = Some(trigger);
        self
    }

    /// Fails `flush` when its 0-based invocation index matches `trigger`.
    #[must_use]
    pub const fn with_flush_op_fault(mut self, trigger: FaultTrigger) -> Self {
        self.core.fail_flush_op = Some(trigger);
        self
    }

    /// Returns a snapshot of recorded operation counts and transferred byte totals.
    #[must_use]
    pub fn stats(&self) -> FaultyStats {
        *self
            .core
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Resets all recorded operation counters and byte totals to zero.
    pub fn reset_stats(&self) {
        *self
            .core
            .stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = FaultyStats::default();
    }

    /// Returns a reference to the wrapped inner stream.
    #[must_use]
    pub const fn inner(&self) -> &T {
        &self.inner
    }

    /// Consumes `self` and returns the wrapped inner stream.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T: TiffIo> TiffIo for FaultyIo<T> {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.core.read_at(&self.inner, offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        self.core.write_at(&mut self.inner, offset, buf)
    }

    fn len(&self) -> Result<u64> {
        self.core.len(&self.inner)
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        self.core.truncate(&mut self.inner, len)
    }

    fn flush(&mut self) -> Result<()> {
        self.core.flush(&mut self.inner)
    }

    fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        self.core.mapped_slice(&self.inner, offset, len)
    }

    fn set_mmap_enabled(&mut self, enabled: bool) {
        self.inner.set_mmap_enabled(enabled);
    }

    fn set_alloc_tracker(&mut self, tracker: Arc<AllocTracker>) {
        self.inner.set_alloc_tracker(tracker);
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn subslice_and_loop_helpers_cover_ok_and_error_paths() {
        let mut data = [10u8, 20, 30, 40, 50];
        assert_eq!(checked_subslice(&data, 1, 3).unwrap(), &[20, 30, 40]);
        assert_eq!(
            checked_subslice(&data, 3, 5).unwrap_err(),
            TiffError::OutOfBounds(String::from("range 3..8 exceeds buffer length 5"))
        );
        assert_eq!(
            checked_range(u64::MAX, 1, 5).unwrap_err(),
            TiffError::Overflow("sub-slice end offset")
        );
        let sub = checked_subslice_mut(&mut data, 2, 2).unwrap();
        sub.copy_from_slice(&[99, 88]);
        assert_eq!(data, [10, 20, 99, 88, 50]);
        assert!(checked_subslice_mut(&mut data, 3, 5).is_err());

        let src = b"abcdef";
        let mut calls = 0usize;
        let mut out = [0u8; 6];
        read_exact_loop(0, &mut out, |off, dst| {
            calls += 1;
            if calls == 1 {
                return Err(std::io::Error::from(ErrorKind::Interrupted));
            }
            let pos = cast_u64_to_usize(off).unwrap();
            let n = dst.len().min(2);
            dst[..n].copy_from_slice(&src[pos..pos + n]);
            Ok(n)
        })
        .unwrap();
        assert_eq!(&out, b"abcdef");

        assert!(
            read_exact_loop(0, &mut out, |_, _| Ok(0))
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        assert!(
            read_exact_loop(0, &mut out, |_, _| Ok(99))
                .unwrap_err()
                .to_string()
                .contains("reader returned 99 bytes")
        );
        assert_eq!(
            read_exact_loop(u64::MAX, &mut out, |_, _| Ok(1)).unwrap_err(),
            TiffError::Overflow("stream read offset")
        );
        assert!(
            read_exact_loop(0, &mut out, |_, _| Err(std::io::Error::other("disk fail")))
                .unwrap_err()
                .to_string()
                .contains("disk fail")
        );

        let mut sunk = Vec::new();
        let mut wcalls = 0usize;
        write_all_loop(0, b"xyz123", |_, slice| {
            wcalls += 1;
            if wcalls == 1 {
                return Err(std::io::Error::from(ErrorKind::Interrupted));
            }
            let n = slice.len().min(2);
            sunk.extend_from_slice(&slice[..n]);
            Ok(n)
        })
        .unwrap();
        assert_eq!(&sunk, b"xyz123");

        assert!(
            write_all_loop(0, b"x", |_, _| Ok(0))
                .unwrap_err()
                .to_string()
                .contains("short write")
        );
        assert!(
            write_all_loop(0, b"x", |_, _| Ok(5))
                .unwrap_err()
                .to_string()
                .contains("writer accepted 5 bytes")
        );
        assert_eq!(
            write_all_loop(u64::MAX, b"ab", |_, _| Ok(1)).unwrap_err(),
            TiffError::Overflow("stream write offset")
        );
        assert!(
            write_all_loop(0, b"x", |_, _| Err(std::io::Error::other("enospc")))
                .unwrap_err()
                .to_string()
                .contains("enospc")
        );
    }

    #[test]
    fn mem_io_read_write_truncate_mapped_and_readonly() {
        let mut mem = MemIo::with_capacity(16);
        assert!(!mem.is_read_only());
        assert!(mem.is_empty().unwrap());
        mem.write_at(4, b"TIFF").unwrap();
        assert_eq!(mem.as_slice(), b"\0\0\0\0TIFF");
        assert_eq!(mem.mapped_slice(4, 4), Some(b"TIFF".as_slice()));
        assert_eq!(mem.mapped_slice(6, 4), None);
        assert_eq!(mem.mapped_slice(u64::MAX, 2), None);
        assert_eq!(read_exact_at::<4>(&mem, 4).unwrap(), *b"TIFF");
        assert!(read_exact_at::<4>(&mem, 100).is_err());

        let mut scratch = Vec::new();
        assert_eq!(view_or_read(&mem, 4, 4, &mut scratch).unwrap(), b"TIFF");
        assert!(scratch.is_empty());
        assert!(view_or_read(&FaultyIo::new(MemIo::new()), 0, 4, &mut scratch).is_err());

        assert_eq!(
            mem.read_at(u64::MAX, &mut [0u8; 2]).unwrap_err(),
            TiffError::Overflow("sub-slice end offset")
        );
        assert!(
            mem.read_at(6, &mut [0u8; 4])
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        assert_eq!(
            mem.write_at(u64::MAX, &[1, 2]).unwrap_err(),
            TiffError::Overflow("MemIo write end")
        );

        mem.truncate(10).unwrap();
        assert_eq!(mem.len().unwrap(), 10);
        mem.truncate(6).unwrap();
        assert_eq!(mem.as_slice(), b"\0\0\0\0TI");
        mem.flush().unwrap();

        let vec_copy = mem.clone().into_vec();
        assert_eq!(vec_copy, b"\0\0\0\0TI");
        let from_v = MemIo::from_vec(vec_copy.clone());
        assert_eq!(from_v, mem);

        let mut ro = MemIo::read_only(vec_copy);
        assert!(ro.is_read_only());
        assert_eq!(ro.write_at(0, b"A"), Err(TiffError::ReadOnly));
        assert_eq!(ro.truncate(1), Err(TiffError::ReadOnly));
    }

    #[test]
    fn file_io_roundtrip_truncate_and_readonly() {
        let path = std::env::temp_dir().join(format!(
            "s1_t08_file_io_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        {
            let mut f = FileIo::create(&path).unwrap();
            assert!(!f.is_read_only());
            f.write_at(2, b"II*\0").unwrap();
            f.flush().unwrap();
            assert_eq!(f.len().unwrap(), 6);
            assert_eq!(read_exact_at::<6>(&f, 0).unwrap(), *b"\0\0II*\0");
            assert!(read_exact_at::<6>(&f, 100).is_err());
            f.truncate(4).unwrap();
            assert_eq!(f.len().unwrap(), 4);
            let raw = f.into_file();
            drop(raw);
        }
        {
            let mut rw = FileIo::open_rw(&path).unwrap();
            rw.write_at(4, b"ABCD").unwrap();
            assert_eq!(rw.len().unwrap(), 8);
            assert!(rw.mapped_slice(0, 4).is_none());
        }
        {
            let mut ro = FileIo::open(&path).unwrap();
            assert!(ro.is_read_only());
            assert_eq!(ro.write_at(0, b"X"), Err(TiffError::ReadOnly));
            assert_eq!(ro.truncate(1), Err(TiffError::ReadOnly));
            ro.flush().unwrap();
            let mut buf = [0u8; 4];
            assert!(
                ro.read_at(100, &mut buf)
                    .unwrap_err()
                    .to_string()
                    .contains("unexpected EOF")
            );
        }
        let _ = std::fs::remove_file(&path);
        assert!(
            FileIo::open("/nonexistent_s1_t08_path_xyz")
                .unwrap_err()
                .to_string()
                .contains("I/O error")
        );
        assert!(
            FileIo::open_rw("/nonexistent_s1_t08_path_xyz")
                .unwrap_err()
                .to_string()
                .contains("I/O error")
        );
        assert!(
            FileIo::create("/nonexistent_dir_s1_t08_xyz/file.bin")
                .unwrap_err()
                .to_string()
                .contains("I/O error")
        );
    }

    #[test]
    fn custom_io_callbacks_and_std_io_adapters() {
        struct FailStream {
            fail_seek: bool,
            fail_write: bool,
            fail_flush: bool,
        }
        impl Read for FailStream {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("read failed"))
            }
        }
        impl Write for FailStream {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.fail_write {
                    Err(std::io::Error::other("write failed"))
                } else {
                    Ok(buf.len())
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                if self.fail_flush {
                    Err(std::io::Error::other("flush failed"))
                } else {
                    Ok(())
                }
            }
        }
        impl Seek for FailStream {
            fn seek(&mut self, _pos: SeekFrom) -> std::io::Result<u64> {
                if self.fail_seek {
                    Err(std::io::Error::other("seek failed"))
                } else {
                    Ok(0)
                }
            }
        }

        let mut ro_cursor = CustomIo::from_reader(Cursor::new(b"MM\x00*abcd".to_vec()));
        assert_eq!(ro_cursor.len().unwrap(), 8);
        assert_eq!(read_exact_at::<4>(&ro_cursor, 0).unwrap(), *b"MM\x00*");
        assert!(
            ro_cursor
                .read_at(100, &mut [0u8; 2])
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        assert_eq!(ro_cursor.write_at(0, b"X"), Err(TiffError::ReadOnly));
        assert_eq!(ro_cursor.truncate(1), Err(TiffError::ReadOnly));
        ro_cursor.flush().unwrap();

        let fail_ro = CustomIo::from_reader(FailStream {
            fail_seek: true,
            fail_write: true,
            fail_flush: true,
        });
        assert!(fail_ro.read_at(0, &mut [0u8; 1]).is_err());
        assert!(fail_ro.len().is_err());

        let mut rw_cursor = CustomIo::from_read_writer(Cursor::new(Vec::<u8>::new()));
        rw_cursor.write_at(0, b"II*\0").unwrap();
        rw_cursor.flush().unwrap();
        assert_eq!(rw_cursor.len().unwrap(), 4);
        assert_eq!(read_exact_at::<4>(&rw_cursor, 0).unwrap(), *b"II*\0");
        assert!(
            rw_cursor
                .read_at(100, &mut [0u8; 2])
                .unwrap_err()
                .to_string()
                .contains("unexpected EOF")
        );
        assert!(
            rw_cursor
                .truncate(2)
                .unwrap_err()
                .to_string()
                .contains("truncate unsupported")
        );

        let mut fail_rw_seek = CustomIo::from_read_writer(FailStream {
            fail_seek: true,
            fail_write: true,
            fail_flush: true,
        });
        assert!(fail_rw_seek.read_at(0, &mut [0u8; 1]).is_err());
        assert!(fail_rw_seek.write_at(0, b"x").is_err());
        assert!(fail_rw_seek.len().is_err());
        assert!(fail_rw_seek.flush().is_err());

        let mut fail_rw_ok = CustomIo::from_read_writer(FailStream {
            fail_seek: false,
            fail_write: false,
            fail_flush: false,
        });
        fail_rw_ok.write_at(0, b"ok").unwrap();
        fail_rw_ok.flush().unwrap();

        let mut fail_rw_io = CustomIo::from_read_writer(FailStream {
            fail_seek: false,
            fail_write: true,
            fail_flush: true,
        });
        assert!(fail_rw_io.read_at(0, &mut [0u8; 1]).is_err());
        assert!(fail_rw_io.write_at(0, b"x").is_err());
        assert!(fail_rw_io.flush().is_err());

        let backing = Arc::new(Mutex::new(vec![0u8; 8]));
        let b_r = Arc::clone(&backing);
        let b_w = Arc::clone(&backing);
        let b_l = Arc::clone(&backing);
        let b_t = Arc::clone(&backing);
        let mut cb = CustomIo::from_callbacks(
            move |off, dst| {
                let g = b_r.lock().unwrap();
                dst.copy_from_slice(checked_subslice(&g, off, dst.len())?);
                Ok(())
            },
            move || Ok(cast_usize_to_u64(b_l.lock().unwrap().len())),
        )
        .with_writer(move |off, src| {
            let mut g = b_w.lock().unwrap();
            checked_subslice_mut(&mut g, off, src.len())?.copy_from_slice(src);
            Ok(())
        })
        .with_truncate(move |n| {
            let target = cast_u64_to_usize(n).unwrap();
            b_t.lock().unwrap().resize(target, 0);
            Ok(())
        })
        .with_flush(|| Ok(()));
        cb.write_at(2, b"XY").unwrap();
        assert_eq!(read_exact_at::<4>(&cb, 0).unwrap(), *b"\0\0XY");
        assert!(cb.read_at(100, &mut [0u8; 2]).is_err());
        assert!(cb.write_at(100, b"X").is_err());
        cb.truncate(3).unwrap();
        assert_eq!(cb.len().unwrap(), 3);
        cb.flush().unwrap();

        let mut ro_inner_f = FaultyIo::new(MemIo::read_only(vec![]));
        assert_eq!(ro_inner_f.write_at(0, b"x"), Err(TiffError::ReadOnly));
        assert_eq!(ro_inner_f.truncate(1), Err(TiffError::ReadOnly));
        let mut ro_wb_f = FaultyIo::new(MemIo::read_only(vec![])).with_write_byte_fault(2);
        assert_eq!(ro_wb_f.write_at(0, b"abcd"), Err(TiffError::ReadOnly));
        let len_inner_err = FaultyIo::new(CustomIo::from_callbacks(
            |_, _| Ok(()),
            || Err(TiffError::Io(String::from("lenfail"))),
        ));
        assert!(len_inner_err.read_at(0, &mut [0u8; 1]).is_ok());
        assert!(len_inner_err.len().is_err());
    }

    #[test]
    fn faulty_io_simulates_all_deterministic_faults() {
        let mem = MemIo::from_vec(b"0123456789abcdef".to_vec());

        let fio = FaultyIo::new(mem.clone()).with_max_read_chunk(3);
        let mut scratch = Vec::new();
        assert_eq!(view_or_read(&fio, 2, 8, &mut scratch).unwrap(), b"23456789");
        let st = fio.stats();
        assert_eq!(st.read_calls, 1);
        assert_eq!(st.read_chunks, 3);
        assert_eq!(st.bytes_read, 8);
        assert_eq!(fio.inner().len().unwrap(), 16);
        assert!(!format!("{st:?}").is_empty());
        assert!(!format!("{fio:?}").is_empty());
        assert_eq!(st, st.clone());
        fio.reset_stats();
        assert_eq!(fio.stats(), FaultyStats::default());

        let mapped_ok = FaultyIo::new(mem.clone()).with_mapped_slice_enabled(true);
        assert_eq!(mapped_ok.mapped_slice(0, 4), Some(b"0123".as_slice()));
        let mapped_blocked = FaultyIo::new(mem.clone())
            .with_mapped_slice_enabled(true)
            .with_eof_at(8);
        assert!(mapped_blocked.mapped_slice(0, 4).is_none());

        let eof_io = FaultyIo::new(mem.clone())
            .with_max_read_chunk(4)
            .with_eof_at(6);
        assert_eq!(eof_io.len().unwrap(), 6);
        let mut buf = [0u8; 8];
        assert!(
            eof_io
                .read_at(2, &mut buf)
                .unwrap_err()
                .to_string()
                .contains("injected EOF 6")
        );
        assert_eq!(&buf[..4], b"2345");
        assert!(
            eof_io
                .read_at(6, &mut buf)
                .unwrap_err()
                .to_string()
                .contains("injected EOF 6")
        );

        let rb_early = FaultyIo::new(mem.clone())
            .with_eof_at(10)
            .with_read_byte_fault(5);
        assert!(
            rb_early
                .read_at(0, &mut buf)
                .unwrap_err()
                .to_string()
                .contains("injected read failure at byte 5")
        );
        assert_eq!(&buf[..5], b"01234");

        let eof_early = FaultyIo::new(mem.clone())
            .with_eof_at(3)
            .with_read_byte_fault(9);
        assert!(
            eof_early
                .read_at(0, &mut buf)
                .unwrap_err()
                .to_string()
                .contains("injected EOF 3")
        );
        assert_eq!(
            eof_early.read_at(u64::MAX, &mut buf).unwrap_err(),
            TiffError::Overflow("FaultyIo read end")
        );

        let rop = FaultyIo::new(mem.clone()).with_read_op_fault(FaultTrigger::AtOp(1));
        assert!(rop.read_at(0, &mut buf[..2]).is_ok());
        assert!(
            rop.read_at(0, &mut buf[..2])
                .unwrap_err()
                .to_string()
                .contains("injected read failure at op 1")
        );
        assert!(rop.read_at(0, &mut buf[..2]).is_ok());

        let mut ro_fio = FaultyIo::new(mem.clone()).with_read_only(true);
        assert_eq!(ro_fio.write_at(0, b"x"), Err(TiffError::ReadOnly));
        assert_eq!(ro_fio.truncate(1), Err(TiffError::ReadOnly));

        let mut wop = FaultyIo::new(MemIo::new())
            .with_write_op_fault(FaultTrigger::FromOp(1))
            .with_len_op_fault(FaultTrigger::AtOp(0))
            .with_truncate_op_fault(FaultTrigger::AtOp(0))
            .with_flush_op_fault(FaultTrigger::AtOp(0));
        wop.write_at(0, b"AB").unwrap();
        assert!(
            wop.write_at(2, b"CD")
                .unwrap_err()
                .to_string()
                .contains("injected write failure at op 1")
        );
        assert!(
            wop.len()
                .unwrap_err()
                .to_string()
                .contains("injected len failure")
        );
        assert!(
            wop.truncate(1)
                .unwrap_err()
                .to_string()
                .contains("injected truncate failure")
        );
        assert!(
            wop.flush()
                .unwrap_err()
                .to_string()
                .contains("injected flush failure")
        );
        assert_eq!(wop.len().unwrap(), 2);
        wop.truncate(1).unwrap();
        wop.flush().unwrap();

        let mut wbyte = FaultyIo::new(MemIo::new()).with_write_byte_fault(5);
        assert!(
            wbyte
                .write_at(2, b"ABCDEF")
                .unwrap_err()
                .to_string()
                .contains("injected write failure at byte 5")
        );
        assert_eq!(wbyte.inner().as_slice(), b"\0\0ABC");
        assert!(
            wbyte
                .write_at(5, b"X")
                .unwrap_err()
                .to_string()
                .contains("injected write failure at byte 5")
        );
        assert_eq!(
            wbyte.write_at(u64::MAX, b"XY").unwrap_err(),
            TiffError::Overflow("FaultyIo write end")
        );
        wbyte.write_at(0, b"Z").unwrap();
        assert_eq!(wbyte.into_inner().as_slice(), b"Z\0ABC");
    }

    #[test]
    fn file_io_buffered_io_len_cache_and_mem_io_guards() {
        use crate::common::OpenOptions;

        let mut path = std::env::temp_dir();
        path.push(format!(
            "libtiff_io_buf_test_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let payload = b"0123456789ABCDEF".to_vec();
        {
            let mut rw = FileIo::create(&path).unwrap();
            assert_eq!(rw.len().unwrap(), 0);
            rw.write_at(0, &payload).unwrap();
            // Writable FileIo updates cached_len immediately without flush and returns None for mapped_slice.
            assert_eq!(rw.len().unwrap(), 16);
            assert!(rw.mapped_slice(0, 4).is_none());
            rw.set_mmap_enabled(true);
            assert!(rw.mapped_slice(0, 4).is_none());
            rw.flush().unwrap();
            assert_eq!(rw.len().unwrap(), 16);
        }

        let mut ro = FileIo::open(&path).unwrap();
        // First len() populates cached_len; second hits AtomicU64 fast path.
        assert_eq!(ro.len().unwrap(), 16);
        assert_eq!(ro.len().unwrap(), 16);
        // Safe FileIo never exposes mapped_slice.
        assert!(ro.mapped_slice(4, 6).is_none());
        let mut buf = [0u8; 4];
        ro.read_at(12, &mut buf).unwrap();
        assert_eq!(&buf, b"CDEF");
        // Second read inside the same 8 KiB window is a pure hit.
        ro.read_at(4, &mut buf).unwrap();
        assert_eq!(&buf, b"4567");
        // Empty read is a no-op; EOF check rejects past end; overflow rejects.
        ro.read_at(0, &mut []).unwrap();
        let err = ro.read_at(14, &mut buf).unwrap_err();
        assert!(!err.to_string().is_empty());
        assert_eq!(
            ro.read_at(u64::MAX, &mut buf).unwrap_err(),
            TiffError::Overflow("FileIo read end")
        );

        // TiffIo::set_mmap_enabled(false) clears ReadWindow and falls back to pread.
        ro.set_mmap_enabled(false);
        assert!(ro.mapped_slice(0, 4).is_none());
        ro.read_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"0123");

        // FaultyIo exposes mapped_slice on MemIo and forwards set_mmap_enabled / set_alloc_tracker.
        let mem_backing = MemIo::from_vec(payload.clone());
        let mut faulty = FaultyIo::new(mem_backing).with_mapped_slice_enabled(true);
        assert_eq!(faulty.mapped_slice(0, 4).unwrap(), b"0123");
        faulty.set_mmap_enabled(false);
        assert!(faulty.mapped_slice(0, 4).is_none());
        faulty.set_mmap_enabled(true);
        assert_eq!(faulty.mapped_slice(0, 4).unwrap(), b"0123");
        let tracker = Arc::new(AllocTracker::new(&OpenOptions::default()));
        faulty.set_alloc_tracker(tracker);

        drop(ro);
        drop(faulty);
        let _ = std::fs::remove_file(&path);

        // MemIo set_mmap_enabled + write_at and truncate guard against > isize::MAX.
        let mut mem = MemIo::from_vec(vec![1, 2, 3, 4]);
        assert_eq!(mem.mapped_slice(0, 2).unwrap(), &[1, 2]);
        mem.set_mmap_enabled(false);
        assert!(mem.mapped_slice(0, 2).is_none());
        mem.set_mmap_enabled(true);
        assert_eq!(mem.mapped_slice(0, 2).unwrap(), &[1, 2]);
        let over_isize = (isize::MAX as u64).saturating_add(1);
        assert!(mem.write_at(over_isize, b"x").is_err());
        assert!(mem.truncate(over_isize).is_err());
        // Smaller than isize::MAX but unreservable (on 64-bit) hits try_reserve_exact cleanly.
        let huge = (isize::MAX as u64) - 8;
        assert!(mem.write_at(huge, b"x").is_err());
        assert!(mem.truncate(huge).is_err());
    }

    #[test]
    fn file_io_read_ahead_growth_and_budget_fallback() {
        use crate::common::OpenOptions;

        let path = std::env::temp_dir().join(format!(
            "libtiff_io_read_ahead_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let total_len = 512 * 1024usize;
        #[allow(clippy::cast_possible_truncation)]
        let data: Vec<u8> = (0..total_len)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 8)) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &data).unwrap();

        // Sequential reads grow window 8 KiB -> 64 KiB -> 256 KiB and handle straddling + jumps.
        {
            let mut ro = FileIo::open(&path).unwrap();
            let tracker = Arc::new(AllocTracker::new(&OpenOptions::default()));
            ro.set_alloc_tracker(Arc::clone(&tracker));

            let mut scratch = vec![0u8; 4000];
            let mut off = 0usize;
            while off + 4000 <= 320 * 1024 {
                ro.read_at(off as u64, &mut scratch).unwrap();
                assert_eq!(&scratch[..], &data[off..off + 4000]);
                off += 4000;
            }
            {
                let win = ro.read_window.lock().unwrap();
                assert_eq!(win.window_size, READ_WIN_MAX);
                assert_eq!(tracker.used_bytes(), READ_WIN_MAX as u64);
            }

            // Non-sequential backward jump resets window_size to READ_WIN_INIT while reading accurately.
            let mut small = [0u8; 16];
            ro.read_at(123, &mut small).unwrap();
            assert_eq!(&small[..], &data[123..139]);
            assert_eq!(ro.read_window.lock().unwrap().window_size, READ_WIN_INIT);

            // Medium read (> 64 KiB, < 256 KiB) bumps window size appropriately.
            let mut med = vec![0u8; 96 * 1024];
            ro.read_at(1000, &mut med).unwrap();
            assert_eq!(&med[..], &data[1000..1000 + 96 * 1024]);

            // Large read (>= 256 KiB) bypasses ReadWindow cleanly.
            let mut big = vec![0u8; 300 * 1024];
            ro.read_at(4096, &mut big).unwrap();
            assert_eq!(&big[..], &data[4096..4096 + 300 * 1024]);

            // Attaching a generous capped tracker reconciles an existing ReadWindow without dropping it.
            let mid_ro_tracker = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(512 * 1024),
                max_cumulated_mem_alloc: Some(512 * 1024),
                ..OpenOptions::default()
            }));
            ro.set_alloc_tracker(Arc::clone(&mid_ro_tracker));
            assert_eq!(mid_ro_tracker.used_bytes(), READ_WIN_MAX as u64);

            // Attaching a tight tracker after ReadWindow grew releases the oversized buffer.
            let tiny_tracker = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(4096),
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            }));
            ro.set_alloc_tracker(Arc::clone(&tiny_tracker));
            assert_eq!(tiny_tracker.used_bytes(), 0);
            assert_eq!(ro.read_window.lock().unwrap().buf.capacity(), 0);
            ro.read_at(77, &mut small).unwrap();
            assert_eq!(&small[..], &data[77..93]);
            assert_eq!(tiny_tracker.used_bytes(), 0);
        }

        // Capped at 16 KiB: initial 8 KiB window succeeds, growth to 64 KiB stays bounded at 8 KiB.
        {
            let mut ro = FileIo::open(&path).unwrap();
            let mid_tracker = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(16 * 1024),
                max_cumulated_mem_alloc: Some(16 * 1024),
                ..OpenOptions::default()
            }));
            ro.set_alloc_tracker(Arc::clone(&mid_tracker));
            let mut chunk = vec![0u8; 4096];
            for step in 0..8 {
                let off = step * 4096;
                ro.read_at(off as u64, &mut chunk).unwrap();
                assert_eq!(&chunk[..], &data[off..off + 4096]);
            }
            assert!(mid_tracker.used_bytes() <= 8 * 1024);
            // Read larger than capped 8 KiB window (both straddling and non-straddling) falls back cleanly.
            let mut larger = vec![0u8; 13 * 1024];
            ro.read_at(4096, &mut larger).unwrap();
            assert_eq!(&larger[..], &data[4096..4096 + 13 * 1024]);
            // EOF while straddling tail resets window cleanly.
            ro.read_at((total_len - 16) as u64, &mut chunk[..16])
                .unwrap();
            assert!(ro.read_at((total_len - 4) as u64, &mut chunk[..8]).is_err());
        }

        // Reading a directory fd exercises non-EOF I/O error paths on both buffered and uncached paths.
        #[cfg(unix)]
        {
            let mut dir_io = FileIo::open(std::env::temp_dir()).unwrap();
            let mut b = [0u8; 4];
            assert!(dir_io.read_at(0, &mut b).is_err());
            dir_io.set_mmap_enabled(false);
            assert!(dir_io.read_at(0, &mut b).is_err());
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn file_io_write_coalescing_append_aligned_and_budget() {
        use crate::common::OpenOptions;

        let path = std::env::temp_dir().join(format!(
            "libtiff_io_write_buf_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));

        // 1. Coalescing writes, odd-EOF append_aligned, non-overlapping & overlapping reads, Drop flush.
        {
            let mut f = FileIo::create(&path).unwrap();
            f.write_at(0, b"HDR").unwrap();
            assert_eq!(f.len().unwrap(), 3);
            // Empty write_at is a no-op; overflow write_at fails cleanly.
            f.write_at(3, &[]).unwrap();
            assert_eq!(
                f.write_at(u64::MAX, b"x").unwrap_err(),
                TiffError::Overflow("FileIo write end")
            );
            // append_aligned on odd EOF (3) pads 0u8 and aligns to 4.
            assert_eq!(f.append_aligned(b"STRIP0").unwrap(), 4);
            assert_eq!(f.len().unwrap(), 10);
            // append_aligned with odd EOF (11) and empty payload pads 1 zero byte.
            f.write_at(10, b"X").unwrap();
            assert_eq!(f.append_aligned(&[]).unwrap(), 12);
            assert_eq!(f.len().unwrap(), 12);
            // append_aligned on even EOF with empty payload is a no-op.
            assert_eq!(f.append_aligned(&[]).unwrap(), 12);
            assert_eq!(f.len().unwrap(), 12);

            // Overlapping read flushes WriteBuf to disk so OS read sees exact bytes.
            let mut back = [0u8; 12];
            f.read_at(0, &mut back).unwrap();
            assert_eq!(&back, b"HDR\0STRIP0X\0");

            // Non-contiguous write flushes pending WriteBuf first.
            f.write_at(12, b"AAA").unwrap();
            f.write_at(0, b"hdr").unwrap();
            let mut non_overlap = [0u8; 3];
            // Read at 12..15 flushes pending WriteBuf and reads flushed data directly.
            f.read_at(12, &mut non_overlap).unwrap();
            assert_eq!(&non_overlap, b"AAA");
            // Drop flushes any remaining buffered writes cleanly.
        }
        assert_eq!(&std::fs::read(&path).unwrap(), b"hdr\0STRIP0X\0AAA");

        // 2. Exceeding 64 KiB WriteBuf flushes cleanly, large writes bypass, truncate & into_file flush.
        {
            let mut f = FileIo::create(&path).unwrap();
            let block = vec![0x5Au8; 20 * 1024];
            for _ in 0..4 {
                let off = f.append_aligned(&block).unwrap();
                assert_eq!(off % 2, 0);
            }
            assert_eq!(f.len().unwrap(), 80 * 1024);
            // Large write (>= 64 KiB) flushes buffer and writes directly.
            let big = vec![0xA5u8; 70 * 1024];
            f.write_at(80 * 1024, &big).unwrap();
            assert_eq!(f.len().unwrap(), 150 * 1024);
            // Truncate flushes and updates cached_len.
            f.write_at(150 * 1024, b"TAIL").unwrap();
            f.truncate(100).unwrap();
            assert_eq!(f.len().unwrap(), 100);
            // Write again and flush via into_file().
            f.write_at(100, b"END").unwrap();
            let _raw = f.into_file();
        }
        let disk = std::fs::read(&path).unwrap();
        assert_eq!(disk.len(), 103);
        assert_eq!(&disk[100..], b"END");

        // 3. Capped AllocTracker reconciles or rejects 64 KiB WriteBuf cleanly.
        {
            let mut f = FileIo::create(&path).unwrap();
            // Pre-allocate WriteBuf before attaching trackers to test both reconciliation branches.
            f.write_at(0, b"A").unwrap();
            assert!(f.write_buf.lock().unwrap().buf.capacity() >= WRITE_BUF_CAP);
            let enough = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(128 * 1024),
                max_cumulated_mem_alloc: Some(128 * 1024),
                ..OpenOptions::default()
            }));
            f.set_alloc_tracker(Arc::clone(&enough));
            assert_eq!(enough.used_bytes(), WRITE_BUF_CAP as u64);
            let tiny = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(1024),
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            }));
            f.set_alloc_tracker(Arc::clone(&tiny));
            assert_eq!(tiny.used_bytes(), 0);
            assert_eq!(f.write_buf.lock().unwrap().buf.capacity(), 0);
            assert_eq!(f.append_aligned(b"BC").unwrap(), 2);
            assert_eq!(f.append_aligned(&[]).unwrap(), 4);
            assert_eq!(f.len().unwrap(), 4);
            assert_eq!(tiny.used_bytes(), 0);
            f.flush().unwrap();
        }
        assert_eq!(&std::fs::read(&path).unwrap(), b"A\0BC");

        // 4. Read-only append_aligned returns ReadOnly.
        let mut ro = FileIo::open(&path).unwrap();
        assert_eq!(ro.append_aligned(b"x"), Err(TiffError::ReadOnly));
        drop(ro);
        let _ = std::fs::remove_file(&path);
    }

    fn assert_alloc_limit_err<T: core::fmt::Debug>(res: Result<T>) {
        let err = res.expect_err("expected AllocationLimitExceeded");
        assert_eq!(
            core::mem::discriminant(&err),
            core::mem::discriminant(&TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            }),
            "expected AllocationLimitExceeded, got {err:?}"
        );
    }

    #[test]
    fn cov_io_remaining_branches_and_errors() {
        use crate::common::OpenOptions;

        // 1. MemIo::with_mapped_slice, view_or_read empty/pre-sized scratch, len/read_at errors, OOM,
        //    and FaultyIo read failure in inner.read_at.
        let no_map = MemIo::from_vec(vec![1, 2, 3, 4]).with_mapped_slice(false);
        assert_eq!(no_map.mapped_slice(0, 2), None);

        let unmapped_fio = FaultyIo::new(MemIo::from_vec(b"abcdef".to_vec()));
        let mut grow_scratch = Vec::new();
        assert_eq!(
            view_or_read(&unmapped_fio, 1, 4, &mut grow_scratch).unwrap(),
            b"bcde"
        );
        let mut pre_scratch = Vec::with_capacity(16);
        assert_eq!(
            view_or_read(&unmapped_fio, 1, 4, &mut pre_scratch).unwrap(),
            b"bcde"
        );
        let len_err_io = CustomIo::from_callbacks(
            |_, _| Ok(()),
            || Err(TiffError::Io("injected len error".into())),
        );
        len_err_io.read_at(0, &mut [0u8; 1]).unwrap();
        assert!(view_or_read(&len_err_io, 0, 1, &mut grow_scratch).is_err());
        assert!(view_or_read(&no_map, u64::MAX, 4, &mut grow_scratch).is_err());
        let read_err_io = CustomIo::from_callbacks(
            |_, _| Err(TiffError::Io("injected read error".into())),
            || Ok(8),
        );
        assert!(view_or_read(&read_err_io, 0, 4, &mut grow_scratch).is_err());

        let huge_len = (isize::MAX as usize) - 8;
        let fake_huge_io = CustomIo::from_callbacks(|_, _| Ok(()), || Ok((isize::MAX as u64) - 8));
        fake_huge_io.read_at(0, &mut [0u8; 1]).unwrap();
        assert_alloc_limit_err(view_or_read(&fake_huge_io, 0, huge_len, &mut Vec::new()));

        let faulty_inner = FaultyIo::new(read_err_io);
        assert!(faulty_inner.read_at(0, &mut [0u8; 4]).is_err());

        let rb_only =
            FaultyIo::new(MemIo::from_vec(b"0123456789".to_vec())).with_read_byte_fault(4);
        let mut buf6 = [0u8; 6];
        let err = rb_only.read_at(0, &mut buf6).unwrap_err();
        assert!(err.to_string().contains("injected read failure at byte 4"));

        // 2. ReadWindow::clear_and_release with active reservation, ReadWindow::try_prepare OOM rollback,
        //    read_at_partial short-at-EOF & min_bytes == 0, and read_at_uncached empty.
        let uncapped = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut win_res = ReadWindow {
            res: Some(OwnedAllocReservation::zero(Arc::clone(&uncapped))),
            ..Default::default()
        };
        assert!(win_res.try_prepare(16));
        assert_eq!(win_res.res.as_ref().unwrap().bytes(), 16);
        assert!(!win_res.try_prepare(huge_len));
        assert_eq!(win_res.res.as_ref().unwrap().bytes(), 16);
        let mut win_no_res = ReadWindow::default();
        assert!(!win_no_res.try_prepare(huge_len));

        let path = std::env::temp_dir().join(format!(
            "libtiff_io_cov_edge_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, b"0123456789").unwrap();
        {
            let mut ro = FileIo::open(&path).unwrap();
            let tracker = Arc::new(AllocTracker::new(&OpenOptions::default()));
            ro.set_alloc_tracker(Arc::clone(&tracker));
            let mut b4 = [0u8; 4];
            ro.read_at(0, &mut b4).unwrap();
            assert_eq!(&b4, b"0123");
            assert_eq!(tracker.used_bytes(), READ_WIN_INIT as u64);
            ro.set_mmap_enabled(false);
            assert_eq!(tracker.used_bytes(), 0);
            ro.read_at_uncached(0, &mut []).unwrap();
            assert_eq!(ro.read_at_partial(10, &mut b4, 0).unwrap(), 0);

            let ro2 = FileIo::open(&path).unwrap();
            let mut b8 = [0u8; 8];
            let eof_err = ro2.read_at(6, &mut b8).unwrap_err();
            assert!(eof_err.to_string().contains("unexpected EOF"));
            drop(ro2.into_file());
        }

        // 2b. FileIo buffered & raw non-extending overwrites (`end <= logical_len`).
        {
            let mut rw = FileIo::open_rw(&path).unwrap();
            rw.write_at(0, &vec![b'A'; 70 * 1024]).unwrap();
            rw.write_at(0, &vec![b'B'; 65 * 1024]).unwrap();
            rw.write_at(0, b"C").unwrap();
            rw.write_at(1, b"D").unwrap();
            rw.flush().unwrap();
            assert_eq!(rw.len().unwrap(), (70 * 1024) as u64);
        }

        // 3. Capped tracker attached BEFORE first write exercises lazy WriteBuf reservation & OOM,
        //    write_all_raw(&[]) no-op, odd-file empty-WriteBuf append_aligned, and O_RDONLY write/flush/truncate errors.
        let path_odd = std::env::temp_dir().join(format!(
            "libtiff_io_cov_odd_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path_odd, b"X").unwrap();
        {
            let mut f = FileIo::open_rw(&path_odd).unwrap();
            let enough = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(128 * 1024),
                max_cumulated_mem_alloc: Some(128 * 1024),
                ..OpenOptions::default()
            }));
            f.set_alloc_tracker(Arc::clone(&enough));
            assert_eq!(enough.used_bytes(), 0);
            assert_eq!(f.append_aligned(b"YZ").unwrap(), 2);
            assert_eq!(enough.used_bytes(), WRITE_BUF_CAP as u64);
            f.write_all_raw(0, &[]).unwrap();
            f.flush().unwrap();
            assert_eq!(f.len().unwrap(), 4);
        }
        assert_eq!(&std::fs::read(&path_odd).unwrap(), b"X\0YZ");

        std::fs::write(&path_odd, b"X").unwrap();
        {
            let mut f_tiny = FileIo::open_rw(&path_odd).unwrap();
            let tiny = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(1024),
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            }));
            f_tiny.set_alloc_tracker(tiny);
            assert_eq!(f_tiny.append_aligned(&[]).unwrap(), 2);
            assert_eq!(f_tiny.len().unwrap(), 2);

            let huge_cap_tracker = Arc::new(AllocTracker::new(&OpenOptions {
                max_cumulated_mem_alloc: Some(u64::MAX),
                ..OpenOptions::default()
            }));
            f_tiny.set_alloc_tracker(Arc::clone(&huge_cap_tracker));
            let mut wb_oom = WriteBuf::default();
            assert!(!f_tiny.prepare_write_buf_with_cap(&mut wb_oom, huge_len));
            assert_eq!(huge_cap_tracker.used_bytes(), 0);

            let f_uncapped = FileIo::open_rw(&path_odd).unwrap();
            let mut wb_untracked = WriteBuf::default();
            assert!(!f_uncapped.prepare_write_buf_with_cap(&mut wb_untracked, huge_len));
        }
        assert_eq!(&std::fs::read(&path_odd).unwrap(), b"X\0");

        // O_RDONLY File descriptor wrapped as writable triggers OS write/flush/truncate errors cleanly.
        std::fs::write(&path, b"ABCD").unwrap();
        {
            let mut bad_w = FileIo::from_file(File::open(&path).unwrap(), false);
            bad_w.write_at(0, b"Z").unwrap();
            assert!(bad_w.read_at(0, &mut [0u8; 1]).is_err());
            bad_w.write_at(0, b"Z").unwrap();
            assert!(bad_w.write_at(0, b"Q").is_err());
            bad_w.write_at(0, b"Z").unwrap();
            assert!(bad_w.append_aligned(b"Y").is_err());
            bad_w.write_at(0, b"Z").unwrap();
            assert!(bad_w.flush().is_err());
            assert_eq!(bad_w.len().unwrap(), 4);
            assert!(bad_w.write_at(0, &vec![0u8; 70 * 1024]).is_err());
            assert_eq!(bad_w.len().unwrap(), 4);
            bad_w.write_at(0, b"Z").unwrap();
            assert!(bad_w.truncate(2).is_err());
            assert_eq!(bad_w.len().unwrap(), 4);
        }
        std::fs::write(&path_odd, b"X").unwrap();
        {
            let mut bad_odd = FileIo::from_file(File::open(&path_odd).unwrap(), false);
            let tiny = Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(1024),
                max_cumulated_mem_alloc: Some(1024),
                ..OpenOptions::default()
            }));
            bad_odd.set_alloc_tracker(tiny);
            assert!(bad_odd.append_aligned(&[]).is_err());
            assert_eq!(bad_odd.len().unwrap(), 1);
        }

        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&path_odd).unwrap();
    }

    #[test]
    fn file_io_read_after_sparse_and_alignment_gap_flushes_write_buf() {
        let path = std::env::temp_dir().join(format!(
            "libtiff_io_sparse_gap_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));

        // 1. Sparse write gap before buffered write matches MemIo and POSIX pwrite+pread.
        {
            let mut mem = MemIo::new();
            mem.write_at(0, b"12345678").unwrap();
            mem.write_at(100, b"HI").unwrap();

            let mut f = FileIo::create(&path).unwrap();
            f.write_at(0, b"12345678").unwrap();
            f.write_at(100, b"HI").unwrap();
            assert_eq!(f.len().unwrap(), 102);

            let mut mem_gap = [0xAAu8; 10];
            let mut file_gap = [0xAAu8; 10];
            mem.read_at(50, &mut mem_gap).unwrap();
            f.read_at(50, &mut file_gap).unwrap();
            assert_eq!(file_gap, [0u8; 10]);
            assert_eq!(file_gap, mem_gap);

            let mut head = [0u8; 8];
            let mut tail = [0u8; 2];
            f.read_at(0, &mut head).unwrap();
            f.read_at(100, &mut tail).unwrap();
            assert_eq!(&head, b"12345678");
            assert_eq!(&tail, b"HI");
        }

        // 2. Odd-EOF alignment gap before buffered write also succeeds.
        {
            let mut f = FileIo::create(&path).unwrap();
            f.write_at(0, &[1u8; 11]).unwrap();
            f.write_at(12, b"IFD!").unwrap();
            assert_eq!(f.len().unwrap(), 16);

            let mut pad = [0xAAu8; 1];
            f.read_at(11, &mut pad).unwrap();
            assert_eq!(pad, [0u8]);

            let mut ifd = [0u8; 4];
            f.read_at(12, &mut ifd).unwrap();
            assert_eq!(&ifd, b"IFD!");

            let mut oob = [0u8; 2];
            assert!(
                f.read_at(15, &mut oob)
                    .unwrap_err()
                    .to_string()
                    .contains("unexpected EOF")
            );
        }

        std::fs::remove_file(&path).unwrap();
    }
}
