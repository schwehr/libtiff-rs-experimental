// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Open, close, flush, stream callback accessor, and version C ABI exports.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use crate::abi_types::{
    ThandleT, Tiff, TiffCloseProc, TiffMapFileProc, TiffOpenOptions, TiffReadWriteProc,
    TiffSeekProc, TiffSizeProc, TiffUnmapFileProc,
};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{IfdReadOptions, OpenOptions, TiffFile};
use crate::errors::emit_tif_error;
use crate::fields::apply_c_tag_extender;
use crate::handle::{CabiTiff, borrow_tif, borrow_tif_mut, c_char_ptr_lossy};
use crate::io_adapter::{CabiIo, cstr_to_string, to_cstring_lossy};
use crate::options::CabiOpenOptions;

const LIBTIFF_VERSION_STR: &CStr = c"LIBTIFF, Version 4.7.2\nlibtiff-rs-experimental (Apache-2.0)";

fn parse_mode_int(mode: &str) -> c_int {
    let first = mode.as_bytes().first().copied().unwrap_or(b'r');
    match first {
        b'r' if !mode.contains('+') => 0,
        _ => 2,
    }
}

fn core_open_opts(cabi_opts: &CabiOpenOptions) -> OpenOptions {
    let mut opts = OpenOptions::default();
    if cabi_opts.max_single_mem_alloc > 0 {
        opts.max_single_mem_alloc = Some(cabi_opts.max_single_mem_alloc);
    }
    if cabi_opts.max_cumulated_mem_alloc > 0 {
        opts.max_cumulated_mem_alloc = Some(cabi_opts.max_cumulated_mem_alloc);
    }
    opts
}

fn emit_open_failure(opts: &CabiOpenOptions, module: &str, msg: &str) {
    if opts.error_handler.is_some() {
        let c_mod = to_cstring_lossy(module);
        let c_msg = to_cstring_lossy(msg);
        crate::errors::emit_tif_error_with_opts(opts, c_mod.as_ptr(), &c_msg);
        return;
    }
    emit_tif_error(ptr::null_mut(), module, msg, &[]);
}

fn parse_mode_flags(mode: &str) -> (bool, bool) {
    let allow_mmap = mode.starts_with('r') && !mode.contains('+') && !mode.contains('m');
    let mut defer_strile = false;
    for ch in mode.bytes() {
        if matches!(ch, b'O' | b'D') {
            defer_strile = true;
        }
    }
    (allow_mmap, defer_strile)
}

fn finalize_open(
    io: CabiIo,
    name: &str,
    mode_str: &str,
    cabi_opts: CabiOpenOptions,
    module: &str,
) -> *mut Tiff {
    let open_opts = core_open_opts(&cabi_opts);
    let (_, defer_strile) = parse_mode_flags(mode_str);
    let mut read_opts = IfdReadOptions::default();
    if defer_strile {
        read_opts.defer_strile_load = true;
    }
    let mode_int = parse_mode_int(mode_str);
    let file = match TiffFile::open_with_options(io, mode_str, open_opts, read_opts) {
        Ok(f) => f,
        Err(e) => {
            emit_open_failure(&cabi_opts, module, &format!("{name}: {e}"));
            return ptr::null_mut();
        }
    };
    let is_readable_ifd = !mode_str.starts_with('w') && !mode_str.contains('h');
    if is_readable_ifd && let Err(msg) = crate::directory::validate_readable_main_ifd_dims(&file) {
        emit_open_failure(&cabi_opts, module, &format!("{name}: {msg}"));
        return ptr::null_mut();
    }
    let boxed = Box::new(CabiTiff::new(file, name, mode_int, cabi_opts));
    let raw_tif = Box::into_raw(boxed).cast::<Tiff>();
    apply_c_tag_extender(raw_tif);
    if is_readable_ifd {
        crate::directory::warn_unknown_tags_if_enabled(raw_tif);
    }
    raw_tif
}

/// Returns the `LIBTIFF, Version ...` banner string (`TIFFGetVersion`).
#[unsafe(no_mangle)]
pub extern "C" fn TIFFGetVersion() -> *const c_char {
    catch_c(ptr::null(), || LIBTIFF_VERSION_STR.as_ptr())
}

pub(crate) fn codec_max_compression_ratio(compression_id: u16, image_width: u64) -> u64 {
    match compression_id {
        1 => 1,
        2 | 3 | 32771 => 250,
        4 => image_width,
        5 => 1400,
        7 => 256,
        8 | 32946 => 1032,
        32773 => 64,
        32909 => 4128,
        34925 => 7000,
        50001 => 78146,
        _ => 0,
    }
}

/// Returns the maximum compression ratio guard configured for the active codec (`TIFFGetMaxCompressionRatio`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetMaxCompressionRatio(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        let compression = handle
            .file_ref()
            .get_field_defaulted(259)
            .and_then(|v| v.first_u64())
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(1);
        let image_width = if compression == 4 {
            handle
                .file_ref()
                .get_field(256)
                .and_then(|v| v.first_u64())
                .unwrap_or(0)
        } else {
            0
        };
        codec_max_compression_ratio(compression, image_width)
    })
}

/// Opens or creates a TIFF file by path (`TIFFOpen`).
///
/// # Safety
///
/// `filename` and `mode` must be null or valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpen(filename: *const c_char, mode: *const c_char) -> *mut Tiff {
    // SAFETY: Delegates directly to `TIFFOpenExt` with null options.
    unsafe { TIFFOpenExt(filename, mode, ptr::null_mut()) }
}

/// Opens or creates a TIFF file by path with [`TiffOpenOptions`] (`TIFFOpenExt`).
///
/// # Safety
///
/// `filename` and `mode` must be valid NUL-terminated C strings; `opts` must be null or
/// allocated by `TIFFOpenOptionsAlloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenExt(
    filename: *const c_char,
    mode: *const c_char,
    opts: *mut TiffOpenOptions,
) -> *mut Tiff {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `opts` is null or live `TIFFOpenOptions`.
        let cabi_opts = unsafe { CabiOpenOptions::clone_from_ptr(opts) };
        if filename.is_null() || mode.is_null() {
            emit_open_failure(&cabi_opts, "TIFFOpen", "null filename or mode");
            return ptr::null_mut();
        }
        // SAFETY: Caller guarantees non-null `filename` and `mode` are valid C strings.
        let name_cstr = unsafe { CStr::from_ptr(filename) };
        let name = name_cstr.to_string_lossy();
        // SAFETY: Checked `mode.is_null()` above.
        let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();

        let (allow_mmap, _) = parse_mode_flags(&mode_str);
        #[cfg(unix)]
        {
            match crate::io_adapter::open_unix_path(name_cstr, &mode_str) {
                Ok(fd) => {
                    let io = CabiIo::from_fd_with_mode(fd, allow_mmap);
                    let raw = finalize_open(io, &name, &mode_str, cabi_opts, "TIFFOpen");
                    if raw.is_null() {
                        let _ = crate::ffi_externs::posix_close(fd);
                    }
                    raw
                }
                Err(msg) => {
                    emit_open_failure(&cabi_opts, "TIFFOpen", &msg);
                    ptr::null_mut()
                }
            }
        }
        #[cfg(not(unix))]
        {
            match crate::io_adapter::open_std_file_with_mode(
                std::path::Path::new(&*name),
                &mode_str,
            ) {
                Ok(file) => {
                    let io = CabiIo::from_std_file(file, allow_mmap);
                    finalize_open(io, &name, &mode_str, cabi_opts, "TIFFOpen")
                }
                Err(msg) => {
                    emit_open_failure(&cabi_opts, "TIFFOpen", &msg);
                    ptr::null_mut()
                }
            }
        }
    })
}

/// Opens a TIFF file using an existing OS file descriptor (`TIFFFdOpen`).
///
/// # Safety
///
/// `name` and `mode` must be null or valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFdOpen(
    fd: c_int,
    name: *const c_char,
    mode: *const c_char,
) -> *mut Tiff {
    // SAFETY: Delegates directly to `TIFFFdOpenExt` with null options.
    unsafe { TIFFFdOpenExt(fd, name, mode, ptr::null_mut()) }
}

/// Opens a TIFF file using an existing OS file descriptor and [`TiffOpenOptions`].
///
/// # Safety
///
/// `name` and `mode` must be valid NUL-terminated C strings; `opts` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFdOpenExt(
    fd: c_int,
    name: *const c_char,
    mode: *const c_char,
    opts: *mut TiffOpenOptions,
) -> *mut Tiff {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `opts` is null or live `TIFFOpenOptions`.
        let cabi_opts = unsafe { CabiOpenOptions::clone_from_ptr(opts) };
        if fd < 0 {
            emit_open_failure(&cabi_opts, "TIFFFdOpen", "invalid file descriptor");
            return ptr::null_mut();
        }
        let name_str = c_char_ptr_lossy(name).unwrap_or_else(|| String::from("<fd>"));
        let Some(mode_str) = c_char_ptr_lossy(mode) else {
            emit_open_failure(&cabi_opts, "TIFFFdOpen", "null mode");
            return ptr::null_mut();
        };
        let (allow_mmap, _) = parse_mode_flags(&mode_str);
        let io = CabiIo::from_fd_with_mode(fd, allow_mmap);
        finalize_open(io, &name_str, &mode_str, cabi_opts, "TIFFFdOpen")
    })
}

/// Opens a TIFF handle over user-supplied stream callbacks (`TIFFClientOpen`).
///
/// # Safety
///
/// `name` and `mode` must be valid C strings; callback function pointers must match
/// the `<tiffio.h>` signatures and remain valid until `TIFFClose`/`TIFFCleanup`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn TIFFClientOpen(
    name: *const c_char,
    mode: *const c_char,
    clientdata: ThandleT,
    readproc: TiffReadWriteProc,
    writeproc: TiffReadWriteProc,
    seekproc: TiffSeekProc,
    closeproc: TiffCloseProc,
    sizeproc: TiffSizeProc,
    mapproc: TiffMapFileProc,
    unmapproc: TiffUnmapFileProc,
) -> *mut Tiff {
    // SAFETY: Delegates to `TIFFClientOpenExt` with null options.
    unsafe {
        TIFFClientOpenExt(
            name,
            mode,
            clientdata,
            readproc,
            writeproc,
            seekproc,
            closeproc,
            sizeproc,
            mapproc,
            unmapproc,
            ptr::null_mut(),
        )
    }
}

/// Opens a TIFF handle over user-supplied stream callbacks with [`TiffOpenOptions`].
///
/// # Safety
///
/// `name` and `mode` must be valid C strings; `opts` must be null or live; callbacks must
/// adhere to `<tiffio.h>` contracts.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn TIFFClientOpenExt(
    name: *const c_char,
    mode: *const c_char,
    clientdata: ThandleT,
    readproc: TiffReadWriteProc,
    writeproc: TiffReadWriteProc,
    seekproc: TiffSeekProc,
    closeproc: TiffCloseProc,
    sizeproc: TiffSizeProc,
    mapproc: TiffMapFileProc,
    unmapproc: TiffUnmapFileProc,
    opts: *mut TiffOpenOptions,
) -> *mut Tiff {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `opts` is null or live `TIFFOpenOptions`.
        let cabi_opts = unsafe { CabiOpenOptions::clone_from_ptr(opts) };
        let name_str = c_char_ptr_lossy(name).unwrap_or_else(|| String::from("<client>"));
        let Some(mode_str) = c_char_ptr_lossy(mode) else {
            emit_open_failure(&cabi_opts, "TIFFClientOpen", "null mode");
            return ptr::null_mut();
        };
        if readproc.is_none()
            || writeproc.is_none()
            || seekproc.is_none()
            || closeproc.is_none()
            || sizeproc.is_none()
        {
            emit_open_failure(
                &cabi_opts,
                "TIFFClientOpen",
                "readproc, writeproc, seekproc, closeproc, and sizeproc must be non-null",
            );
            return ptr::null_mut();
        }
        let (allow_mmap, _) = parse_mode_flags(&mode_str);
        let io = CabiIo::from_client_procs(
            -1, clientdata, readproc, writeproc, seekproc, closeproc, sizeproc, mapproc, unmapproc,
            allow_mmap,
        );
        finalize_open(io, &name_str, &mode_str, cabi_opts, "TIFFClientOpen")
    })
}

/// Windows UTF-16 wide-path open (`TIFFOpenW`).
///
/// # Safety
///
/// `name` must be a valid NUL-terminated UTF-16 string and `mode` a valid NUL-terminated ASCII string.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenW(name: *const u16, mode: *const c_char) -> *mut Tiff {
    // SAFETY: Delegates directly to `TIFFOpenWExt`.
    unsafe { TIFFOpenWExt(name, mode, ptr::null_mut()) }
}

/// Windows UTF-16 wide-path open with options (`TIFFOpenWExt`).
///
/// # Safety
///
/// `name` must be NUL-terminated UTF-16, `mode` valid C string, and `opts` null or live.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFOpenWExt(
    name: *const u16,
    mode: *const c_char,
    opts: *mut TiffOpenOptions,
) -> *mut Tiff {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `opts` is null or live `TIFFOpenOptions`.
        let cabi_opts = unsafe { CabiOpenOptions::clone_from_ptr(opts) };
        if name.is_null() {
            emit_open_failure(&cabi_opts, "TIFFOpenW", "null wide path");
            return ptr::null_mut();
        }
        let mut len = 0usize;
        // SAFETY: Caller guarantees `name` is NUL-terminated UTF-16.
        while unsafe { *name.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: Verified `len` non-zero/terminated `u16` elements.
        let slice = unsafe { std::slice::from_raw_parts(name, len) };
        let os_str = std::os::windows::ffi::OsStringExt::from_wide(slice);
        let Some(mode_str) = c_char_ptr_lossy(mode) else {
            emit_open_failure(&cabi_opts, "TIFFOpenW", "null mode");
            return ptr::null_mut();
        };
        let (allow_mmap, _) = parse_mode_flags(&mode_str);
        match crate::io_adapter::open_std_file_with_mode(std::path::Path::new(&os_str), &mode_str) {
            Ok(file) => {
                let io = CabiIo::from_std_file(file, allow_mmap);
                let disp = os_str.to_string_lossy().into_owned();
                finalize_open(io, &disp, &mode_str, cabi_opts, "TIFFOpenW")
            }
            Err(msg) => {
                emit_open_failure(&cabi_opts, "TIFFOpenW", &msg);
                ptr::null_mut()
            }
        }
    })
}

/// Flushes dirty directory/raster data, closes the stream, and frees `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` pointer that has not already been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFClose(tif: *mut Tiff) {
    catch_c((), || {
        if tif.is_null() {
            return;
        }
        // Only writable or dirty-directory handles need flushing on close; skipping `TIFFFlush`
        // on clean read-only handles avoids redundant strile/directory flush overhead.
        // SAFETY: Caller guarantees `tif` is a valid non-null `*mut TIFF` exclusively owned before close.
        let needs_flush = unsafe { crate::handle::borrow_tif(tif) }
            .is_some_and(|h| h.mode_int != 0 || h.dir_dirty);
        if needs_flush {
            // SAFETY: `tif` is non-null and exclusively owned before teardown.
            let _ = unsafe { TIFFFlush(tif) };
        }
        // SAFETY: Caller transfers ownership back from `Box::into_raw` created in `finalize_open`.
        let boxed = unsafe { Box::from_raw(tif.cast::<CabiTiff>()) };
        let CabiTiff { file, .. } = *boxed;
        file.into_io().close_stream_owned();
    });
}

/// Flushes dirty directory/raster data if writable, unmaps without calling `closeproc`, and frees `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` pointer that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCleanup(tif: *mut Tiff) {
    catch_c((), || {
        if tif.is_null() {
            return;
        }
        // SAFETY: Short-lived read borrow ends before calling `TIFFFlush` / `Box::from_raw`.
        let should_flush = unsafe { borrow_tif(tif) }.is_some_and(|h| h.mode_int != 0);
        if should_flush {
            // SAFETY: Handle is writable and live before teardown.
            let _ = unsafe { TIFFFlush(tif) };
        }
        // SAFETY: Caller transfers ownership back from `Box::into_raw` created in `finalize_open`.
        let boxed = unsafe { Box::from_raw(tif.cast::<CabiTiff>()) };
        let CabiTiff { file, .. } = *boxed;
        file.into_io().unmap_stream();
    });
}

/// Flushes buffered raster data and dirty directory state to disk (`1` on ok, `0` on err).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFlush(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        if !handle.pending_subifds.is_empty() && handle.dir_dirty {
            // SAFETY: Caller guarantees exclusive borrow for finalizing active SubIFD chain.
            return unsafe { crate::directory::TIFFWriteDirectory(tif) };
        }
        match handle.file_mut().flush() {
            Ok(()) => {
                handle.invalidate_strile_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFFlush", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Flushes buffered scanline/strip data without rewriting the directory (`1` on ok, `0` on err).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFlushData(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().flush_data() {
            Ok(()) => {
                handle.invalidate_strile_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFFlushData", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Returns the filename stored on `tif` (`NULL` when `tif` is null).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFileName(tif: *const Tiff) -> *const c_char {
    catch_c(ptr::null(), || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(ptr::null(), |h| h.file_name.as_ptr())
    })
}

/// Replaces the filename string on `tif` and returns the previous filename pointer.
///
/// # Safety
///
/// `tif` must be null or live; `name` must be null or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetFileName(tif: *mut Tiff, name: *const c_char) -> *const c_char {
    catch_c(ptr::null(), || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return ptr::null();
        };
        // SAFETY: Caller guarantees `name` is null or a valid NUL-terminated C string.
        let next =
            unsafe { cstr_to_string(name) }.map_or_else(Default::default, |s| to_cstring_lossy(&s));
        let prev = std::mem::replace(&mut handle.file_name, next);
        let prev_ptr = prev.as_ptr();
        handle.retired_names.push(prev);
        prev_ptr
    })
}

/// Returns the OS file descriptor associated with `tif` (`-1` when not fd-backed).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFileno(tif: *const Tiff) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(-1, |h| h.file_ref().io().fd())
    })
}

/// Updates the stored OS file descriptor on `tif`, returning the previous descriptor.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetFileno(tif: *mut Tiff, fd: c_int) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        unsafe { borrow_tif_mut(tif) }.map_or(-1, |h| h.file_ref().io().set_fd(fd))
    })
}

/// Returns the C open-mode bitmask (`O_RDONLY`, `O_RDWR`, etc.).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetMode(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| h.mode_int)
    })
}

/// Replaces the C open-mode bitmask on `tif` and returns the previous mode.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetMode(tif: *mut Tiff, mode: c_int) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let prev = handle.mode_int;
        handle.mode_int = mode;
        prev
    })
}

/// Returns the opaque `clientdata` handle passed to `TIFFClientOpen` / `TIFFFdOpen`.
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFClientdata(tif: *const Tiff) -> ThandleT {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(ptr::null_mut(), |h| h.file_ref().io().clientdata())
    })
}

/// Replaces `clientdata` on `tif` and returns the previous `thandle_t`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetClientdata(tif: *mut Tiff, new_value: ThandleT) -> ThandleT {
    catch_c(ptr::null_mut(), || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        unsafe { borrow_tif_mut(tif) }.map_or(ptr::null_mut(), |h| {
            h.file_ref().io().set_clientdata(new_value)
        })
    })
}

/// Returns the read callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetReadProc(tif: *mut Tiff) -> TiffReadWriteProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().read_proc())
    })
}

/// Returns the write callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetWriteProc(tif: *mut Tiff) -> TiffReadWriteProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().write_proc())
    })
}

/// Returns the seek callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetSeekProc(tif: *mut Tiff) -> TiffSeekProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().seek_proc())
    })
}

/// Returns the close callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetCloseProc(tif: *mut Tiff) -> TiffCloseProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().close_proc())
    })
}

/// Returns the stream-size callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetSizeProc(tif: *mut Tiff) -> TiffSizeProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().size_proc())
    })
}

/// Returns the memory-map callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetMapFileProc(tif: *mut Tiff) -> TiffMapFileProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().map_proc())
    })
}

/// Returns the memory-unmap callback registered on `tif`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetUnmapFileProc(tif: *mut Tiff) -> TiffUnmapFileProc {
    catch_c(None, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.and_then(|h| h.file_ref().io().unmap_proc())
    })
}

/// Looks up named client auxiliary data stored via [`TIFFSetClientInfo`].
///
/// # Safety
///
/// `tif` must be null or live; `name` must be null or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetClientInfo(tif: *mut Tiff, name: *const c_char) -> *mut c_void {
    catch_c(ptr::null_mut(), || {
        if name.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return ptr::null_mut();
        };
        // SAFETY: Caller guarantees non-null `name` is a valid C string.
        let target = unsafe { CStr::from_ptr(name) };
        handle
            .client_info
            .iter()
            .rev()
            .find(|(k, _)| k.as_c_str() == target)
            .map_or(ptr::null_mut(), |&(_, ptr_val)| ptr_val)
    })
}

/// Stores named client auxiliary data on `tif` (`TIFFSetClientInfo`).
///
/// # Safety
///
/// `tif` must be null or live; `name` must be null or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetClientInfo(tif: *mut Tiff, data: *mut c_void, name: *const c_char) {
    catch_c((), || {
        if name.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return;
        };
        // SAFETY: Caller guarantees non-null `name` is a valid C string.
        let key = unsafe { CStr::from_ptr(name) }.to_owned();
        if let Some(entry) = handle.client_info.iter_mut().find(|(k, _)| *k == key) {
            entry.1 = data;
        } else {
            handle.client_info.push((key, data));
        }
    });
}
