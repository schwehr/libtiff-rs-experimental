// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Scanline, strip, tile, buffer setup, and geometry C ABI entrypoints.

use std::ffi::{c_int, c_void};

use crate::abi_types::{Tiff, TmsizeT, TsampleT, TstripT, TtileT};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{Result as CoreResult, TiffFile, TiffIo};
use crate::errors::emit_tif_error;
use crate::fields::FaxFillTlsGuard;
use crate::handle::{CabiTiff, borrow_tif, borrow_tif_mut};
use crate::io_adapter::CabiIo;

fn clamp_usize_to_tmsize(v: usize) -> TmsizeT {
    TmsizeT::try_from(v).unwrap_or(-1)
}

type StrileDecodeFn<'a> = &'a mut dyn FnMut(&mut TiffFile<CabiIo>, &mut [u8]) -> CoreResult<usize>;

#[allow(clippy::needless_pass_by_value)]
fn core_err_to_string(err: crate::core_bridge::raster::TiffError) -> String {
    err.to_string()
}

fn read_strile_raw(
    handle: &mut CabiTiff,
    expected_len: usize,
    buf: *mut c_void,
    size: TmsizeT,
    decode: StrileDecodeFn<'_>,
) -> std::result::Result<TmsizeT, String> {
    if buf.is_null() || expected_len == 0 {
        return Ok(-1);
    }
    if size == 0 {
        return Ok(-1);
    }
    if isize::try_from(expected_len).is_err() {
        return Err(String::from("strile buffer size overflows tmsize_t"));
    }
    let stream_cap = handle
        .file
        .io()
        .len()
        .ok()
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(usize::MAX);
    let req_len = if size < 0 {
        usize::MAX
    } else {
        size.cast_unsigned()
    };
    let target_len = expected_len.min(req_len).min(stream_cap);
    if target_len == 0 {
        return Ok(0);
    }
    // SAFETY: Caller guarantees `buf` can hold at least `target_len` bytes (`<= size` or full raw size).
    let dst = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), target_len) };
    let decoded = decode(&mut handle.file, dst).map_err(core_err_to_string)?;
    Ok(clamp_usize_to_tmsize(decoded.min(req_len)))
}

fn read_strile_decoded(
    handle: &mut CabiTiff,
    expected_len: usize,
    strile_idx: Option<u32>,
    buf: *mut c_void,
    size: TmsizeT,
    decode: StrileDecodeFn<'_>,
) -> std::result::Result<TmsizeT, String> {
    if buf.is_null() || expected_len == 0 {
        return Ok(-1);
    }
    if isize::try_from(expected_len).is_err() {
        return Err(String::from("strile buffer size overflows tmsize_t"));
    }
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let req_len = if size < 0 {
        expected_len
    } else {
        size.cast_unsigned()
    };
    if size < 0 || req_len >= expected_len {
        // Direct decode into caller buffer when caller capacity covers full strile.
        // SAFETY: Caller guarantees `buf` holds `expected_len` bytes when `size < 0` or `size >= expected_len`.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), expected_len) };
        let decoded = decode(&mut handle.file, dst).map_err(core_err_to_string)?;
        return Ok(clamp_usize_to_tmsize(decoded));
    }

    if let Some(idx) = strile_idx {
        let off = handle.file.strile_offset(idx).map_err(core_err_to_string)?;
        let bc = handle
            .file
            .strile_byte_count(idx)
            .map_err(core_err_to_string)?;
        if bc == 0 {
            return Err(format!("strile {idx} has zero byte count"));
        }
        if let Ok(stream_len) = handle.file.io().len()
            && off.checked_add(bc).is_none_or(|e| e > stream_len)
        {
            return Err(format!("strile {idx} exceeds stream length"));
        }
        let comp = handle
            .file
            .get_field_defaulted(crate::core_bridge::raster::tag_ids::COMPRESSION)
            .and_then(|v| v.first_u64())
            .unwrap_or(1);
        if comp == 1 {
            if bc < expected_len as u64 {
                return Err(format!(
                    "DumpModeDecode: truncated uncompressed data ({bc} < {expected_len})"
                ));
            }
        } else {
            let image_width = if comp == 4
                && let Some(v) = handle
                    .file
                    .get_field(crate::core_bridge::raster::tag_ids::IMAGEWIDTH)
            {
                v.first_u64().unwrap_or(0)
            } else {
                0
            };
            let max_ratio = crate::open_close::codec_max_compression_ratio(
                u16::try_from(comp).unwrap_or(0),
                image_width,
            );
            if (max_ratio > 0
                && expected_len as u64 > bc.saturating_mul(max_ratio).saturating_add(4096))
                || (max_ratio == 0
                    && expected_len > 64 * 1024 * 1024
                    && expected_len as u64 > bc.saturating_mul(131_072))
            {
                return Err(format!(
                    "decompression ratio exceeded for strile {idx}: {bc} -> {expected_len}"
                ));
            }
            handle
                .file
                .tracker()
                .check_decompression_ratio(bc, expected_len as u64)
                .map_err(core_err_to_string)?;
        }
    }

    let tracker = handle.file.tracker_arc();
    let _alloc_res = tracker
        .try_alloc(expected_len as u64)
        .map_err(core_err_to_string)?;
    let CabiTiff {
        file, scratch_buf, ..
    } = handle;
    if scratch_buf.len() < expected_len {
        let extra = expected_len - scratch_buf.len();
        if scratch_buf.try_reserve(extra).is_err() {
            return Err(String::from("out of memory allocating raster buffer"));
        }
        scratch_buf.resize(expected_len, 0);
    } else {
        scratch_buf[..expected_len].fill(0);
    }
    let decoded = decode(file, &mut scratch_buf[..expected_len]).map_err(core_err_to_string)?;
    let copy_len = decoded.min(req_len);
    // SAFETY: Caller guarantees `buf` can receive `size` (`req_len >= copy_len`) bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(scratch_buf.as_ptr(), buf.cast::<u8>(), copy_len);
    }
    Ok(clamp_usize_to_tmsize(copy_len))
}

/// Reads scanline `row` (and `sample` when planar-separate) into `buf` (`1` on ok, `-1` on err).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` must point to at least
/// `TIFFScanlineSize(tif)` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadScanline(
    tif: *mut Tiff,
    buf: *mut c_void,
    row: u32,
    sample: TsampleT,
) -> c_int {
    catch_c(-1, || {
        if buf.is_null() {
            return -1;
        }
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        handle.ensure_direct_strips();
        let ds = &handle.direct_strips;
        if ds.all_none_ok
            && row < ds.image_length
            && sample < ds.planes
            && let Some(mapped) = handle.file.io().mapped_bytes()
        {
            let (strip, row_in_strip) = if ds.rows_per_strip == 1 {
                (u32::from(sample) * ds.strips_per_plane + row, 0usize)
            } else {
                (
                    u32::from(sample) * ds.strips_per_plane + (row / ds.rows_per_strip),
                    (row % ds.rows_per_strip) as usize,
                )
            };
            let off_row = ds.none_spans[strip as usize].0 + row_in_strip * ds.row_bytes;
            // SAFETY: `ensure_populated` pre-validated `off + expected <= mapped.len()`,
            // `row_bytes <= max_single_alloc`, and caller guarantees `buf` holds `row_bytes` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mapped.as_ptr().add(off_row),
                    buf.cast::<u8>(),
                    ds.row_bytes,
                );
            }
            handle.cur_strip_override = Some(strip);
            handle.cur_row_override = Some(row + 1);
            return 1;
        }
        let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
        let file = handle.file_mut();
        let Ok(row_bytes) = file.scanline_size() else {
            return -1;
        };
        if row_bytes == 0 || isize::try_from(row_bytes).is_err() {
            return -1;
        }
        // SAFETY: Caller guarantees `buf` can hold at least `TIFFScanlineSize(tif)` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), row_bytes) };
        match file.read_scanline(dst, row, sample) {
            Ok(_) => {
                handle.cur_strip_override = None;
                handle.cur_row_override = None;
                1
            }
            Err(e) => {
                let err_msg = e.to_string();
                emit_tif_error(tif, "TIFFReadScanline", &err_msg, &[]);
                -1
            }
        }
    })
}

/// Writes scanline `row` (and `sample` when planar-separate) from `buf` (`1` on ok, `-1` on err).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` must point to at least
/// `TIFFScanlineSize(tif)` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteScanline(
    tif: *mut Tiff,
    buf: *mut c_void,
    row: u32,
    sample: TsampleT,
) -> c_int {
    catch_c(-1, || {
        if buf.is_null() {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            let Ok(row_bytes) = file.scanline_size() else {
                return -1;
            };
            // SAFETY: Caller guarantees `buf` is valid for reads of `row_bytes` bytes.
            let slice = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), row_bytes) };
            match file.write_scanline(slice, row, sample) {
                Ok(()) => {
                    handle.invalidate_strile_caches();
                    handle.hot_set_eligible = false;
                    handle.dir_dirty = true;
                    return 1;
                }
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteScanline", &err_msg, &[]);
        -1
    })
}

fn expected_strip_read_size(file: &TiffFile<CabiIo>, strip: u32) -> CoreResult<usize> {
    use crate::core_bridge::raster::tag_ids;
    if let (Some(img_len), Some(raw_rps)) = (
        file.get_field_defaulted(tag_ids::IMAGELENGTH)
            .and_then(|v| v.first_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0),
        file.get_field_defaulted(tag_ids::ROWSPERSTRIP)
            .and_then(|v| v.first_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0),
    ) {
        let rps = if raw_rps == u32::MAX {
            img_len
        } else {
            raw_rps
        };
        let strips_per_plane = img_len.div_ceil(rps).max(1);
        let strip_in_plane = strip % strips_per_plane;
        let start_row = strip_in_plane.saturating_mul(rps);
        let actual_rows = img_len.saturating_sub(start_row).min(rps);
        if actual_rows > 0 {
            return file.vstrip_size(actual_rows);
        }
    }
    file.strip_size()
}

/// Reads and decompresses `strip` into `buf` (passing `size == -1` uses full strip size).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` must be valid for writes up to
/// `size` (or full strip size if `size == -1`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadEncodedStrip(
    tif: *mut Tiff,
    strip: TstripT,
    buf: *mut c_void,
    size: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        if !buf.is_null() {
            handle.ensure_direct_strips();
            let ds = &handle.direct_strips;
            if ds.all_none_ok
                && let Some(&(off, expected)) = ds.none_spans.get(strip as usize)
                && (size < 0 || size.cast_unsigned() >= expected)
                && let Some(mapped) = handle.file.io().mapped_bytes()
            {
                // SAFETY: `ensure_populated` pre-validated `off + expected <= mapped.len()`
                // and caller guarantees `buf` holds `expected` (`<= size` or `size < 0`) bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        mapped.as_ptr().add(off),
                        buf.cast::<u8>(),
                        expected,
                    );
                }
                handle.cur_strip_override = Some(strip);
                #[allow(clippy::cast_possible_wrap)]
                return expected as TmsizeT;
            }
            if ds.packbits_ok
                && let Some(&(off, bc, expected)) = ds.pb_spans.get(strip as usize)
                && (size < 0 || size.cast_unsigned() >= expected)
                && let Some(mapped) = handle.file.io().mapped_bytes()
            {
                // SAFETY: `ensure_populated` pre-validated `off + bc <= mapped.len()`, ratio, and
                // caller guarantees `buf` holds `expected` (`<= size` or `size < 0`) writable bytes.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), expected) };
                if let Ok(decoded) = crate::core_bridge::raster::codecs::packbits::decode_packbits(
                    &mapped[off..off + bc],
                    dst_slice,
                ) {
                    handle.cur_strip_override = Some(strip);
                    #[allow(clippy::cast_possible_wrap)]
                    return decoded as TmsizeT;
                }
            }
        }
        let res = match expected_strip_read_size(handle.file_ref(), strip) {
            Ok(strip_sz) => read_strile_decoded(
                handle,
                strip_sz.max(1),
                Some(strip),
                buf,
                size,
                &mut |file, dst| file.read_encoded_strip(strip, dst),
            ),
            Err(_) => Err(String::from("cannot compute strip size")),
        };
        match res {
            Ok(n) => {
                handle.cur_strip_override = None;
                n
            }
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadEncodedStrip", &msg, &[]);
                -1
            }
        }
    })
}

/// Reads raw compressed bytes of `strip` into `buf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRawStrip(
    tif: *mut Tiff,
    strip: TstripT,
    buf: *mut c_void,
    size: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        if !buf.is_null() && size != 0 {
            handle.ensure_direct_strips();
            let ds = &handle.direct_strips;
            if ds.all_raw_ok
                && let Some(&(off, bc)) = ds.raw_spans.get(strip as usize)
                && let Some(mapped) = handle.file.io().mapped_bytes()
            {
                let req_len = if size < 0 {
                    usize::MAX
                } else {
                    size.cast_unsigned()
                };
                let n = bc.min(req_len);
                if n > 0 && n <= ds.max_single_alloc {
                    // SAFETY: `ensure_populated` pre-validated `off + bc <= mapped.len()`
                    // and `bc <= isize::MAX`; caller guarantees `buf` holds `n <= req_len` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mapped.as_ptr().add(off),
                            buf.cast::<u8>(),
                            n,
                        );
                    }
                    handle.cur_strip_override = Some(strip);
                    #[allow(clippy::cast_possible_wrap)]
                    return n as TmsizeT;
                }
            }
        }
        let res = match handle.file_ref().raw_strip_size(strip) {
            Ok(raw_sz) => read_strile_raw(handle, raw_sz, buf, size, &mut |file, dst| {
                file.read_raw_strip(strip, dst)
            }),
            Err(_) => Err(String::from("cannot compute raw strip size")),
        };
        match res {
            Ok(n) => {
                handle.cur_strip_override = None;
                n
            }
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadRawStrip", &msg, &[]);
                -1
            }
        }
    })
}

/// Encodes and writes `cc` bytes from `data` to `strip`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `data` valid for reads of `cc` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteEncodedStrip(
    tif: *mut Tiff,
    strip: TstripT,
    data: *mut c_void,
    cc: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        if data.is_null() || cc < 0 {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            // SAFETY: Caller guarantees `data` is valid for reads of `cc` bytes.
            let slice =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), cc.cast_unsigned()) };
            match file.write_encoded_strip(strip, slice) {
                Ok(written) => {
                    handle.invalidate_strile_caches();
                    handle.hot_set_eligible = false;
                    handle.dir_dirty = true;
                    return clamp_usize_to_tmsize(written);
                }
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteEncodedStrip", &err_msg, &[]);
        -1
    })
}

/// Writes `cc` raw compressed bytes from `data` to `strip`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `data` valid for reads of `cc` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteRawStrip(
    tif: *mut Tiff,
    strip: TstripT,
    data: *mut c_void,
    cc: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        if data.is_null() || cc < 0 {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            // SAFETY: Caller guarantees `data` is valid for reads of `cc` bytes.
            let slice =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), cc.cast_unsigned()) };
            match file.write_raw_strip(strip, slice) {
                Ok(written) => {
                    handle.invalidate_strile_caches();
                    handle.hot_set_eligible = false;
                    handle.dir_dirty = true;
                    return clamp_usize_to_tmsize(written);
                }
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteRawStrip", &err_msg, &[]);
        -1
    })
}

/// Reads and decompresses `tile` into `buf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadEncodedTile(
    tif: *mut Tiff,
    tile: TtileT,
    buf: *mut c_void,
    size: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        if !buf.is_null() {
            handle.ensure_direct_tiles();
            let dt = &handle.direct_tiles;
            if dt.all_none_ok
                && (size < 0 || size.cast_unsigned() >= dt.tile_size)
                && let Some(&off) = dt.none_offsets.get(tile as usize)
                && let Some(mapped) = handle.file.io().mapped_bytes()
            {
                let tile_sz = dt.tile_size;
                // SAFETY: `ensure_populated` pre-validated `off + tile_sz <= mapped.len()`
                // and caller guarantees `buf` holds `tile_sz` (`<= size` or `size < 0`) bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        mapped.as_ptr().add(off),
                        buf.cast::<u8>(),
                        tile_sz,
                    );
                }
                handle.cur_tile_override = Some(tile);
                #[allow(clippy::cast_possible_wrap)]
                return tile_sz as TmsizeT;
            }
        }
        let res = match handle.file_ref().tile_size() {
            Ok(tile_sz) => read_strile_decoded(
                handle,
                tile_sz.max(1),
                Some(tile),
                buf,
                size,
                &mut |file, dst| file.read_encoded_tile(tile, dst),
            ),
            Err(_) => Err(String::from("cannot compute tile size")),
        };
        match res {
            Ok(n) => {
                handle.cur_tile_override = None;
                n
            }
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadEncodedTile", &msg, &[]);
                -1
            }
        }
    })
}

/// Reads raw compressed bytes of `tile` into `buf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRawTile(
    tif: *mut Tiff,
    tile: TtileT,
    buf: *mut c_void,
    size: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        if !buf.is_null() && size != 0 {
            handle.ensure_direct_tiles();
            let dt = &handle.direct_tiles;
            if dt.all_raw_ok
                && let Some(&(off, bc)) = dt.raw_spans.get(tile as usize)
                && let Some(mapped) = handle.file.io().mapped_bytes()
            {
                let req_len = if size < 0 {
                    usize::MAX
                } else {
                    size.cast_unsigned()
                };
                let n = bc.min(req_len);
                if n > 0 && n <= dt.max_single_alloc {
                    // SAFETY: `ensure_populated` pre-validated `off + bc <= mapped.len()`
                    // and caller guarantees `buf` holds `n <= req_len` writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            mapped.as_ptr().add(off),
                            buf.cast::<u8>(),
                            n,
                        );
                    }
                    handle.cur_tile_override = Some(tile);
                    #[allow(clippy::cast_possible_wrap)]
                    return n as TmsizeT;
                }
            }
        }
        let res = match handle.file_ref().strile_byte_count(tile) {
            Ok(raw_sz_u64) => {
                #[allow(clippy::cast_possible_truncation)]
                let raw_sz = raw_sz_u64.min(usize::MAX as u64) as usize;
                read_strile_raw(handle, raw_sz, buf, size, &mut |file, dst| {
                    file.read_raw_tile(tile, dst)
                })
            }
            Err(_) => Err(String::from("tile index out of bounds")),
        };
        match res {
            Ok(n) => {
                handle.cur_tile_override = None;
                n
            }
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadRawTile", &msg, &[]);
                -1
            }
        }
    })
}

/// Encodes and writes `cc` bytes from `data` to `tile`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `data` valid for reads of `cc` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteEncodedTile(
    tif: *mut Tiff,
    tile: TtileT,
    data: *mut c_void,
    cc: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        if data.is_null() || cc < 0 {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            // SAFETY: Caller guarantees `data` is valid for reads of `cc` bytes.
            let slice =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), cc.cast_unsigned()) };
            match file.write_encoded_tile(tile, slice) {
                Ok(written) => {
                    handle.invalidate_strile_caches();
                    handle.hot_set_eligible = false;
                    handle.dir_dirty = true;
                    return clamp_usize_to_tmsize(written);
                }
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteEncodedTile", &err_msg, &[]);
        -1
    })
}

/// Writes `cc` raw compressed bytes from `data` to `tile`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `data` valid for reads of `cc` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteRawTile(
    tif: *mut Tiff,
    tile: TtileT,
    data: *mut c_void,
    cc: TmsizeT,
) -> TmsizeT {
    catch_c(-1, || {
        if data.is_null() || cc < 0 {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            // SAFETY: Caller guarantees `data` is valid for reads of `cc` bytes.
            let slice =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), cc.cast_unsigned()) };
            match file.write_raw_tile(tile, slice) {
                Ok(written) => {
                    handle.invalidate_strile_caches();
                    handle.hot_set_eligible = false;
                    handle.dir_dirty = true;
                    return clamp_usize_to_tmsize(written);
                }
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteRawTile", &err_msg, &[]);
        -1
    })
}

/// Reads the tile containing `(x, y, z, s)` into `buf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` valid for `TIFFTileSize(tif)` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadTile(
    tif: *mut Tiff,
    buf: *mut c_void,
    x: u32,
    y: u32,
    z: u32,
    sample: TsampleT,
) -> TmsizeT {
    catch_c(-1, || {
        let res = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            match handle.file_ref().tile_size() {
                Ok(tile_sz) => {
                    let r = read_strile_decoded(
                        handle,
                        tile_sz.max(1),
                        None,
                        buf,
                        -1,
                        &mut |file, dst| file.read_tile(dst, x, y, z, sample),
                    );
                    if r.is_ok() {
                        handle.cur_tile_override = None;
                    }
                    r
                }
                Err(_) => Err(String::from("cannot compute tile size")),
            }
        };
        match res {
            Ok(n) => n,
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadTile", &msg, &[]);
                -1
            }
        }
    })
}

/// Encodes and writes the tile containing `(x, y, z, s)` from `buf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `buf` valid for `TIFFTileSize(tif)` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteTile(
    tif: *mut Tiff,
    buf: *mut c_void,
    col_x: u32,
    row_y: u32,
    slice_z: u32,
    sample: TsampleT,
) -> TmsizeT {
    catch_c(-1, || {
        if buf.is_null() {
            return -1;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return -1;
            };
            let file = handle.file_mut();
            match file.tile_size() {
                Ok(tile_sz) => {
                    // SAFETY: Caller guarantees `buf` is valid for reads of `tile_sz` bytes.
                    let slice = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), tile_sz) };
                    match file.write_tile(slice, col_x, row_y, slice_z, sample) {
                        Ok(written) => {
                            handle.invalidate_strile_caches();
                            handle.hot_set_eligible = false;
                            handle.dir_dirty = true;
                            return clamp_usize_to_tmsize(written);
                        }
                        Err(err) => err.to_string(),
                    }
                }
                Err(_) => String::from("cannot compute tile size"),
            }
        };
        emit_tif_error(tif, "TIFFWriteTile", &err_msg, &[]);
        -1
    })
}

/// Decodes caller-supplied compressed `inbuf` of size `insize` for `strile` into `outbuf`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle; `inbuf` and `outbuf` must be valid for
/// `insize` readable bytes and `outsize` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadFromUserBuffer(
    tif: *mut Tiff,
    strile: u32,
    inbuf: *mut c_void,
    insize: TmsizeT,
    outbuf: *mut c_void,
    outsize: TmsizeT,
) -> c_int {
    catch_c(0, || {
        if inbuf.is_null() || outbuf.is_null() || insize < 0 || outsize <= 0 {
            return 0;
        }
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return 0;
            };
            let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
            let file = handle.file_mut();
            // SAFETY: Caller guarantees `inbuf` has `insize` readable bytes.
            let src =
                unsafe { std::slice::from_raw_parts(inbuf.cast::<u8>(), insize.cast_unsigned()) };
            // SAFETY: Caller guarantees `outbuf` has `outsize` writable bytes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(outbuf.cast::<u8>(), outsize.cast_unsigned())
            };
            match file.read_from_user_buffer(strile, src, dst) {
                Ok(_) => return 1,
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFReadFromUserBuffer", &err_msg, &[]);
        0
    })
}

/// Configures the internal raster decode buffer size (`1` on ok, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadBufferSetup(
    tif: *mut Tiff,
    _bp: *mut c_void,
    size: TmsizeT,
) -> c_int {
    catch_c(0, || {
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return 0;
            };
            let file = handle.file_mut();
            let opt = (size >= 0).then_some(size.cast_unsigned());
            match file.read_buffer_setup(opt) {
                Ok(()) => return 1,
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFReadBufferSetup", &err_msg, &[]);
        0
    })
}

/// Configures the internal raster encode buffer size (`1` on ok, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteBufferSetup(
    tif: *mut Tiff,
    _bp: *mut c_void,
    size: TmsizeT,
) -> c_int {
    catch_c(0, || {
        let err_msg = {
            // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
            let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                return 0;
            };
            let file = handle.file_mut();
            let opt = (size >= 0).then_some(size.cast_unsigned());
            match file.write_buffer_setup(opt) {
                Ok(()) => return 1,
                Err(e) => e.to_string(),
            }
        };
        emit_tif_error(tif, "TIFFWriteBufferSetup", &err_msg, &[]);
        0
    })
}

/// Returns stored scanline size in bytes (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFScanlineSize(tif: *mut Tiff) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .scanline_size()
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit stored scanline size in bytes (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFScanlineSize64(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().scanline_size64().unwrap_or(0)
    })
}

/// Returns unpacked raster scanline size in bytes (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRasterScanlineSize(tif: *mut Tiff) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .raster_scanline_size()
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit unpacked raster scanline size in bytes (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRasterScanlineSize64(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().raster_scanline_size64().unwrap_or(0)
    })
}

/// Returns nominal uncompressed strip byte size (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFStripSize(tif: *mut Tiff) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .strip_size()
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit nominal uncompressed strip byte size (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFStripSize64(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().strip_size64().unwrap_or(0)
    })
}

/// Returns uncompressed byte size of `nrows` scanlines (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVStripSize(tif: *mut Tiff, nrows: u32) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .vstrip_size(nrows)
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit uncompressed byte size of `nrows` scanlines (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVStripSize64(tif: *mut Tiff, nrows: u32) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().vstrip_size64(nrows).unwrap_or(0)
    })
}

/// Returns compressed byte count of `strip` (`-1` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRawStripSize(tif: *mut Tiff, strip: TstripT) -> TmsizeT {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return -1;
        };
        handle
            .file_ref()
            .raw_strip_size(strip)
            .map_or(-1, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit compressed byte count of `strip` (`u64::MAX` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRawStripSize64(tif: *mut Tiff, strip: TstripT) -> u64 {
    catch_c(u64::MAX, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return u64::MAX;
        };
        handle
            .file_ref()
            .raw_strip_size64(strip)
            .unwrap_or(u64::MAX)
    })
}

/// Computes default `RowsPerStrip` targeting ~8 KiB strips.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFDefaultStripSize(tif: *mut Tiff, request: u32) -> u32 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().default_strip_size(request).unwrap_or(1)
    })
}

/// Returns bytes per tile row (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFTileRowSize(tif: *mut Tiff) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .tile_row_size()
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit bytes per tile row (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFTileRowSize64(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().tile_row_size64().unwrap_or(0)
    })
}

/// Returns full 3D tile byte size (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFTileSize(tif: *mut Tiff) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .tile_size()
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit full 3D tile byte size (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFTileSize64(tif: *mut Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().tile_size64().unwrap_or(0)
    })
}

/// Returns uncompressed byte size of `nrows` tile rows (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVTileSize(tif: *mut Tiff, nrows: u32) -> TmsizeT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle
            .file_ref()
            .vtile_size(nrows)
            .map_or(0, clamp_usize_to_tmsize)
    })
}

/// Returns 64-bit uncompressed byte size of `nrows` tile rows (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFVTileSize64(tif: *mut Tiff, nrows: u32) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().vtile_size64(nrows).unwrap_or(0)
    })
}

/// Rounds `*tw` and `*th` up to multiples of 16 (default `256x256`).
///
/// # Safety
///
/// `tif` must be null or live; `tw` and `th` must be null or valid writable `u32` pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFDefaultTileSize(tif: *mut Tiff, tw: *mut u32, th: *mut u32) {
    catch_c((), || {
        if tw.is_null() || th.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `tw` and `th` are readable and writable.
        let (req_w, req_h) = unsafe { (*tw, *th) };
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let (out_w, out_h) = if let Some(handle) = unsafe { borrow_tif(tif) } {
            handle.file_ref().default_tile_size(req_w, req_h)
        } else {
            (
                if req_w == 0 {
                    256
                } else {
                    req_w.div_ceil(16) * 16
                },
                if req_h == 0 {
                    256
                } else {
                    req_h.div_ceil(16) * 16
                },
            )
        };
        // SAFETY: Caller guarantees `tw` and `th` are writable.
        unsafe {
            *tw = out_w;
            *th = out_h;
        }
    });
}

/// Returns total number of strips across all planes.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFNumberOfStrips(tif: *mut Tiff) -> TstripT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }
            .and_then(|h| h.file_ref().number_of_strips().ok())
            .unwrap_or(0)
    })
}

/// Returns total number of tiles across all planes.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFNumberOfTiles(tif: *mut Tiff) -> TtileT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }
            .and_then(|h| h.file_ref().number_of_tiles().ok())
            .unwrap_or(0)
    })
}

/// Computes linear strip index for `(row, sample)`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFComputeStrip(tif: *mut Tiff, row: u32, sample: TsampleT) -> TstripT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        match handle.file_ref().compute_strip(row, sample) {
            Ok(s) => s,
            Err(e) => {
                emit_tif_error(tif, "TIFFComputeStrip", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Computes linear tile index for `(x, y, z, s)`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFComputeTile(
    tif: *mut Tiff,
    x: u32,
    y: u32,
    z: u32,
    s: TsampleT,
) -> TtileT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().compute_tile(x, y, z, s).unwrap_or(0)
    })
}

/// Returns `1` if `(x, y, z, s)` lies inside the image bounds, `0` otherwise.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCheckTile(
    tif: *mut Tiff,
    x: u32,
    y: u32,
    z: u32,
    s: TsampleT,
) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().check_tile(x, y, z, s)))
    })
}

/// Returns current scanline row index (`u32::MAX` before first scanline I/O).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCurrentRow(tif: *const Tiff) -> u32 {
    catch_c(u32::MAX, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(u32::MAX, |h| {
            h.cur_row_override
                .unwrap_or_else(|| h.file_ref().current_row())
        })
    })
}

/// Returns current strip index (`u32::MAX` before first strip/scanline I/O).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCurrentStrip(tif: *const Tiff) -> TstripT {
    catch_c(TstripT::MAX, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(TstripT::MAX, |h| {
            h.cur_strip_override
                .unwrap_or_else(|| h.file_ref().current_strip())
        })
    })
}

/// Returns current tile index (`u32::MAX` before first tile I/O).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCurrentTile(tif: *const Tiff) -> TtileT {
    catch_c(TtileT::MAX, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(TtileT::MAX, |h| {
            h.cur_tile_override
                .unwrap_or_else(|| h.file_ref().current_tile())
        })
    })
}

/// Returns file offset of `strile` (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetStrileOffset(tif: *mut Tiff, strile: u32) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().strile_offset(strile).unwrap_or(0)
    })
}

/// Returns recorded compressed byte count of `strile` (`0` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetStrileByteCount(tif: *mut Tiff, strile: u32) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file_ref().strile_byte_count(strile).unwrap_or(0)
    })
}

/// Returns file offset of `strile`, setting `*pb_err` to `1` on error or `0` on success.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle; `pb_err` null or writable `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetStrileOffsetWithErr(
    tif: *mut Tiff,
    strile: u32,
    pb_err: *mut c_int,
) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            if !pb_err.is_null() {
                // SAFETY: Caller guarantees non-null `pb_err` is writable.
                unsafe { *pb_err = 1 };
            }
            return 0;
        };
        let (off, err) = handle.file_ref().strile_offset_with_err(strile);
        if !pb_err.is_null() {
            // SAFETY: Caller guarantees non-null `pb_err` is writable.
            unsafe { *pb_err = c_int::from(err) };
        }
        off
    })
}

/// Returns byte count of `strile`, setting `*pb_err` to `1` on error or `0` on success.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle; `pb_err` null or writable `c_int`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFGetStrileByteCountWithErr(
    tif: *mut Tiff,
    strile: u32,
    pb_err: *mut c_int,
) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            if !pb_err.is_null() {
                // SAFETY: Caller guarantees non-null `pb_err` is writable.
                unsafe { *pb_err = 1 };
            }
            return 0;
        };
        let (cnt, err) = handle.file_ref().strile_byte_count_with_err(strile);
        if !pb_err.is_null() {
            // SAFETY: Caller guarantees non-null `pb_err` is writable.
            unsafe { *pb_err = c_int::from(err) };
        }
        cnt
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_bridge::raster::{ContainerFormat, OpenOptions};
    use crate::io_adapter::open_std_file_with_mode;

    #[test]
    fn strile_overflow_empty_stream_and_scanline_err_guards() {
        let dir = std::env::temp_dir().join("libtiff_cabi_raster_unit");
        let _ = std::fs::create_dir_all(&dir);
        let p_empty = dir.join(format!("empty_{}.tif", std::process::id()));
        std::fs::write(&p_empty, []).unwrap();

        let f_empty = open_std_file_with_mode(&p_empty, "r+").unwrap();
        let io_empty = CabiIo::from_std_file(f_empty, false);
        let tf_empty = TiffFile::create(
            io_empty,
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        let mut h_empty = CabiTiff::new(
            tf_empty,
            "empty",
            2,
            crate::options::CabiOpenOptions::default(),
        );
        // Truncate underlying file back to 0 so `io().len() == 0` -> `target_len == 0`.
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&p_empty)
            .unwrap();
        let mut scratch = [0u8; 8];
        assert_eq!(
            read_strile_raw(
                &mut h_empty,
                4,
                scratch.as_mut_ptr().cast(),
                4,
                &mut |_f, _d| Ok(0),
            )
            .unwrap(),
            0
        );
        assert!(
            read_strile_raw(
                &mut h_empty,
                usize::MAX,
                scratch.as_mut_ptr().cast(),
                4,
                &mut |_f, _d| Ok(0),
            )
            .is_err()
        );
        assert!(
            read_strile_decoded(
                &mut h_empty,
                usize::MAX,
                None,
                scratch.as_mut_ptr().cast(),
                4,
                &mut |_f, _d| Ok(0),
            )
            .is_err()
        );

        // Write valid 4-byte raw read via non-mmap handle to hit `size.cast_unsigned()` cleanly.
        std::fs::write(&p_empty, b"ABCD").unwrap();
        assert_eq!(
            read_strile_raw(
                &mut h_empty,
                4,
                scratch.as_mut_ptr().cast(),
                4,
                &mut |_f, dst| {
                    dst.copy_from_slice(b"ABCD");
                    Ok(4)
                }
            )
            .unwrap(),
            4
        );
        let _ = std::fs::remove_file(&p_empty);

        // Scanline read/write on handle missing ImageWidth -> `file.scanline_size()` Err -> `-1`.
        let p_scan = dir.join(format!("scan_err_{}.tif", std::process::id()));
        let cp_scan = crate::io_adapter::to_cstring_lossy(p_scan.to_str().unwrap());
        // SAFETY: Valid C ABI handle lifecycle and local buffer pointer.
        unsafe {
            let tif = crate::open_close::TIFFOpen(cp_scan.as_ptr(), c"w".as_ptr());
            assert!(!tif.is_null());
            assert_eq!(TIFFReadScanline(tif, scratch.as_mut_ptr().cast(), 0, 0), -1);
            assert_eq!(
                TIFFWriteScanline(tif, scratch.as_mut_ptr().cast(), 0, 0),
                -1
            );
            crate::open_close::TIFFCleanup(tif);
        }
        let _ = std::fs::remove_file(&p_scan);

        // Verify huge BigTIFF `TileByteCounts = u64::MAX` returns `-1` cleanly from `TIFFReadRawTile`.
        let p_big = dir.join(format!("huge_tile_{}.tif", std::process::id()));
        let mut big = Vec::new();
        big.extend_from_slice(b"II+");
        big.push(0);
        big.extend_from_slice(&8u16.to_le_bytes());
        big.extend_from_slice(&0u16.to_le_bytes());
        big.extend_from_slice(&16u64.to_le_bytes()); // IFD @ 16
        let entries: &[(u16, u16, u64, u64)] = &[
            (256, 4, 1, 16),
            (257, 4, 1, 16),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (322, 4, 1, 16),
            (323, 4, 1, 16),
            (324, 16, 1, 256),
            (325, 16, 1, u64::MAX),
        ];
        big.extend_from_slice(&u64::try_from(entries.len()).unwrap().to_le_bytes());
        for &(t, ty, cnt, val) in entries {
            big.extend_from_slice(&t.to_le_bytes());
            big.extend_from_slice(&ty.to_le_bytes());
            big.extend_from_slice(&cnt.to_le_bytes());
            big.extend_from_slice(&val.to_le_bytes());
        }
        big.extend_from_slice(&0u64.to_le_bytes());
        big.resize(260, 0);
        std::fs::write(&p_big, &big).unwrap();
        let cp_big = crate::io_adapter::to_cstring_lossy(p_big.to_str().unwrap());
        // SAFETY: Valid C ABI handle on synthetic BigTIFF.
        unsafe {
            let tif = crate::open_close::TIFFOpen(cp_big.as_ptr(), c"rm".as_ptr());
            assert!(!tif.is_null());
            assert_eq!(TIFFReadRawTile(tif, 0, scratch.as_mut_ptr().cast(), 8), -1);
            crate::open_close::TIFFCleanup(tif);
        }
        let _ = std::fs::remove_file(&p_big);

        // Exercise partial/full `read_strile_decoded` & `read_strile_raw` in unit crate so all closures run.
        let p_pb = dir.join(format!("unit_pb_{}.tif", std::process::id()));
        let cp_pb = crate::io_adapter::to_cstring_lossy(p_pb.to_str().unwrap());
        // SAFETY: Valid local temporary file and C ABI lifecycle.
        unsafe {
            let wt = crate::open_close::TIFFOpen(cp_pb.as_ptr(), c"w".as_ptr());
            assert!(!wt.is_null());
            let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                    crate::fields::TIFFSetField,
                );
            setf(wt, 256, 4u32);
            setf(wt, 257, 1u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            setf(wt, 259, 32773u32); // COMPRESSION_PACKBITS
            let px = [11u8, 22, 33, 44];
            assert_eq!(
                TIFFWriteEncodedStrip(wt, 0, px.as_ptr().cast_mut().cast(), 4),
                4
            );
            crate::open_close::TIFFClose(wt);

            let rt = crate::open_close::TIFFOpen(cp_pb.as_ptr(), c"rm".as_ptr());
            assert!(!rt.is_null());
            let mut part = [0u8; 4];
            // size=2 < expected=4 exercises `read_strile_decoded` slow path (`scratch_buf` alloc & reuse).
            assert_eq!(TIFFReadEncodedStrip(rt, 0, part.as_mut_ptr().cast(), 2), 2);
            assert_eq!(TIFFReadEncodedStrip(rt, 0, part.as_mut_ptr().cast(), 2), 2);
            assert_eq!(&part[..2], &[11, 22]);
            assert_eq!(TIFFReadEncodedStrip(rt, 0, part.as_mut_ptr().cast(), 0), 0);
            assert_eq!(TIFFReadEncodedStrip(rt, 0, std::ptr::null_mut(), 4), -1);
            assert_eq!(TIFFReadRawStrip(rt, 0, part.as_mut_ptr().cast(), 0), -1);
            assert!(TIFFReadRawStrip(rt, 0, part.as_mut_ptr().cast(), 4) > 0);
            assert_eq!(TIFFReadScanline(rt, part.as_mut_ptr().cast(), 0, 0), 1);
            crate::open_close::TIFFCleanup(rt);
        }
        let _ = std::fs::remove_file(&p_pb);

        // Exercise `bc == 0` (`98`) and OOB strile offset (`102`) inside `read_strile_decoded`.
        let p_zbc = dir.join(format!("unit_zbc_{}.tif", std::process::id()));
        let mut zraw = Vec::new();
        zraw.extend_from_slice(b"II*\0");
        zraw.extend_from_slice(&8u32.to_le_bytes());
        let off_arr = 8u32 + 2 + 9 * 12 + 4; // 122
        let bc_arr = off_arr + 8; // 130
        let pay = bc_arr + 8; // 138
        let ze: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 2, off_arr),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 2, bc_arr),
        ];
        zraw.extend_from_slice(&u16::try_from(ze.len()).unwrap().to_le_bytes());
        for &(t, ty, cnt, val) in ze {
            zraw.extend_from_slice(&t.to_le_bytes());
            zraw.extend_from_slice(&ty.to_le_bytes());
            zraw.extend_from_slice(&cnt.to_le_bytes());
            zraw.extend_from_slice(&val.to_le_bytes());
        }
        zraw.extend_from_slice(&0u32.to_le_bytes());
        zraw.extend_from_slice(&9999u32.to_le_bytes()); // strip 0 OOB offset
        zraw.extend_from_slice(&pay.to_le_bytes()); // strip 1 valid offset
        zraw.extend_from_slice(&4u32.to_le_bytes()); // strip 0 valid bc
        zraw.extend_from_slice(&0u32.to_le_bytes()); // strip 1 bc == 0
        zraw.resize(pay as usize + 8, 0);
        std::fs::write(&p_zbc, &zraw).unwrap();
        let cp_zbc = crate::io_adapter::to_cstring_lossy(p_zbc.to_str().unwrap());
        // SAFETY: Valid local synthetic TIFF file and C ABI lifecycle.
        unsafe {
            let rz = crate::open_close::TIFFOpen(cp_zbc.as_ptr(), c"rm".as_ptr());
            assert!(!rz.is_null());
            let mut pb = [0u8; 4];
            assert_eq!(TIFFReadEncodedStrip(rz, 0, pb.as_mut_ptr().cast(), 2), -1);
            assert_eq!(TIFFReadEncodedStrip(rz, 1, pb.as_mut_ptr().cast(), 2), -1);
            crate::open_close::TIFFCleanup(rz);
        }
        // Ratio bomb on PackBits `size=2` partial read -> hits `check_decompression_ratio` Err (`117`).
        let mut rraw = zraw.clone();
        rraw[10 + 3 * 12 + 8] = 0x05; // comp = 32773 (PackBits = 0x8005)
        rraw[10 + 3 * 12 + 9] = 0x80;
        rraw[pay as usize - 16..pay as usize - 12].copy_from_slice(&pay.to_le_bytes()); // strip 0 valid offset
        std::fs::write(&p_zbc, &rraw).unwrap();
        let f_rat = open_std_file_with_mode(&p_zbc, "r").unwrap();
        let tf_rat = TiffFile::open_with_options(
            CabiIo::from_std_file(f_rat, false),
            "r",
            OpenOptions {
                max_compression_ratio: Some(1.0),
                ..Default::default()
            },
            crate::core_bridge::raster::IfdReadOptions::default(),
        )
        .unwrap();
        let mut h_rat = CabiTiff::new(tf_rat, "rat", 0, crate::options::CabiOpenOptions::default());
        let mut rbuf = [0u8; 4];
        let mut dec_strip0 = |f: &mut TiffFile<CabiIo>, d: &mut [u8]| f.read_encoded_strip(0, d);
        assert!(
            read_strile_decoded(
                &mut h_rat,
                16,
                Some(0),
                rbuf.as_mut_ptr().cast(),
                2,
                &mut dec_strip0,
            )
            .is_err()
        );
        // `tracker.try_alloc` OOM (`119`) on uncompressed partial read + valid `dec_strip0` execution.
        rraw[10 + 3 * 12 + 8] = 1;
        rraw[10 + 3 * 12 + 9] = 0;
        std::fs::write(&p_zbc, &rraw).unwrap();
        let f_oom = open_std_file_with_mode(&p_zbc, "r").unwrap();
        let tf_oom = TiffFile::open_with_options(
            CabiIo::from_std_file(f_oom, false),
            "r",
            OpenOptions {
                max_single_mem_alloc: Some(800),
                ..Default::default()
            },
            crate::core_bridge::raster::IfdReadOptions::default(),
        )
        .unwrap();
        let mut h_oom = CabiTiff::new(tf_oom, "oom", 0, crate::options::CabiOpenOptions::default());
        assert!(
            read_strile_decoded(
                &mut h_oom,
                1024,
                Some(0),
                rbuf.as_mut_ptr().cast(),
                2,
                &mut dec_strip0,
            )
            .is_err()
        );
        let f_ok = open_std_file_with_mode(&p_zbc, "r").unwrap();
        let tf_ok = TiffFile::open_with_options(
            CabiIo::from_std_file(f_ok, false),
            "r",
            OpenOptions::default(),
            crate::core_bridge::raster::IfdReadOptions::default(),
        )
        .unwrap();
        let mut h_ok = CabiTiff::new(tf_ok, "ok", 0, crate::options::CabiOpenOptions::default());
        assert_eq!(
            read_strile_decoded(
                &mut h_ok,
                4,
                Some(0),
                rbuf.as_mut_ptr().cast(),
                2,
                &mut dec_strip0,
            )
            .unwrap(),
            2
        );
        let _ = std::fs::remove_file(&p_zbc);
    }
}
