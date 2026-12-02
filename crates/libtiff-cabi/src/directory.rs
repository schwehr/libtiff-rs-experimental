// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Directory navigation, creation, checkpoint/rewrite, and flag query C ABI exports.

use std::ffi::{c_char, c_int};

use crate::abi_types::{TdirT, Tiff, TiffFieldArray, ToffT};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{
    FieldDomain, Result as CoreResult, StrileKind, TiffError, TiffFile, TiffIo, tag_ids,
};
use crate::errors::{emit_tif_error, emit_tif_warning};
use crate::fields::{apply_c_tag_extender, merge_c_field_array};
use crate::handle::{PendingSubifd, borrow_tif, borrow_tif_mut};
use crate::io_adapter::{CabiIo, cstr_to_string};

pub(crate) fn validate_readable_main_ifd_dims(file: &TiffFile<CabiIo>) -> Result<(), String> {
    if !file.has_active_ifd() || file.current_dir_offset() == 0 {
        return Ok(());
    }
    let Ok(scan) = file.scanline_size64() else {
        return Err(String::from("invalid scanline size"));
    };
    let strile_res = if file.is_tiled() {
        file.tile_size64()
    } else {
        file.strip_size64()
    };
    let Ok(strile) = strile_res else {
        return Err(String::from("invalid strile size"));
    };
    let max_signed = isize::MAX as u64;
    if scan == 0 || scan > max_signed || strile == 0 || strile > max_signed {
        return Err(format!(
            "invalid directory buffer dimensions (scanline={scan}, strile={strile})"
        ));
    }
    Ok(())
}

pub(crate) fn warn_unknown_tags_if_enabled(tif: *mut Tiff) {
    // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
    let Some(handle) = (unsafe { borrow_tif(tif) }) else {
        return;
    };
    if !handle.open_opts.warn_about_unknown_tags {
        return;
    }
    let file = handle.file_ref();
    let mut tags: Vec<u32> = file
        .field_registry()
        .fields_for_domain(handle.active_domain)
        .filter(|fi| fi.is_anonymous && file.has_field(fi.tag))
        .map(|fi| fi.tag)
        .collect();
    if tags.is_empty() {
        return;
    }
    tags.sort_unstable();
    tags.dedup();
    for tag in tags {
        emit_tif_warning(
            tif,
            "TIFFReadDirectory",
            &format!("Unknown field with tag {tag} (0x{tag:x}) encountered"),
            &[],
        );
    }
}

fn finish_dir_switch(
    tif: *mut Tiff,
    domain: FieldDomain,
    fallback_empty: bool,
    run_extender: bool,
) {
    // SAFETY: Caller passes live `tif` handle after a directory state change.
    let handle = unsafe { &mut *tif.cast::<crate::handle::CabiTiff>() };
    handle.clear_dir_caches();
    handle.tag_list_cache.clear();
    handle.tag_list_dirty = true;
    handle.dir_dirty = false;
    handle.active_domain = domain;
    handle.cur_dir_fallback_empty = fallback_empty;
    handle.hot_set_eligible = handle.file_ref().mode().is_write && fallback_empty;
    if run_extender {
        apply_c_tag_extender(tif);
    }
    if !fallback_empty {
        warn_unknown_tags_if_enabled(tif);
    }
}

#[derive(Clone, Copy)]
struct DirRollbackSnap {
    restore_off: Option<u64>,
    dir_idx: Option<TdirT>,
    domain: FieldDomain,
    fallback_empty: bool,
    dir_dirty: bool,
    hot_set_eligible: bool,
}

fn snap_dir_state(handle: &crate::handle::CabiTiff) -> DirRollbackSnap {
    let dir_off = handle.file_ref().current_dir_offset();
    DirRollbackSnap {
        restore_off: (handle.file_ref().has_active_ifd() && dir_off != 0).then_some(dir_off),
        dir_idx: handle.file_ref().current_directory(),
        domain: handle.active_domain,
        fallback_empty: handle.cur_dir_fallback_empty,
        dir_dirty: handle.dir_dirty,
        hot_set_eligible: handle.hot_set_eligible,
    }
}

fn rollback_failed_dir_switch(handle: &mut crate::handle::CabiTiff, snap: DirRollbackSnap) {
    handle.clear_dir_caches();
    handle.tag_list_cache.clear();
    handle.tag_list_dirty = true;
    if let Some(dir_off) = snap.restore_off {
        let restored = if snap.domain == FieldDomain::Main {
            handle.file_mut().set_sub_directory(dir_off)
        } else {
            handle
                .file_mut()
                .set_sub_directory_in_domain(dir_off, snap.domain)
        };
        if restored.is_ok() {
            handle.active_domain = snap.domain;
            handle.cur_dir_fallback_empty = snap.fallback_empty;
            handle.dir_dirty = snap.dir_dirty;
            handle.hot_set_eligible = snap.hot_set_eligible;
            return;
        }
    }
    if let Some(idx) = snap.dir_idx {
        let _ = handle.file_mut().set_directory(idx);
    }
    handle.active_domain = snap.domain;
    handle.cur_dir_fallback_empty = snap.fallback_empty;
    handle.dir_dirty = false;
    handle.hot_set_eligible = false;
}

fn read_ifd_u16(b: &[u8], be: bool) -> u16 {
    let arr = [b[0], b[1]];
    if be {
        u16::from_be_bytes(arr)
    } else {
        u16::from_le_bytes(arr)
    }
}

fn read_ifd_u32(b: &[u8], be: bool) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if be {
        u32::from_be_bytes(arr)
    } else {
        u32::from_le_bytes(arr)
    }
}

fn read_ifd_u64(b: &[u8], be: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if be {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

fn locate_subifd_slot_base(
    io: &CabiIo,
    ifd_off: u64,
    is_bigtiff: bool,
    big_endian: bool,
    count: usize,
) -> CoreResult<(u64, u8)> {
    let (hdr_len, entry_sz, val_off_rel, elem_sz): (usize, u64, u64, u8) = if is_bigtiff {
        (8, 20, 12, 8)
    } else {
        (2, 12, 8, 4)
    };
    let mut hdr = [0u8; 8];
    io.read_at(ifd_off, &mut hdr[..hdr_len])?;
    let n_entries = if is_bigtiff {
        read_ifd_u64(&hdr, big_endian)
    } else {
        u64::from(read_ifd_u16(&hdr[..2], big_endian))
    };
    let mut ent = [0u8; 20];
    let ent_len = if is_bigtiff { 20 } else { 12 };
    for idx in 0..n_entries {
        let ent_off = ifd_off + hdr_len as u64 + idx * entry_sz;
        io.read_at(ent_off, &mut ent[..ent_len])?;
        if u32::from(read_ifd_u16(&ent[..2], big_endian)) == tag_ids::SUBIFD {
            let slot_base = if count == 1 {
                ent_off + val_off_rel
            } else if is_bigtiff {
                read_ifd_u64(&ent[12..20], big_endian)
            } else {
                u64::from(read_ifd_u32(&ent[8..12], big_endian))
            };
            return Ok((slot_base, elem_sz));
        }
    }
    Err(TiffError::Io(String::from(
        "SubIFD tag entry not found in written IFD",
    )))
}

fn patch_subifd_slot(io: &CabiIo, pending: &PendingSubifd, sub_off: u64) -> CoreResult<()> {
    let slot_off =
        pending.slot_base_offset + (pending.next_index as u64) * u64::from(pending.elem_size);
    if pending.elem_size == 4 {
        let Ok(off32) = u32::try_from(sub_off) else {
            return Err(TiffError::Overflow(
                "SubIFD offset overflows 32-bit classic IFD",
            ));
        };
        let raw = if pending.big_endian {
            off32.to_be_bytes()
        } else {
            off32.to_le_bytes()
        };
        io.write_bytes_at(slot_off, &raw)?;
    } else {
        let raw = if pending.big_endian {
            sub_off.to_be_bytes()
        } else {
            sub_off.to_le_bytes()
        };
        io.write_bytes_at(slot_off, &raw)?;
    }
    io.flush_stream();
    Ok(())
}

/// Advances to the next main directory in the file (`TIFFReadDirectory`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadDirectory(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let snap = snap_dir_state(handle);
        match handle.file_mut().read_directory() {
            Ok(true) => {
                if let Err(msg) = validate_readable_main_ifd_dims(handle.file_ref()) {
                    rollback_failed_dir_switch(handle, snap);
                    emit_tif_error(tif, "TIFFReadDirectory", &msg, &[]);
                    return 0;
                }
                finish_dir_switch(tif, FieldDomain::Main, false, true);
                1
            }
            Ok(false) => 0,
            Err(e) => {
                emit_tif_error(tif, "TIFFReadDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

fn push_pending_subifd(
    handle: &mut crate::handle::CabiTiff,
    dir_off: u64,
    is_bigtiff: bool,
    big_endian: bool,
    child_subifds: usize,
) -> CoreResult<()> {
    let (slot_base_offset, elem_size) = locate_subifd_slot_base(
        handle.file_ref().io(),
        dir_off,
        is_bigtiff,
        big_endian,
        child_subifds,
    )?;
    handle.pending_subifds.push(PendingSubifd {
        slot_base_offset,
        elem_size,
        big_endian,
        total_count: child_subifds,
        next_index: 0,
    });
    Ok(())
}

fn write_directory_inner(handle: &mut crate::handle::CabiTiff) -> CoreResult<()> {
    let child_subifds = handle
        .file_ref()
        .get_field(tag_ids::SUBIFD)
        .map_or(0, |v| v.element_count());
    let is_bigtiff = handle.file_ref().is_bigtiff();
    let big_endian = handle.file_ref().is_big_endian();
    if !handle.pending_subifds.is_empty() {
        let sub_off = handle.file_mut().write_custom_directory()?;
        let top_copy = *handle
            .pending_subifds
            .last()
            .expect("non-empty pending_subifds");
        patch_subifd_slot(handle.file_ref().io(), &top_copy, sub_off)?;
        let finished = {
            let top = handle
                .pending_subifds
                .last_mut()
                .expect("non-empty pending_subifds");
            top.next_index += 1;
            top.next_index >= top.total_count
        };
        if finished {
            handle.pending_subifds.pop();
        }
        if child_subifds > 0 {
            push_pending_subifd(handle, sub_off, is_bigtiff, big_endian, child_subifds)?;
        }
        if !handle.pending_subifds.is_empty() {
            handle
                .file_mut()
                .create_custom_directory_in(FieldDomain::Main)?;
        }
        return Ok(());
    }
    let dir_off = handle.file_mut().write_directory()?;
    if child_subifds > 0 {
        push_pending_subifd(handle, dir_off, is_bigtiff, big_endian, child_subifds)?;
        handle
            .file_mut()
            .create_custom_directory_in(FieldDomain::Main)?;
    }
    Ok(())
}

/// Writes and flushes the current directory and creates a fresh blank directory (`TIFFWriteDirectory`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteDirectory(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match write_directory_inner(handle) {
            Ok(()) => {
                finish_dir_switch(tif, FieldDomain::Main, true, true);
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFWriteDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Unconditionally relocates and rewrites the active directory at EOF (`TIFFRewriteDirectory`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRewriteDirectory(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().rewrite_directory() {
            Ok(_) => {
                handle.invalidate_strile_caches();
                handle.hot_set_eligible = false;
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFRewriteDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Flushes dirty data and syncs directory metadata in place while keeping it active.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCheckpointDirectory(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().checkpoint_directory() {
            Ok(_) => {
                handle.invalidate_strile_caches();
                handle.hot_set_eligible = false;
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFCheckpointDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Creates a fresh blank main directory (`0` on success, `-1` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCreateDirectory(tif: *mut Tiff) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        match handle.file_mut().create_directory() {
            Ok(()) => {
                finish_dir_switch(tif, FieldDomain::Main, true, true);
                0
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFCreateDirectory", &e.to_string(), &[]);
                -1
            }
        }
    })
}

/// Creates a blank EXIF sub-directory (`0` on success, `-1` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCreateEXIFDirectory(tif: *mut Tiff) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        match handle
            .file_mut()
            .create_custom_directory_in(FieldDomain::Exif)
        {
            Ok(()) => {
                finish_dir_switch(tif, FieldDomain::Exif, false, false);
                0
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFCreateEXIFDirectory", &e.to_string(), &[]);
                -1
            }
        }
    })
}

/// Creates a blank GPS sub-directory (`0` on success, `-1` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCreateGPSDirectory(tif: *mut Tiff) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        match handle
            .file_mut()
            .create_custom_directory_in(FieldDomain::Gps)
        {
            Ok(()) => {
                finish_dir_switch(tif, FieldDomain::Gps, false, false);
                0
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFCreateGPSDirectory", &e.to_string(), &[]);
                -1
            }
        }
    })
}

/// Creates a blank custom sub-directory configured with `infoarray` (`0` on success, `-1` on error).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `infoarray` must be null or a valid
/// `TIFFFieldArray` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCreateCustomDirectory(
    tif: *mut Tiff,
    infoarray: *const TiffFieldArray,
) -> c_int {
    catch_c(-1, || {
        // SAFETY: Caller guarantees `infoarray` is null or valid `TIFFFieldArray`.
        let domain = unsafe { merge_c_field_array(tif, infoarray) };
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return -1;
        };
        match handle.file_mut().create_custom_directory_in(domain) {
            Ok(()) => {
                finish_dir_switch(tif, domain, false, false);
                0
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFCreateCustomDirectory", &e.to_string(), &[]);
                -1
            }
        }
    })
}

/// Resets directory tags and per-directory caches (`TIFFFreeDirectory`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFFreeDirectory(tif: *mut Tiff) {
    catch_c((), || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return;
        };
        handle.clear_dir_caches();
        handle.tag_list_cache.clear();
        handle.tag_list_dirty = true;
        handle.hot_set_eligible = handle.file_ref().mode().is_write;
        let file = handle.file_mut();
        if file.mode().is_write {
            let _ = file.create_directory();
        }
    });
}

/// Switches to 0-based main directory `dirnum` (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetDirectory(tif: *mut Tiff, dirnum: TdirT) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let snap = snap_dir_state(handle);
        match handle.file_mut().set_directory(dirnum) {
            Ok(true) => {
                if let Err(msg) = validate_readable_main_ifd_dims(handle.file_ref()) {
                    rollback_failed_dir_switch(handle, snap);
                    emit_tif_error(tif, "TIFFSetDirectory", &msg, &[]);
                    return 0;
                }
                finish_dir_switch(tif, FieldDomain::Main, false, true);
                1
            }
            Ok(false) => 0,
            Err(e) => {
                emit_tif_error(tif, "TIFFSetDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Loads a sub-directory at byte offset `diroff` (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetSubDirectory(tif: *mut Tiff, diroff: u64) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed for this C call.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        if diroff == 0 {
            return 0;
        }
        let snap = snap_dir_state(handle);
        match handle.file_mut().set_sub_directory(diroff) {
            Ok(()) => {
                if let Err(msg) = validate_readable_main_ifd_dims(handle.file_ref()) {
                    rollback_failed_dir_switch(handle, snap);
                    emit_tif_error(tif, "TIFFSetSubDirectory", &msg, &[]);
                    return 0;
                }
                finish_dir_switch(tif, FieldDomain::Main, false, true);
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFSetSubDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

fn read_domain_dir_at_offset(
    tif: *mut Tiff,
    diroff: u64,
    target_tag: u32,
    domain: FieldDomain,
    module: &str,
) -> c_int {
    if diroff == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return 0;
    };
    let file = handle.file_mut();
    let matches_parent = file.get_field(target_tag).and_then(|v| v.first_u64()) == Some(diroff);
    let res = if matches_parent {
        if domain == FieldDomain::Exif {
            file.read_exif_directory()
        } else {
            file.read_gps_directory()
        }
    } else {
        file.set_sub_directory_in_domain(diroff, domain)
            .map(|()| true)
    };
    match res {
        Ok(true) => {
            finish_dir_switch(tif, domain, false, false);
            1
        }
        Ok(false) => 0,
        Err(e) => {
            emit_tif_error(tif, module, &e.to_string(), &[]);
            0
        }
    }
}

/// Reads the EXIF directory at byte offset `diroff` (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadEXIFDirectory(tif: *mut Tiff, diroff: u64) -> c_int {
    catch_c(0, || {
        read_domain_dir_at_offset(
            tif,
            diroff,
            tag_ids::EXIFIFD,
            FieldDomain::Exif,
            "TIFFReadEXIFDirectory",
        )
    })
}

/// Reads the GPS directory at byte offset `diroff` (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadGPSDirectory(tif: *mut Tiff, diroff: u64) -> c_int {
    catch_c(0, || {
        read_domain_dir_at_offset(
            tif,
            diroff,
            tag_ids::GPSIFD,
            FieldDomain::Gps,
            "TIFFReadGPSDirectory",
        )
    })
}

/// Reads a custom directory at `diroff` using fields described by `infoarray`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `infoarray` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadCustomDirectory(
    tif: *mut Tiff,
    diroff: u64,
    infoarray: *const TiffFieldArray,
) -> c_int {
    catch_c(0, || {
        if diroff == 0 {
            return 0;
        }
        // SAFETY: Caller guarantees `infoarray` is null or valid `TIFFFieldArray`.
        let domain = unsafe { merge_c_field_array(tif, infoarray) };
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle
            .file_mut()
            .set_sub_directory_in_domain(diroff, domain)
        {
            Ok(()) => {
                finish_dir_switch(tif, domain, false, false);
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFReadCustomDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Writes the active custom/EXIF/GPS directory and stores its file offset in `*pdiroff`.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle, and `pdiroff` null or writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteCustomDirectory(tif: *mut Tiff, pdiroff: *mut u64) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().write_custom_directory() {
            Ok(off) => {
                if !pdiroff.is_null() {
                    // SAFETY: Caller guarantees non-null `pdiroff` is writable.
                    unsafe { *pdiroff = off };
                }
                handle.clear_dir_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFWriteCustomDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Returns the 0-based index of the current main directory (`u32::MAX` when unsaved/custom).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCurrentDirectory(tif: *const Tiff) -> TdirT {
    catch_c(TdirT::MAX, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return TdirT::MAX;
        };
        handle.file_ref().current_directory().unwrap_or(TdirT::MAX)
    })
}

/// Returns the on-disk byte offset of the current directory (`0` if unsaved).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFCurrentDirOffset(tif: *const Tiff) -> u64 {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| h.file_ref().current_dir_offset())
    })
}

/// Counts directories in the main IFD chain.
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFNumberOfDirectories(tif: *mut Tiff) -> TdirT {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().number_of_directories() {
            Ok(n) => n,
            Err(e) => {
                emit_tif_error(tif, "TIFFNumberOfDirectories", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Returns `1` if the active directory has no next sibling directory, `0` otherwise.
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFLastDirectory(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        c_int::from(handle.file_ref().last_directory())
    })
}

/// Unlinks the 1-based main directory `dirnum` from the IFD chain (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFUnlinkDirectory(tif: *mut Tiff, dirnum: TdirT) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().unlink_directory_one_based(dirnum) {
            Ok(()) => {
                handle.clear_dir_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFUnlinkDirectory", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Initializes strip/tile arrays on a writable directory (`TIFFSetupStrips`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetupStrips(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let file = handle.file_mut();
        if !file.mode().is_write {
            return 0;
        }
        let tiled = file.is_tiled();
        let _ = file.write_check(tiled);
        handle.invalidate_strile_caches();
        1
    })
}

/// Validates writable raster configuration before strip/tile output (`TIFFWriteCheck`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle; `module` must be null or a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFWriteCheck(
    tif: *mut Tiff,
    tiles: c_int,
    module: *const c_char,
) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        // SAFETY: Caller guarantees `module` is null or a valid NUL-terminated C string.
        let mod_name =
            unsafe { cstr_to_string(module) }.unwrap_or_else(|| String::from("TIFFWriteCheck"));
        match handle.file_mut().write_check(tiles != 0) {
            Ok(()) => {
                handle.invalidate_strile_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, &mod_name, &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Enables metadata-first COG deferred strile array writing (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFDeferStrileArrayWriting(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().defer_strile_array_writing() {
            Ok(()) => 1,
            Err(e) => {
                emit_tif_error(tif, "TIFFDeferStrileArrayWriting", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Flushes deferred `Strip*`/`Tile*` arrays into the written IFD (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFForceStrileArrayWriting(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        match handle.file_mut().force_strile_array_writing() {
            Ok(StrileKind::Strips | StrileKind::Tiles) => {
                handle.invalidate_strile_caches();
                1
            }
            Err(e) => {
                emit_tif_error(tif, "TIFFForceStrileArrayWriting", &e.to_string(), &[]);
                0
            }
        }
    })
}

/// Updates the tracked logical file write offset cursor (`TIFFSetWriteOffset`).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetWriteOffset(tif: *mut Tiff, off: ToffT) {
    catch_c((), || {
        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        if let Some(handle) = unsafe { borrow_tif_mut(tif) } {
            handle.file_mut().set_write_offset(off);
        }
    });
}

/// Returns `1` if file byte order differs from native CPU byte order (`TIFFIsByteSwapped`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsByteSwapped(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().is_byte_swapped()))
    })
}

/// Returns `1` if the active directory uses tiles (`TIFFIsTiled`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsTiled(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().is_tiled()))
    })
}

/// Returns `1` if `YCbCr` chroma upsampling is active (`TIFFIsUpSampled`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsUpSampled(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().is_upsampled()))
    })
}

/// Returns `1` when bit fill order is MSB-to-LSB (`TIFFIsMSB2LSB`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsMSB2LSB(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| {
            c_int::from(matches!(
                h.file_ref().host_fill_order(),
                crate::core_bridge::raster::FillOrder::Msb2Lsb
            ))
        })
    })
}

/// Returns `1` if file byte order is big-endian (`TIFFIsBigEndian`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsBigEndian(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().is_big_endian()))
    })
}

/// Returns `1` if the file uses the 64-bit `BigTIFF` format (`TIFFIsBigTIFF`).
///
/// # Safety
///
/// `tif` must be null or a live `*const TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFIsBigTIFF(tif: *const Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        unsafe { borrow_tif(tif) }.map_or(0, |h| c_int::from(h.file_ref().is_bigtiff()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subifd_binary_helpers_and_validation_edge_cases() {
        assert_eq!(read_ifd_u16(&[0x12, 0x34], true), 0x1234);
        assert_eq!(read_ifd_u16(&[0x12, 0x34], false), 0x3412);
        assert_eq!(read_ifd_u32(&[1, 2, 3, 4], true), 0x0102_0304);
        assert_eq!(read_ifd_u32(&[1, 2, 3, 4], false), 0x0403_0201);
        assert_eq!(
            read_ifd_u64(&[1, 2, 3, 4, 5, 6, 7, 8], true),
            0x0102_0304_0506_0708
        );
        assert_eq!(
            read_ifd_u64(&[1, 2, 3, 4, 5, 6, 7, 8], false),
            0x0807_0605_0403_0201
        );

        warn_unknown_tags_if_enabled(std::ptr::null_mut());

        // Test `locate_subifd_slot_base` and `patch_subifd_slot` across BE/LE, Classic/BigTIFF, and errors.
        let io_ro = CabiIo::from_client_procs(
            -1,
            std::ptr::null_mut(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
        );
        assert!(locate_subifd_slot_base(&io_ro, 0, false, false, 1).is_err());
        let bad_pend = PendingSubifd {
            slot_base_offset: 0,
            elem_size: 4,
            big_endian: false,
            total_count: 1,
            next_index: 0,
        };
        assert!(patch_subifd_slot(&io_ro, &bad_pend, u64::from(u32::MAX) + 1).is_err());
        assert!(patch_subifd_slot(&io_ro, &bad_pend, 16).is_err());
        let bad_pend_be4 = PendingSubifd {
            big_endian: true,
            ..bad_pend
        };
        assert!(patch_subifd_slot(&io_ro, &bad_pend_be4, 16).is_err());
        let bad_pend_8 = PendingSubifd {
            elem_size: 8,
            big_endian: true,
            ..bad_pend
        };
        assert!(patch_subifd_slot(&io_ro, &bad_pend_8, 16).is_err());

        // Valid buffer without SubIFD tag returns missing-tag error from `locate_subifd_slot_base`.
        let tmp = std::env::temp_dir().join(format!("cabi_dir_edge_{}.tif", std::process::id()));
        let mut raw = vec![0u8; 64];
        raw[0..2].copy_from_slice(&1u16.to_le_bytes()); // count = 1
        raw[2..4].copy_from_slice(&256u16.to_le_bytes()); // tag = 256 (not 330)
        std::fs::write(&tmp, &raw).unwrap();
        let ctmp = crate::io_adapter::to_cstring_lossy(tmp.to_str().unwrap());
        let fd = crate::io_adapter::open_unix_path(&ctmp, "r+").unwrap();
        let io_ok = CabiIo::from_fd_with_mode(fd, false);
        assert!(locate_subifd_slot_base(&io_ok, 0, false, false, 1).is_err());
        assert!(locate_subifd_slot_base(&io_ok, 0, true, false, 1).is_err());
        let _ = patch_subifd_slot(&io_ok, &bad_pend_be4, 0x1234);
        let _ = patch_subifd_slot(&io_ok, &bad_pend_8, 0x1234_5678_9ABC_DEF0);
        io_ok.close_stream();

        // Cover `validate_readable_main_ifd_dims` `scanline_size64()` error (line 23) and
        // `rollback_failed_dir_switch` Ok/Err restore branches (lines 135, 138).
        let ctmp = crate::io_adapter::to_cstring_lossy(tmp.to_str().unwrap());
        // SAFETY: Valid local temporary file and C ABI lifecycle.
        unsafe {
            let wt = crate::open_close::TIFFOpen(ctmp.as_ptr(), c"w".as_ptr());
            assert!(!wt.is_null());
            let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(
                    crate::fields::TIFFSetField,
                );
            setf(wt, 256, 2u32);
            setf(wt, 257, 2u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            let px = [1u8, 2, 3, 4];
            crate::raster::TIFFWriteEncodedStrip(wt, 0, px.as_ptr().cast_mut().cast(), 4);
            crate::open_close::TIFFClose(wt);

            let rt = crate::open_close::TIFFOpen(ctmp.as_ptr(), c"r+".as_ptr());
            assert!(!rt.is_null());
            let handle = &mut *rt.cast::<crate::handle::CabiTiff>();
            let snap_ok = snap_dir_state(handle);
            rollback_failed_dir_switch(handle, snap_ok);
            let snap_bad_off = DirRollbackSnap {
                restore_off: Some(u64::MAX),
                ..snap_ok
            };
            rollback_failed_dir_switch(handle, snap_bad_off);
            crate::open_close::TIFFCleanup(rt);
        }
        let mut exif_raw = Vec::new();
        exif_raw.extend_from_slice(b"II*\0");
        exif_raw.extend_from_slice(&8u32.to_le_bytes());
        let exif_off = 8u32 + 2 + 10 * 12 + 4; // 134
        let ifd_e: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 2),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, exif_off + 18),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 4),
            (34665, 4, 1, exif_off),
        ];
        exif_raw.extend_from_slice(&10u16.to_le_bytes());
        for &(t, ty, cnt, val) in ifd_e {
            exif_raw.extend_from_slice(&t.to_le_bytes());
            exif_raw.extend_from_slice(&ty.to_le_bytes());
            exif_raw.extend_from_slice(&cnt.to_le_bytes());
            exif_raw.extend_from_slice(&val.to_le_bytes());
        }
        exif_raw.extend_from_slice(&0u32.to_le_bytes());
        exif_raw.extend_from_slice(&1u16.to_le_bytes());
        exif_raw.extend_from_slice(&36864u16.to_le_bytes());
        exif_raw.extend_from_slice(&7u16.to_le_bytes());
        exif_raw.extend_from_slice(&4u32.to_le_bytes());
        exif_raw.extend_from_slice(b"0230");
        exif_raw.extend_from_slice(&0u32.to_le_bytes());
        exif_raw.resize(usize::try_from(exif_off + 24).unwrap(), 0);
        std::fs::write(&tmp, &exif_raw).unwrap();
        let f_ex = crate::io_adapter::open_std_file_with_mode(&tmp, "r").unwrap();
        let mut tf_ex = crate::core_bridge::raster::TiffFile::open_with_options(
            CabiIo::from_std_file(f_ex, false),
            "r",
            crate::core_bridge::raster::OpenOptions::default(),
            crate::core_bridge::raster::IfdReadOptions::default(),
        )
        .unwrap();
        assert!(tf_ex.read_exif_directory().unwrap());
        assert!(validate_readable_main_ifd_dims(&tf_ex).is_err());
        drop(tf_ex);
        let _ = std::fs::remove_file(tmp);
    }
}
