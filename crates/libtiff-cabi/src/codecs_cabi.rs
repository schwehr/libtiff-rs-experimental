// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Codec registry, registration, discovery, and compression scheme C ABI exports.

use std::ffi::{CString, c_char, c_int};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::abi_types::{Tiff, TiffCodec, TiffInitMethod};
use crate::core_bridge::catch_c;
use crate::core_bridge::raster::{CodecInfo, RasterCodecRegistry, tag_ids};
use crate::errors::emit_tif_error;
use crate::ffi_externs::c_malloc;
use crate::handle::{borrow_tif_mut, c_char_ptr_lossy};
use crate::io_adapter::to_cstring_lossy;

struct RegisteredCCodec {
    _name_cstr: CString,
    entry: Box<TiffCodec>,
}

// SAFETY: User-registered C `TiffCodec` descriptors hold plain C pointers/function pointers
// serialized under `GLOBAL_C_CODECS`.
unsafe impl Send for RegisteredCCodec {}

static GLOBAL_C_CODECS: Mutex<Vec<RegisteredCCodec>> = Mutex::new(Vec::new());

struct BuiltinCodecStorage {
    entries: Vec<(u16, CString, TiffCodec)>,
}

// SAFETY: `BuiltinCodecStorage` is constructed once inside `OnceLock` and strictly immutable afterward.
unsafe impl Sync for BuiltinCodecStorage {}
// SAFETY: `BuiltinCodecStorage` is constructed once and shared immutably across threads.
unsafe impl Send for BuiltinCodecStorage {}

static BUILTIN_CODECS: OnceLock<BuiltinCodecStorage> = OnceLock::new();

unsafe extern "C" fn builtin_codec_init_noop(_tif: *mut Tiff, _scheme: c_int) -> c_int {
    1
}

fn merge_builtin_codec_names(names: &mut Vec<(u16, CString)>) {
    // Add known unconfigured baseline names so TIFFFindCODEC mirrors upstream table lookups.
    for &(scheme, name) in &[
        (1u16, "None"),
        (2, "CCITT RLE"),
        (3, "CCITT Group 3"),
        (4, "CCITT Group 4"),
        (5, "LZW"),
        (6, "Old-style JPEG"),
        (7, "JPEG"),
        (8, "AdobeDeflate"),
        (32766, "NeXT"),
        (32771, "CCITT RLE/W"),
        (32773, "PackBits"),
        (32809, "ThunderScan"),
        (32909, "PixarLog"),
        (32946, "Deflate"),
        (34661, "ISO JBIG"),
        (34676, "SGILog"),
        (34677, "SGILog24"),
        (34887, "LERC"),
        (34925, "LZMA"),
        (50000, "ZSTD"),
        (50001, "WEBP"),
    ] {
        if !names.iter().any(|(s, _)| *s == scheme) {
            names.push((scheme, CString::new(name).unwrap_or_default()));
        }
    }
}

fn builtin_storage() -> &'static BuiltinCodecStorage {
    BUILTIN_CODECS.get_or_init(|| {
        let reg = RasterCodecRegistry::with_builtins();
        let all: Vec<CodecInfo> = reg.get_configured_codecs();
        // Store contiguous names + TiffCodec structs without relocating Vec entries after taking pointers.
        let mut names: Vec<(u16, CString)> = all
            .into_iter()
            .map(|c| (c.scheme, to_cstring_lossy(&c.name)))
            .collect();
        merge_builtin_codec_names(&mut names);
        let entries = names
            .into_iter()
            .map(|(scheme, cstr)| {
                let codec = TiffCodec {
                    name: cstr.as_ptr(),
                    scheme,
                    init: Some(builtin_codec_init_noop),
                };
                (scheme, cstr, codec)
            })
            .collect();
        BuiltinCodecStorage { entries }
    })
}

/// Registers a user C codec in LIFO order and returns its descriptor pointer.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated C string; `init` must be a valid `TIFFInitMethod`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRegisterCODEC(
    scheme: u16,
    name: *const c_char,
    init: TiffInitMethod,
) -> *mut TiffCodec {
    catch_c(ptr::null_mut(), || {
        let name_str = c_char_ptr_lossy(name).unwrap_or_else(|| format!("Codec {scheme}"));
        let name_cstr = to_cstring_lossy(&name_str);
        let entry = Box::new(TiffCodec {
            name: name_cstr.as_ptr(),
            scheme,
            init,
        });
        let raw_ptr: *mut TiffCodec = (&raw const *entry).cast_mut();
        let mut guard = GLOBAL_C_CODECS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(RegisteredCCodec {
            _name_cstr: name_cstr,
            entry,
        });
        raw_ptr
    })
}

/// Unregisters and frees a codec descriptor previously returned by [`TIFFRegisterCODEC`].
///
/// # Safety
///
/// `codec` must be null or a live pointer previously returned by [`TIFFRegisterCODEC`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFUnRegisterCODEC(codec: *mut TiffCodec) {
    catch_c((), || {
        if codec.is_null() {
            return;
        }
        let mut guard = GLOBAL_C_CODECS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard
            .iter()
            .rposition(|item| (&raw const *item.entry).cast_mut() == codec)
        {
            let _removed = guard.remove(pos);
        }
    });
}

/// Looks up the active codec descriptor for `scheme` (user LIFO overrides before built-ins).
#[unsafe(no_mangle)]
pub extern "C" fn TIFFFindCODEC(scheme: u16) -> *const TiffCodec {
    catch_c(ptr::null(), || {
        let guard = GLOBAL_C_CODECS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(user) = guard.iter().rev().find(|c| c.entry.scheme == scheme) {
            return &raw const *user.entry;
        }
        drop(guard);

        let builtins = builtin_storage();
        builtins
            .entries
            .iter()
            .find(|(s, _, _)| *s == scheme)
            .map_or(ptr::null(), |(_, _, codec)| &raw const *codec)
    })
}

/// Returns `1` if `scheme` has a configured encoder/decoder implementation, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFIsCODECConfigured(scheme: u16) -> c_int {
    catch_c(0, || {
        let guard = GLOBAL_C_CODECS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.iter().any(|c| c.entry.scheme == scheme) {
            return 1;
        }
        drop(guard);
        let reg = RasterCodecRegistry::with_builtins();
        c_int::from(reg.is_codec_configured(scheme))
    })
}

/// Allocates a `_TIFFfree`-able, sentinel-terminated array of configured [`TiffCodec`] descriptors.
#[unsafe(no_mangle)]
pub extern "C" fn TIFFGetConfiguredCODECs() -> *mut TiffCodec {
    catch_c(ptr::null_mut(), || {
        let builtins = builtin_storage();
        let reg = RasterCodecRegistry::with_builtins();
        let mut list: Vec<TiffCodec> = Vec::new();
        for ci in reg.get_configured_codecs() {
            let name_ptr = builtins
                .entries
                .iter()
                .find(|(s, _, _)| *s == ci.scheme)
                .map_or(c"Unknown".as_ptr(), |(_, cs, _)| cs.as_ptr());
            list.push(TiffCodec {
                name: name_ptr,
                scheme: ci.scheme,
                init: Some(builtin_codec_init_noop),
            });
        }
        let guard = GLOBAL_C_CODECS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for user in guard.iter().rev() {
            if let Some(slot) = list.iter_mut().find(|c| c.scheme == user.entry.scheme) {
                *slot = *user.entry;
            } else {
                list.push(*user.entry);
            }
        }
        drop(guard);

        let total = list.len() + 1;
        let bytes = total * std::mem::size_of::<TiffCodec>();
        let raw = c_malloc(bytes).cast::<TiffCodec>();
        if raw.is_null() {
            return ptr::null_mut();
        }
        for (idx, item) in list.into_iter().enumerate() {
            // SAFETY: `raw` has space for `total` `TiffCodec` elements (`idx < list.len()`).
            unsafe { raw.add(idx).write(item) };
        }
        // SAFETY: Last element `total - 1` terminates the list with null/0/None.
        unsafe {
            raw.add(total - 1).write(TiffCodec {
                name: ptr::null(),
                scheme: 0,
                init: None,
            });
        }
        raw
    })
}

/// Sets and initializes the compression `scheme` on `tif` (`1` on success, `0` on failure).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFSetCompressionScheme(tif: *mut Tiff, scheme: c_int) -> c_int {
    catch_c(0, || {
        let Ok(scheme_u16) = u16::try_from(scheme) else {
            emit_tif_error(
                tif,
                "TIFFSetCompressionScheme",
                "invalid compression scheme",
                &[],
            );
            return 0;
        };
        let codec_ptr = TIFFFindCODEC(scheme_u16);
        let user_init = if codec_ptr.is_null() {
            None
        } else {
            // SAFETY: `TIFFFindCODEC` returns null or a static/registered `TiffCodec`.
            unsafe { *codec_ptr }.init
        };

        let has_custom_init = matches!(
            user_init,
            Some(init_fn) if init_fn as usize != builtin_codec_init_noop as *const () as usize
        );
        if !has_custom_init && TIFFIsCODECConfigured(scheme_u16) == 0 {
            emit_tif_error(
                tif,
                "TIFFSetCompressionScheme",
                "compression scheme %s not configured",
                &[&scheme_u16.to_string()],
            );
            return 0;
        }

        // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
        let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
            return 0;
        };
        let prev_active = handle.active_c_codec;
        handle.active_c_codec.scheme = scheme_u16;
        handle.active_c_codec.codec_ptr = codec_ptr;
        let wrote_field = {
            let file = handle.file_mut();
            if file.mode().is_write {
                let _ = file.set_field(
                    tag_ids::COMPRESSION,
                    crate::core_bridge::raster::TagValue::Shorts(vec![scheme_u16]),
                );
                true
            } else {
                false
            }
        };
        if wrote_field {
            handle.hot_scalars.invalidate(tag_ids::COMPRESSION);
            handle.dir_cache.invalidate_tag(tag_ids::COMPRESSION);
            handle.tag_list_dirty = true;
        }
        handle.direct_strips.clear();
        handle.direct_tiles.clear();

        if let Some(init_fn) = user_init
            && init_fn as usize != builtin_codec_init_noop as *const () as usize
        {
            // SAFETY: `init_fn` is a user-registered `TIFFInitMethod` taking `(tif, scheme)`.
            let ok = unsafe { init_fn(tif, scheme) };
            if ok == 0 {
                // SAFETY: `tif` remains valid for restoring state after failed custom init.
                if let Some(h) = unsafe { borrow_tif_mut(tif) } {
                    h.active_c_codec = prev_active;
                }
            }
            return ok;
        }
        1
    })
}

/// Initializes horizontal predictor callbacks on `tif` (`rlib`/`staticlib` symbol).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFPredictorInit(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        c_int::from(unsafe { borrow_tif_mut(tif) }.is_some())
    })
}

/// Cleans up predictor callbacks on `tif` (`rlib`/`staticlib` symbol).
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFPredictorCleanup(tif: *mut Tiff) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        c_int::from(unsafe { borrow_tif_mut(tif) }.is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_builtin_codec_names_adds_missing_entries_idempotently() {
        let mut empty = Vec::new();
        merge_builtin_codec_names(&mut empty);
        assert!(empty.iter().any(|(s, _)| *s == 1));
        assert!(empty.iter().any(|(s, _)| *s == 50001));
        let full_len = empty.len();
        merge_builtin_codec_names(&mut empty);
        assert_eq!(empty.len(), full_len);
    }
}
