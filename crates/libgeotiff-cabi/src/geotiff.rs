// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Core `geotiff.h` lifecycle, `GeoKey` read/write/info, dictionary lookup,
//! `GTIFPrint`/`GTIFImport`, and raster<->PCS transformation C ABI entrypoints.

use core::ffi::{c_char, c_int, c_uint, c_void};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::BufRead as _;
use std::sync::{Arc, Mutex};

#[cfg(not(all(target_arch = "x86_64", not(windows))))]
use c_variadic_abi::va_list::VaArgSource as _;

use crate::abi_types::{
    CFile, GtErrorCallback, GtifPrintMethod, GtifReadMethod, Gtiff, GtiffFlags, MAX_VALUES, PinfoT,
    TIFFTAG_GEOPIXELSCALE, TIFFTAG_GEOTIEPOINTS, TIFFTAG_GEOTRANSMATRIX, TagType, TagTypeRaw, Tiff,
    TiffMethod,
};
use crate::catch_ffi;
use crate::core_bridge::{
    CMethodsHost, DictGeoKeyEntry, DictGeoKeyValue, GeoKeyValue, GeoTiff, GeoTiffError,
    GeoTiffMetadata, GeoTiffVersion, KeysErrorCallback, KeysErrorLevel, KeysKeyInfo, KeysTagData,
    KeysTagType, ProjEpsgResolver, gtif_import, gtif_print_with_resolver, image_to_pcs,
    init_abi_gtiff, key_code, key_name, key_name_ex, keys_tag_type_to_abi, pcs_to_image,
    release_owned_proj_context, tag_code, tag_name, type_code, type_name, value_code, value_name,
    value_name_ex, with_proj_context,
};
use crate::ffi_externs::{
    alloc_c_str, cstr_bytes, cstr_to_string_lossy, read_c_line_raw, write_c_str_bytes,
    write_c_stream,
};
use crate::simpletags::GTIFSetSimpleTagsMethods;
#[cfg(not(all(target_arch = "x86_64", not(windows))))]
use crate::variadic::KeySetVaList;

#[derive(Clone, Copy)]
pub(crate) struct HotKeySlot {
    key: u16,
    /// `0` = empty, `1` = scalar `Short`, `2` = scalar `Double`.
    kind: u8,
    dirty: bool,
    val_bits: u64,
}

impl HotKeySlot {
    const EMPTY: Self = Self {
        key: 0,
        kind: 0,
        dirty: false,
        val_bits: 0,
    };
}

#[inline]
const fn hot_slot_idx(key: u16) -> usize {
    ((key as usize) ^ ((key as usize) >> 10)) & 15
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn flush_one_slot(slot: &mut HotKeySlot, inner: &mut GeoTiff<'static>) {
    slot.dirty = false;
    if slot.kind == 1 {
        let _ = inner.key_set_short(slot.key, slot.val_bits as u16);
    } else {
        let _ = inner.key_set_double(slot.key, f64::from_bits(slot.val_bits));
    }
}

/// Flushes any dirty scalar `GeoKey` values buffered in `state.hot` into `state.inner`.
#[inline]
pub(crate) fn flush_hot_scalars(state: &mut GtiffCState) {
    if state.hot_dirty_mask == 0 {
        return;
    }
    let mut mask = state.hot_dirty_mask;
    state.hot_dirty_mask = 0;
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= !(1_u16 << idx);
        flush_one_slot(&mut state.hot[idx], &mut state.inner);
    }
}

/// Clears all entries from `state.hot` after bulk replacement (`GTIFImport`/`GTIFSetFromProj4`).
#[inline]
pub(crate) fn invalidate_hot_scalars(state: &mut GtiffCState) {
    state.hot_dirty_mask = 0;
    state.hot = [HotKeySlot::EMPTY; 16];
}

#[repr(C)]
pub(crate) struct GtiffCState {
    pub(crate) abi: Gtiff,
    pub(crate) inner: GeoTiff<'static>,
    pub(crate) hot: [HotKeySlot; 16],
    pub(crate) hot_dirty_mask: u16,
}

static BORROWED_CSTR_CACHE: Mutex<Option<BTreeMap<(usize, usize), usize>>> = Mutex::new(None);

thread_local! {
    static NAME_RING: RefCell<NameRingBuf> = const {
        RefCell::new(NameRingBuf {
            slots: [[0; 160]; 4],
            next: 0,
        })
    };
}

struct NameRingBuf {
    slots: [[u8; 160]; 4],
    next: usize,
}

impl NameRingBuf {
    fn write_str(&mut self, s: &str) -> *mut c_char {
        let idx = self.next;
        self.next = (idx + 1) % self.slots.len();
        copy_to_c_buf(s, &mut self.slots[idx])
    }
}

fn copy_to_c_buf<T: Copy>(s: &str, buf: &mut [T]) -> *mut c_char {
    // SAFETY: Caller passes a non-empty `[u8; N]` or `[c_char; N]` slice; writing byte-wise keeps alignment 1.
    let bytes_out =
        unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len()) };
    write_c_str_bytes(bytes_out, s)
}

fn cow_name_to_c_ptr(cow: Cow<'static, str>, gtif_opt: Option<&mut GtiffCState>) -> *mut c_char {
    match cow {
        Cow::Borrowed(s) => {
            let key = (s.as_ptr() as usize, s.len());
            let mut guard = crate::lock_unpoisoned(&BORROWED_CSTR_CACHE);
            let map = guard.get_or_insert_with(BTreeMap::new);
            if let Some(&addr) = map.get(&key) {
                return addr as *mut c_char;
            }
            let ptr = alloc_c_str(s);
            if !ptr.is_null() {
                map.insert(key, ptr as usize);
            }
            ptr
        }
        Cow::Owned(s) => {
            if let Some(state) = gtif_opt {
                return copy_to_c_buf(&s, &mut state.abi.sz_tmp_buffer_for_gtif_value_name_ex);
            }
            NAME_RING.with(|cell| cell.borrow_mut().write_str(&s))
        }
    }
}

fn make_error_callback(
    error_callback: GtErrorCallback,
    gtif_addr: Arc<AtomicUsize>,
) -> Option<KeysErrorCallback> {
    let cb = error_callback?;
    Some(Box::new(move |level: KeysErrorLevel, msg: &str| {
        let lvl = match level {
            KeysErrorLevel::Warning => crate::abi_types::LIBGEOTIFF_WARNING,
            KeysErrorLevel::Error => crate::abi_types::LIBGEOTIFF_ERROR,
        };
        let c_msg = alloc_c_str(msg);
        let gtif_raw = gtif_addr.load(Ordering::Acquire);
        if !c_msg.is_null() {
            // SAFETY: `gtif_raw` points to the live owning `GtiffCState`; `"C-unwind"` preserves `catch_ffi` in `--release`.
            unsafe {
                let f = core::mem::transmute::<
                    unsafe extern "C" fn(*mut Gtiff, c_int, *const c_char, ...),
                    unsafe extern "C-unwind" fn(*mut Gtiff, c_int, *const c_char, ...),
                >(cb);
                f(gtif_raw as *mut Gtiff, lvl, c"%s".as_ptr(), c_msg);
            }
            crate::ffi_externs::c_free(c_msg.cast::<c_void>());
        }
    }))
}

pub(crate) fn sync_abi_state(state: &mut GtiffCState) {
    let ([ver, maj, min], nkeys) = state.inner.directory_info();
    state.abi.gt_version = ver;
    state.abi.gt_rev_major = maj;
    state.abi.gt_rev_minor = min;
    state.abi.gt_num_keys = c_int::try_from(nkeys).unwrap_or(c_int::MAX);
}

fn new_gtiff_impl(
    tif: *mut Tiff,
    methods: TiffMethod,
    is_default_tiff: bool,
    error_callback: GtErrorCallback,
    user_data: *mut c_void,
) -> *mut Gtiff {
    let mut abi = init_abi_gtiff(tif, methods);
    abi.gt_error_callback = error_callback;
    abi.gt_user_data = user_data;
    if !tif.is_null() {
        abi.gt_flags |= GtiffFlags::FileOpen as c_int;
    }

    let gtif_addr = Arc::new(AtomicUsize::new((&raw mut abi) as usize));
    let cb = make_error_callback(error_callback, Arc::clone(&gtif_addr));
    let host = Box::new(CMethodsHost::new(tif, methods, is_default_tiff));
    let Ok(inner) = GeoTiff::from_boxed(host, cb) else {
        return core::ptr::null_mut();
    };
    let mut state = Box::new(GtiffCState {
        abi,
        inner,
        hot: [HotKeySlot::EMPTY; 16],
        hot_dirty_mask: 0,
    });
    sync_abi_state(&mut state);
    let raw_ptr = Box::into_raw(state);
    gtif_addr.store(raw_ptr as usize, Ordering::Release);
    raw_ptr.cast::<Gtiff>()
}

/// Borrows `&mut GtiffCState` from a raw C `GTIF *` (returns `None` when null).
///
/// # Safety
/// Caller must ensure `gtif` is either null or a live pointer returned by `GTIFNew*`.
// SAFETY: Null-checked conversion from raw `*mut Gtiff` to `&mut GtiffCState`; caller upholds provenance/exclusivity.
pub(crate) unsafe fn gtif_state_mut<'a>(gtif: *mut Gtiff) -> Option<&'a mut GtiffCState> {
    if gtif.is_null() {
        None
    } else {
        // SAFETY: `GtiffCState` has `#[repr(C)]` with `abi: Gtiff` at offset 0.
        Some(unsafe { &mut *gtif.cast::<GtiffCState>() })
    }
}

/// Allocates a `GTIF *` handle using default TIFF tag methods (`GTIFNew`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFNew(tif: *mut c_void) -> *mut Gtiff {
    GTIFNewEx(tif, None, core::ptr::null_mut())
}

/// Allocates a `GTIF *` handle with custom diagnostic callback and user data (`GTIFNewEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFNewEx(
    tif: *mut c_void,
    error_callback: GtErrorCallback,
    user_data: *mut c_void,
) -> *mut Gtiff {
    catch_ffi(core::ptr::null_mut(), || {
        crate::core_bridge::ensure_external_tiff_fields(tif.cast::<Tiff>());
        new_gtiff_impl(
            tif.cast::<Tiff>(),
            crate::core_bridge::default_tiff_methods(),
            true,
            error_callback,
            user_data,
        )
    })
}

/// Allocates a `GTIF *` handle backed by an `ST_TIFF *` store (`GTIFNewSimpleTags`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFNewSimpleTags(tif: *mut c_void) -> *mut Gtiff {
    catch_ffi(core::ptr::null_mut(), || {
        let mut methods = TiffMethod::default();
        GTIFSetSimpleTagsMethods(&raw mut methods);
        new_gtiff_impl(
            tif.cast::<Tiff>(),
            methods,
            false,
            None,
            core::ptr::null_mut(),
        )
    })
}

/// Allocates a `GTIF *` handle using explicit `TIFFMethod` callbacks (`GTIFNewWithMethods`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFNewWithMethods(tif: *mut c_void, methods: *mut TiffMethod) -> *mut Gtiff {
    GTIFNewWithMethodsEx(tif, methods, None, core::ptr::null_mut())
}

/// Allocates a `GTIF *` handle with custom `TIFFMethod`, error callback, and user data (`GTIFNewWithMethodsEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFNewWithMethodsEx(
    tif: *mut c_void,
    methods: *mut TiffMethod,
    error_callback: GtErrorCallback,
    user_data: *mut c_void,
) -> *mut Gtiff {
    catch_ffi(core::ptr::null_mut(), || {
        let (m, is_default) = if methods.is_null() {
            (crate::core_bridge::default_tiff_methods(), true)
        } else {
            // SAFETY: `methods` is non-null caller-supplied `TIFFMethod *`.
            (unsafe { *methods }, false)
        };
        if is_default {
            crate::core_bridge::ensure_external_tiff_fields(tif.cast::<Tiff>());
        }
        new_gtiff_impl(tif.cast::<Tiff>(), m, is_default, error_callback, user_data)
    })
}

/// Releases a `GTIF *` handle and any owned `PJ_CONTEXT *` (`GTIFFree`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFFree(gtif: *mut Gtiff) {
    catch_ffi((), || {
        if gtif.is_null() {
            return;
        }
        // SAFETY: `gtif` was returned from `new_gtiff_impl`.
        let state = unsafe { Box::from_raw(gtif.cast::<GtiffCState>()) };
        if state.abi.own_pj_context != 0 {
            release_owned_proj_context(state.abi.pj_context);
        }
    });
}

/// Flushes modified `GeoKeys` into the underlying TIFF tags (`GTIFWriteKeys`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFWriteKeys(gtif: *mut Gtiff) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        flush_hot_scalars(state);
        if state.inner.write_keys().is_ok() {
            state.abi.gt_flags &= !(GtiffFlags::FileModified as c_int);
            sync_abi_state(state);
            1
        } else {
            0
        }
    })
}

/// Reports `GeoKey` directory version numbers and key count (`GTIFDirectoryInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFDirectoryInfo(gtif: *mut Gtiff, versions: *mut c_int, keycount: *mut c_int) {
    catch_ffi((), || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return;
        };
        let ([ver, maj, min], count) = state.inner.directory_info();
        if !versions.is_null() {
            // SAFETY: C API contract guarantees `versions` points to `int[3]`.
            unsafe {
                versions.write(c_int::from(ver));
                versions.add(1).write(c_int::from(maj));
                versions.add(2).write(c_int::from(min));
            }
        }
        if !keycount.is_null() {
            // SAFETY: Caller provided valid `int *keycount`.
            unsafe { keycount.write(c_int::try_from(count).unwrap_or(c_int::MAX)) };
        }
    });
}

/// Returns the `user_data` pointer passed to `GTIFNewEx` / `GTIFNewWithMethodsEx` (`GTIFGetUserData`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetUserData(gtif: *mut Gtiff) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        if gtif.is_null() {
            core::ptr::null_mut()
        } else {
            // SAFETY: Caller passes a valid `GTIF *` header (even while `GeoTiff::from_boxed` runs).
            unsafe { (*gtif).gt_user_data }
        }
    })
}

/// Sets the `GeoKey` directory version triplet (`1, 1, 0` or `1, 1, 1`) (`GTIFSetVersionNumbers`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFSetVersionNumbers(
    gtif: *mut Gtiff,
    version: PinfoT,
    key_revision: PinfoT,
    minor_revision: PinfoT,
) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        if state
            .inner
            .set_version_numbers(version, key_revision, minor_revision)
            .is_ok()
        {
            state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
            sync_abi_state(state);
            1
        } else {
            0
        }
    })
}

/// Queries a key's element count, single-element byte width, and tag type (`GTIFKeyInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyInfo(
    gtif: *mut Gtiff,
    key: c_uint,
    size: *mut c_int,
    tag_type: *mut TagTypeRaw,
) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        let Ok(key_u16) = u16::try_from(key) else {
            return 0;
        };
        let Some(KeysKeyInfo {
            count,
            element_size,
            tag_type: key_tt,
        }) = state.inner.key_info(key_u16)
        else {
            return 0;
        };
        if !size.is_null() {
            // SAFETY: Caller provided valid `int *size`.
            unsafe { size.write(c_int::try_from(element_size).unwrap_or(c_int::MAX)) };
        }
        if !tag_type.is_null() {
            // SAFETY: Caller provided valid `tagtype_t *type`.
            unsafe { tag_type.write(TagTypeRaw::from_type(keys_tag_type_to_abi(key_tt))) };
        }
        c_int::try_from(count).unwrap_or(c_int::MAX)
    })
}

/// Reads an arbitrary `GeoKey` value into caller storage (`GTIFKeyGet`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyGet(
    gtif: *mut Gtiff,
    key: c_uint,
    val: *mut c_void,
    index: c_int,
    count: c_int,
) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        let Ok(key_u16) = u16::try_from(key) else {
            return 0;
        };
        let Some(info) = state.inner.key_info(key_u16) else {
            return 0;
        };
        match info.tag_type {
            KeysTagType::Short => GTIFKeyGetSHORT(gtif, key, val.cast::<u16>(), index, count),
            KeysTagType::Double => GTIFKeyGetDOUBLE(gtif, key, val.cast::<f64>(), index, count),
            KeysTagType::Ascii => {
                if val.is_null() || index < 0 || count < 0 {
                    return 0;
                }
                let Ok(bytes) = state.inner.key_get_ascii_slice(key_u16) else {
                    return 0;
                };
                let start = usize::try_from(index).unwrap_or(bytes.len());
                if start >= bytes.len() && !(bytes.is_empty() && start == 0) {
                    return 0;
                }
                let avail = &bytes[start..];
                let max_len = if count == 0 {
                    avail.len() + 1
                } else {
                    usize::try_from(count).unwrap_or(0)
                };
                let copy_len = avail.len().min(max_len - 1);
                // SAFETY: `val` is writable for at least `max_len` bytes.
                unsafe {
                    if copy_len > 0 {
                        core::ptr::copy_nonoverlapping(avail.as_ptr(), val.cast::<u8>(), copy_len);
                    }
                    val.cast::<u8>().add(copy_len).write(0);
                }
                c_int::try_from(copy_len + 1).unwrap_or(c_int::MAX)
            }
            _ => 0,
        }
    })
}

/// Reads an ASCII `GeoKey` string into `sz_str[..max_len]` (`GTIFKeyGetASCII`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyGetASCII(
    gtif: *mut Gtiff,
    key: c_uint,
    sz_str: *mut c_char,
    max_len: c_int,
) -> c_int {
    catch_ffi(0, || {
        if sz_str.is_null() || max_len <= 0 {
            return 0;
        }
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        let Ok(key_u16) = u16::try_from(key) else {
            return 0;
        };
        let buf_len = usize::try_from(max_len).unwrap_or(0);
        // SAFETY: `sz_str` is writable for `buf_len` bytes.
        let slice = unsafe { core::slice::from_raw_parts_mut(sz_str.cast::<u8>(), buf_len) };
        state
            .inner
            .key_get_ascii_c_buf(key_u16, slice)
            .map_or(0, |n| c_int::try_from(n).unwrap_or(c_int::MAX))
    })
}

#[inline]
fn cache_scalar_read(state: &mut GtiffCState, key: u16, kind: u8, val_bits: u64) {
    let idx = hot_slot_idx(key);
    state.hot[idx] = HotKeySlot {
        key,
        kind,
        dirty: false,
        val_bits,
    };
}

trait ScalarBits: Copy {
    const KIND: u8;
    fn into_bits(self) -> u64;
    fn from_bits(bits: u64) -> Self;
}

impl ScalarBits for u16 {
    const KIND: u8 = 1;
    #[inline]
    fn into_bits(self) -> u64 {
        u64::from(self)
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_bits(bits: u64) -> Self {
        bits as Self
    }
}

impl ScalarBits for f64 {
    const KIND: u8 = 2;
    #[inline]
    fn into_bits(self) -> u64 {
        self.to_bits()
    }
    #[inline]
    fn from_bits(bits: u64) -> Self {
        Self::from_bits(bits)
    }
}

#[inline]
fn key_get_typed<T: ScalarBits>(
    gtif: *mut Gtiff,
    key: c_uint,
    val: *mut T,
    index: c_int,
    count: c_int,
    fetch: impl for<'a> FnOnce(
        &'a mut GeoTiff<'static>,
        u16,
        usize,
        usize,
    ) -> Result<&'a [T], GeoTiffError>,
) -> c_int {
    if val.is_null() || index < 0 || count < 0 {
        return 0;
    }
    // SAFETY: Caller passed `GTIF *`.
    let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
        return 0;
    };
    let Ok(key_u16) = u16::try_from(key) else {
        return 0;
    };
    let hot_idx = hot_slot_idx(key_u16);
    if index == 0 && count <= 1 {
        let slot = state.hot[hot_idx];
        if slot.kind == T::KIND && slot.key == key_u16 {
            // SAFETY: `val` holds 1 writable `T`; unaligned write avoids alignment UB and `memcpy` calls.
            unsafe { val.write_unaligned(T::from_bits(slot.val_bits)) };
            return 1;
        }
    }
    if state.hot[hot_idx].dirty {
        state.hot_dirty_mask &= !(1_u16 << hot_idx);
        flush_one_slot(&mut state.hot[hot_idx], &mut state.inner);
    }
    let idx = usize::try_from(index).unwrap_or(0);
    let want = if count == 0 {
        let Some(info) = state.inner.key_info(key_u16) else {
            return 0;
        };
        info.count.saturating_sub(idx)
    } else {
        usize::try_from(count).unwrap_or(0)
    };
    if want == 0 {
        return 0;
    }
    let Ok(vals) = fetch(&mut state.inner, key_u16, idx, want) else {
        return 0;
    };
    if vals.len() == 1 {
        let v0 = vals[0];
        // SAFETY: `val` holds 1 writable `T`; unaligned write avoids alignment UB and `memcpy` calls.
        unsafe { val.write_unaligned(v0) };
        if idx == 0 && state.inner.key_info(key_u16).is_some_and(|i| i.count == 1) {
            cache_scalar_read(state, key_u16, T::KIND, v0.into_bits());
        }
        return 1;
    }
    let byte_len = core::mem::size_of_val(vals);
    // SAFETY: `val` holds space for at least `byte_len` bytes; bytewise copy avoids alignment UB.
    unsafe {
        core::ptr::copy_nonoverlapping(vals.as_ptr().cast::<u8>(), val.cast::<u8>(), byte_len);
    }
    c_int::try_from(vals.len()).unwrap_or(c_int::MAX)
}

/// Reads unsigned short `GeoKey` values into `val` (`GTIFKeyGetSHORT`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyGetSHORT(
    gtif: *mut Gtiff,
    key: c_uint,
    val: *mut u16,
    index: c_int,
    count: c_int,
) -> c_int {
    catch_ffi(0, || {
        key_get_typed(gtif, key, val, index, count, |g, k, i, w| {
            g.key_get_short_slice(k, i, w)
        })
    })
}

/// Reads double `GeoKey` values into `val` (`GTIFKeyGetDOUBLE`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyGetDOUBLE(
    gtif: *mut Gtiff,
    key: c_uint,
    val: *mut f64,
    index: c_int,
    count: c_int,
) -> c_int {
    catch_ffi(0, || {
        key_get_typed(gtif, key, val, index, count, |g, k, i, w| {
            g.key_get_double_slice(k, i, w)
        })
    })
}

/// Copies `n` potentially unaligned `T` elements from `ptr` and passes the aligned slice to `apply`.
///
/// # Safety
/// Caller guarantees `ptr` is non-null and points to `n * size_of::<T>()` readable bytes.
unsafe fn with_unaligned_slice<T: Copy>(
    ptr: *const c_void,
    n: usize,
    apply: impl FnOnce(&[T]) -> Result<(), GeoTiffError>,
) -> Result<(), GeoTiffError> {
    let mut stack = [core::mem::MaybeUninit::<T>::uninit(); 16];
    let byte_len = n * core::mem::size_of::<T>();
    if n <= stack.len() {
        // SAFETY: `ptr` holds `byte_len` readable bytes; bytewise copy avoids alignment UB.
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.cast::<u8>(),
                stack.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
        // SAFETY: First `n` slots were initialized by `copy_nonoverlapping`.
        return apply(unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<T>(), n) });
    }
    let mut vec = Vec::<T>::with_capacity(n);
    // SAFETY: `ptr` holds `byte_len` readable bytes and `vec` has capacity `n`.
    unsafe {
        core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), vec.as_mut_ptr().cast::<u8>(), byte_len);
        vec.set_len(n);
    }
    apply(&vec)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn set_scalar_cached(
    state: &mut GtiffCState,
    key_u16: u16,
    kind: u8,
    val_bits: u64,
) -> Result<(), GeoTiffError> {
    let idx = hot_slot_idx(key_u16);
    let slot = &mut state.hot[idx];
    if slot.kind == kind && slot.key == key_u16 {
        slot.val_bits = val_bits;
        slot.dirty = true;
        state.hot_dirty_mask |= 1_u16 << idx;
        return Ok(());
    }
    if slot.dirty {
        state.hot_dirty_mask &= !(1_u16 << idx);
        flush_one_slot(slot, &mut state.inner);
    }
    let res = if kind == 1 {
        state.inner.key_set_short(key_u16, val_bits as u16)
    } else {
        state
            .inner
            .key_set_double(key_u16, f64::from_bits(val_bits))
    };
    if res.is_ok() {
        state.hot[idx] = HotKeySlot {
            key: key_u16,
            kind,
            dirty: false,
            val_bits,
        };
        sync_abi_state(state);
    }
    res
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
struct KeySetArgs<'a> {
    int_arg: usize,
    dbl_arg: f64,
    _marker: core::marker::PhantomData<&'a ()>,
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
impl KeySetArgs<'_> {
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    unsafe fn next_i32(&mut self) -> c_int {
        (self.int_arg as u32).cast_signed()
    }

    #[inline]
    unsafe fn next_f64(&mut self) -> f64 {
        self.dbl_arg
    }

    #[inline]
    unsafe fn next_ptr(&mut self) -> *const c_void {
        self.int_arg as *const c_void
    }
}

#[cfg(not(all(target_arch = "x86_64", not(windows))))]
type KeySetArgs<'a> = &'a mut KeySetVaList;

#[inline]
fn gtif_key_set_impl(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
    mut args: KeySetArgs<'_>,
) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        let Ok(key_u16) = u16::try_from(key_id) else {
            return 0;
        };
        if tag_type == TagType::Short as c_uint && count == 1 {
            // SAFETY: Caller passed promoted `c_int` for scalar `TYPE_SHORT`.
            let raw = unsafe { args.next_i32() };
            let v = u64::from(raw.cast_unsigned() & 0xffff);
            return if set_scalar_cached(state, key_u16, 1, v).is_ok() {
                state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
                1
            } else {
                0
            };
        }
        if tag_type == TagType::Double as c_uint && count == 1 {
            // SAFETY: Caller passed `f64` for scalar `TYPE_DOUBLE`.
            let v = unsafe { args.next_f64() }.to_bits();
            return if set_scalar_cached(state, key_u16, 2, v).is_ok() {
                state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
                1
            } else {
                0
            };
        }
        let idx = hot_slot_idx(key_u16);
        if state.hot[idx].dirty {
            state.hot_dirty_mask &= !(1_u16 << idx);
            flush_one_slot(&mut state.hot[idx], &mut state.inner);
        }
        if state.hot[idx].key == key_u16 {
            state.hot[idx] = HotKeySlot::EMPTY;
        }
        if tag_type == TagType::Unknown as c_uint {
            state.inner.key_remove(key_u16);
            state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
            sync_abi_state(state);
            return 0;
        }
        if count < 0 {
            return 0;
        }
        let max_vals = c_int::try_from(MAX_VALUES).unwrap_or(1000);
        let res = match TagType::from_raw(tag_type) {
            Ok(TagType::Short) => {
                if count == 0 {
                    return 1;
                }
                if count > max_vals {
                    return 0;
                }
                // SAFETY: Caller passed `const unsigned short *` for `count > 1`.
                let ptr = unsafe { args.next_ptr() };
                if ptr.is_null() {
                    return 0;
                }
                let n = usize::try_from(count).unwrap_or(0);
                // SAFETY: Caller guarantees `ptr` points to `n` readable `u16` elements.
                unsafe {
                    with_unaligned_slice::<u16>(ptr, n, |s| state.inner.key_set_shorts(key_u16, s))
                }
            }
            Ok(TagType::Double) => {
                if count == 0 {
                    return 1;
                }
                if count > max_vals {
                    return 0;
                }
                // SAFETY: Caller passed `const double *` for `count > 1`.
                let ptr = unsafe { args.next_ptr() };
                if ptr.is_null() {
                    return 0;
                }
                let n = usize::try_from(count).unwrap_or(0);
                // SAFETY: Caller guarantees `ptr` points to `n` readable `f64` elements.
                unsafe {
                    with_unaligned_slice::<f64>(ptr, n, |s| state.inner.key_set_doubles(key_u16, s))
                }
            }
            Ok(TagType::Ascii) => {
                // SAFETY: Caller passed NUL-terminated `const char *` for `TYPE_ASCII` (count ignored).
                let ptr = unsafe { args.next_ptr() }.cast::<c_char>();
                let Some(raw) = cstr_bytes(ptr) else {
                    return 0;
                };
                let text = String::from_utf8_lossy(raw);
                state.inner.key_set_ascii(key_u16, &text)
            }
            _ => return 0,
        };
        if res.is_ok() {
            state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
            sync_abi_state(state);
            1
        } else {
            0
        }
    })
}

/// Fast `SysV` `x86_64` tail-call dispatcher invoked directly from `GTIFKeySet`.
#[cfg(all(target_arch = "x86_64", not(windows)))]
pub(crate) extern "C" fn gtif_key_set_fast(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
    int_arg: usize,
    dbl_arg: f64,
) -> c_int {
    gtif_key_set_impl(
        gtif,
        key_id,
        tag_type,
        count,
        KeySetArgs {
            int_arg,
            dbl_arg,
            _marker: core::marker::PhantomData,
        },
    )
}

/// Internal dispatcher invoked by the naked `GTIFKeySet` trampoline on Win64/AArch64.
#[cfg(not(all(target_arch = "x86_64", not(windows))))]
pub(crate) extern "C" fn gtif_key_set_dispatch(
    gtif: *mut Gtiff,
    key_id: c_uint,
    tag_type: c_uint,
    count: c_int,
    va: &mut KeySetVaList,
) -> c_int {
    gtif_key_set_impl(gtif, key_id, tag_type, count, va)
}

fn collect_metadata(state: &mut GtiffCState) -> GeoTiffMetadata {
    flush_hot_scalars(state);
    let ([ver, maj, min], _) = state.inner.directory_info();
    let version = GeoTiffVersion::new(ver, maj, min);
    let mut keys = Vec::new();
    for (k, v) in state.inner.keys() {
        let dict_val = match v {
            GeoKeyValue::Short(s) => DictGeoKeyValue::Short(s.clone()),
            GeoKeyValue::Double(d) => DictGeoKeyValue::Double(d.clone()),
            GeoKeyValue::Ascii(a) => {
                let end = a.iter().position(|&b| b == 0).unwrap_or(a.len());
                DictGeoKeyValue::Ascii(String::from_utf8_lossy(&a[..end]).into_owned())
            }
        };
        keys.push(DictGeoKeyEntry {
            key: k,
            value: dict_val,
        });
    }
    let host = state.inner.host_mut();
    let tiepoints = match host.get_tag(TIFFTAG_GEOTIEPOINTS) {
        Ok(Some(KeysTagData::Double(v))) if !v.is_empty() => Some(v),
        _ => None,
    };
    let pixel_scale = match host.get_tag(TIFFTAG_GEOPIXELSCALE) {
        Ok(Some(KeysTagData::Double(v))) if !v.is_empty() => Some(v),
        _ => None,
    };
    let transformation = match host.get_tag(TIFFTAG_GEOTRANSMATRIX) {
        Ok(Some(KeysTagData::Double(v))) if !v.is_empty() => Some(v),
        _ => None,
    };
    GeoTiffMetadata {
        version,
        tiepoints,
        pixel_scale,
        transformation,
        keys,
    }
}

/// Prints `GeoTIFF` directory metadata using `print` callback or `FILE *aux` (`GTIFPrint`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFPrint(gtif: *mut Gtiff, print: GtifPrintMethod, aux: *mut c_void) {
    catch_ffi((), || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return;
        };
        let meta = collect_metadata(state);
        let ctx_ptr = state.abi.pj_context.cast::<c_void>();
        let formatted = with_proj_context(ctx_ptr, |ctx| {
            let resolver = ProjEpsgResolver(ctx);
            gtif_print_with_resolver(&meta, Some(&resolver))
        });
        if let Some(cb) = print {
            // SAFETY: Invoking via `"C-unwind"` prevents `--release` `nounwind` elision so `catch_ffi` catches unwinding callbacks.
            let cb_unwind = unsafe {
                core::mem::transmute::<
                    unsafe extern "C" fn(*mut c_char, *mut c_void) -> c_int,
                    unsafe extern "C-unwind" fn(*mut c_char, *mut c_void) -> c_int,
                >(cb)
            };
            for line in formatted.split_inclusive('\n') {
                let mut buf = line.as_bytes().to_vec();
                buf.push(0);
                // SAFETY: `buf` is mutable and NUL-terminated for `GTIFPrintMethod`.
                let _ = unsafe { cb_unwind(buf.as_mut_ptr().cast::<c_char>(), aux) };
            }
        } else {
            let _ = write_c_stream(aux.cast::<CFile>(), formatted.as_bytes());
        }
    });
}

/// Imports `GeoTIFF` metadata from `listgeo` text via `scan` callback or `FILE *aux` (`GTIFImport`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFImport(gtif: *mut Gtiff, scan: GtifReadMethod, aux: *mut c_void) -> c_int {
    catch_ffi(0, || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        flush_hot_scalars(state);
        invalidate_hot_scalars(state);
        let mut input = String::new();
        if let Some(cb) = scan {
            // SAFETY: Invoking via `"C-unwind"` preserves `catch_ffi` panic containment under `--release`.
            let cb_unwind = unsafe {
                core::mem::transmute::<
                    unsafe extern "C" fn(*mut c_char, *mut c_void) -> c_int,
                    unsafe extern "C-unwind" fn(*mut c_char, *mut c_void) -> c_int,
                >(cb)
            };
            let mut line_buf = [0_u8; 1024];
            loop {
                line_buf[0] = 0;
                // SAFETY: `line_buf` holds 1024 writable bytes matching `DefaultRead` `MAX_LINE`.
                let ok = unsafe { cb_unwind(line_buf.as_mut_ptr().cast::<c_char>(), aux) };
                if ok == 0 {
                    break;
                }
                let end = line_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(line_buf.len());
                input.push_str(&String::from_utf8_lossy(&line_buf[..end]));
                if !input.ends_with('\n') {
                    input.push('\n');
                }
            }
        } else if !aux.is_null() {
            let fp = aux.cast::<CFile>();
            while let Some(raw) = read_c_line_raw(fp) {
                input.push_str(&String::from_utf8_lossy(&raw));
                if !input.ends_with('\n') {
                    input.push('\n');
                }
            }
        } else {
            let stdin = std::io::stdin();
            let mut line = String::new();
            let mut lock = stdin.lock();
            while lock.read_line(&mut line).unwrap_or(0) > 0 {
                input.push_str(&line);
                line.clear();
            }
        }

        let Ok(meta) = gtif_import(&input) else {
            return 0;
        };
        let _ = state.inner.set_version_numbers(
            meta.version.version,
            meta.version.key_revision,
            meta.version.minor_revision,
        );
        for entry in meta.keys {
            let val = match entry.value {
                DictGeoKeyValue::Short(v) => GeoKeyValue::Short(v),
                DictGeoKeyValue::Double(v) => GeoKeyValue::Double(v),
                DictGeoKeyValue::Ascii(s) => GeoKeyValue::Ascii(s.into_bytes()),
                DictGeoKeyValue::Other { .. } => continue,
            };
            if state.inner.key_set(entry.key, val).is_err() {
                sync_abi_state(state);
                return 0;
            }
        }
        {
            let host = state.inner.host_mut();
            if let Some(tp) = meta.tiepoints {
                let _ = host.set_tag(TIFFTAG_GEOTIEPOINTS, KeysTagData::Double(tp));
            }
            if let Some(ps) = meta.pixel_scale {
                let _ = host.set_tag(TIFFTAG_GEOPIXELSCALE, KeysTagData::Double(ps));
            }
            if let Some(tr) = meta.transformation {
                let _ = host.set_tag(TIFFTAG_GEOTRANSMATRIX, KeysTagData::Double(tr));
            }
        }
        state.abi.gt_flags |= GtiffFlags::FileModified as c_int;
        sync_abi_state(state);
        1
    })
}

/// Returns the symbolic name of a `GeoKey` (`GTIFKeyName`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyName(key: c_uint) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        let Ok(k) = u16::try_from(key) else {
            return cow_name_to_c_ptr(Cow::Owned(format!("Unknown-{key}")), None);
        };
        cow_name_to_c_ptr(key_name(k), None)
    })
}

/// Returns the version-aware symbolic name of a `GeoKey` (`GTIFKeyNameEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyNameEx(gtif: *mut Gtiff, key: c_uint) -> *const c_char {
    catch_ffi(core::ptr::null(), || {
        let version = // SAFETY: Caller passed `GTIF *`.
            unsafe { gtif_state_mut(gtif) }.map_or_else(
                || GeoTiffVersion::new(1, 1, 0),
                |s| GeoTiffVersion::new(s.abi.gt_version, s.abi.gt_rev_major, s.abi.gt_rev_minor),
            );
        let cow = match u16::try_from(key) {
            Ok(k) => key_name_ex(version, k),
            Err(_) => Cow::Owned(format!("Unknown-{key}")),
        };
        cow_name_to_c_ptr(cow, None).cast_const()
    })
}

/// Returns the symbolic name of a `GeoKey` numeric value (`GTIFValueName`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFValueName(key: c_uint, value: c_int) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        let Ok(k) = u16::try_from(key) else {
            return cow_name_to_c_ptr(Cow::Owned(format!("Unknown-{value}")), None);
        };
        cow_name_to_c_ptr(value_name(k, value), None)
    })
}

/// Returns the version- and EPSG-aware symbolic name of a `GeoKey` numeric value (`GTIFValueNameEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFValueNameEx(gtif: *mut Gtiff, key: c_uint, value: c_int) -> *const c_char {
    catch_ffi(core::ptr::null(), || {
        // SAFETY: Caller passed `GTIF *`.
        let state = unsafe { gtif_state_mut(gtif) };
        let version = state.as_deref().map_or_else(
            || GeoTiffVersion::new(1, 1, 0),
            |s| GeoTiffVersion::new(s.abi.gt_version, s.abi.gt_rev_major, s.abi.gt_rev_minor),
        );
        let ctx_ptr = state
            .as_deref()
            .map_or(core::ptr::null_mut(), |s| s.abi.pj_context.cast::<c_void>());
        let cow = with_proj_context(ctx_ptr, |ctx| {
            let resolver = ProjEpsgResolver(ctx);
            match u16::try_from(key) {
                Ok(k) => value_name_ex(version, k, value, Some(&resolver)),
                Err(_) => Cow::Owned(format!("Unknown-{value}")),
            }
        });
        cow_name_to_c_ptr(cow, state).cast_const()
    })
}

/// Returns the symbolic name of a `GeoTIFF` `tagtype_t` (`GTIFTypeName`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFTypeName(tag_type: c_uint) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        let tt = i32::try_from(tag_type).unwrap_or(-1);
        cow_name_to_c_ptr(type_name(tt), None)
    })
}

/// Returns the symbolic name of a `GeoTIFF` TIFF tag (`GTIFTagName`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFTagName(tag: c_int) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        cow_name_to_c_ptr(tag_name(tag), None)
    })
}

/// Parses a `GeoKey` symbolic name into its numeric code (`GTIFKeyCode`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFKeyCode(key: *const c_char) -> c_int {
    catch_ffi(-1, || {
        let Some(name) = cstr_to_string_lossy(key) else {
            return -1;
        };
        key_code(&name)
    })
}

/// Parses a `GeoKey` value symbolic name into its numeric code (`GTIFValueCode`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFValueCode(key: c_uint, value: *const c_char) -> c_int {
    catch_ffi(-1, || {
        let Ok(k) = u16::try_from(key) else {
            return -1;
        };
        let Some(name) = cstr_to_string_lossy(value) else {
            return -1;
        };
        value_code(k, &name)
    })
}

/// Parses a `tagtype_t` symbolic name into its numeric code (`GTIFTypeCode`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFTypeCode(tag_type: *const c_char) -> c_int {
    catch_ffi(-1, || {
        let Some(name) = cstr_to_string_lossy(tag_type) else {
            return -1;
        };
        type_code(&name)
    })
}

/// Parses a `GeoTIFF` TIFF tag symbolic name into its numeric tag ID (`GTIFTagCode`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFTagCode(tag: *const c_char) -> c_int {
    catch_ffi(-1, || {
        let Some(name) = cstr_to_string_lossy(tag) else {
            return -1;
        };
        tag_code(&name)
    })
}

/// Transforms raster `(x, y)` coordinates in-place to PCS coordinates (`GTIFImageToPCS`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFImageToPCS(gtif: *mut Gtiff, x: *mut f64, y: *mut f64) -> c_int {
    catch_ffi(0, || {
        if x.is_null() || y.is_null() {
            return 0;
        }
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        // SAFETY: `x` and `y` point to valid caller `double` slots.
        let (in_x, in_y) = unsafe { (x.read(), y.read()) };
        let Ok((out_x, out_y)) = image_to_pcs(state.inner.host_mut(), in_x, in_y) else {
            return 0;
        };
        // SAFETY: `x` and `y` point to valid writable caller `double` slots.
        unsafe {
            x.write(out_x);
            y.write(out_y);
        }
        1
    })
}

/// Transforms PCS `(x, y)` coordinates in-place to raster coordinates (`GTIFPCSToImage`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFPCSToImage(gtif: *mut Gtiff, x: *mut f64, y: *mut f64) -> c_int {
    catch_ffi(0, || {
        if x.is_null() || y.is_null() {
            return 0;
        }
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        // SAFETY: `x` and `y` point to valid caller `double` slots.
        let (in_x, in_y) = unsafe { (x.read(), y.read()) };
        let Ok((out_x, out_y)) = pcs_to_image(state.inner.host_mut(), in_x, in_y) else {
            return 0;
        };
        // SAFETY: `x` and `y` point to valid writable caller `double` slots.
        unsafe {
            x.write(out_x);
            y.write(out_y);
        }
        1
    })
}

#[cfg(test)]
mod tests {
    use super::copy_to_c_buf;

    #[test]
    fn copy_to_c_buf_sanitizes_interior_nul() {
        let mut buf = [0_u8; 8];
        let _ = copy_to_c_buf("k\0v", &mut buf);
        assert_eq!(&buf[..4], b"k?v\0");
    }
}
