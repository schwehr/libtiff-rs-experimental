// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `geo_simpletags.h` C ABI implementation (`ST_Create`, `ST_Destroy`, `ST_SetKey`,
//! `ST_GetKey`, `ST_TagType`, and `GTIFSetSimpleTagsMethods`).

use core::ffi::{c_char, c_int, c_void};
use core::mem::size_of;

use crate::abi_types::{
    GtGetFunction, PinfoT, STT_ASCII, STT_DOUBLE, STT_SHORT, StKey, StTiff, TagType, TagTypeRaw,
    Tiff, TiffMethod,
};
use crate::catch_ffi;
use crate::core_bridge::{GeoTiffError, KeysTagType, copy_unaligned_doubles};
use crate::ffi_externs::{
    alloc_c_raw_plus_nul, alloc_c_unaligned_bytes, alloc_c_zeroed, c_free, c_realloc, cstr_bytes,
};

#[repr(C)]
struct SimpleTagsCState {
    abi: StTiff,
}

impl SimpleTagsCState {
    const fn new() -> Self {
        Self {
            abi: StTiff::new_empty(),
        }
    }

    fn key_slice(&self) -> &[StKey] {
        if self.abi.key_list.is_null() || self.abi.key_count <= 0 {
            return &[];
        }
        let n = usize::try_from(self.abi.key_count).unwrap_or(0);
        // SAFETY: `key_list` points to `key_count` initialized `StKey` structs.
        unsafe { core::slice::from_raw_parts(self.abi.key_list, n) }
    }

    fn key_slice_mut(&mut self) -> &mut [StKey] {
        if self.abi.key_list.is_null() || self.abi.key_count <= 0 {
            return &mut [];
        }
        let n = usize::try_from(self.abi.key_count).unwrap_or(0);
        // SAFETY: `key_list` points to `key_count` initialized `StKey` structs owned exclusively here.
        unsafe { core::slice::from_raw_parts_mut(self.abi.key_list, n) }
    }
}

unsafe extern "C" fn simple_tags_get(
    tif: *mut Tiff,
    tag: PinfoT,
    count: *mut c_int,
    value: *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        if tif.is_null() || count.is_null() || value.is_null() {
            return 0;
        }
        let mut cnt: c_int = 0;
        let mut st_type: c_int = 0;
        let mut raw_ptr: *mut c_void = core::ptr::null_mut();
        if ST_GetKey(
            tif.cast::<StTiff>(),
            c_int::from(tag),
            &raw mut cnt,
            &raw mut st_type,
            &raw mut raw_ptr,
        ) == 0
            || raw_ptr.is_null()
            || cnt < 0
        {
            return 0;
        }
        let n = usize::try_from(cnt).unwrap_or(0);
        let copy_ptr = match st_type {
            STT_SHORT | STT_DOUBLE => {
                let elem_size = if st_type == STT_SHORT {
                    size_of::<u16>()
                } else {
                    size_of::<f64>()
                };
                n.checked_mul(elem_size)
                    .map_or(core::ptr::null_mut(), |bytes| {
                        // SAFETY: `raw_ptr` points to `bytes` readable bytes inside `ST_TIFF`.
                        unsafe { alloc_c_unaligned_bytes(raw_ptr.cast::<u8>(), bytes) }
                    })
            }
            STT_ASCII => {
                // SAFETY: `raw_ptr` points to `n` readable ASCII bytes inside `ST_TIFF`.
                let slice = unsafe { core::slice::from_raw_parts(raw_ptr.cast::<u8>(), n) };
                alloc_c_raw_plus_nul(slice)
            }
            _ => return 0,
        };
        if copy_ptr.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees writable `int *count` and `void **value` slots.
        unsafe {
            count.write(cnt);
            value.cast::<*mut c_void>().write(copy_ptr);
        }
        1
    })
}

unsafe extern "C" fn simple_tags_set(
    tif: *mut Tiff,
    tag: PinfoT,
    count: c_int,
    value: *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        let st_type = ST_TagType(c_int::from(tag));
        if st_type <= 0 {
            return 0;
        }
        ST_SetKey(
            tif.cast::<StTiff>(),
            c_int::from(tag),
            count,
            st_type,
            value,
        )
    })
}

unsafe extern "C" fn simple_tags_type(_tif: *mut Tiff, tag: PinfoT) -> TagTypeRaw {
    catch_ffi(TagTypeRaw::from_type(TagType::Unknown), || {
        let tt = match ST_TagType(c_int::from(tag)) {
            STT_SHORT => TagType::Short,
            STT_DOUBLE => TagType::Double,
            STT_ASCII => TagType::Ascii,
            _ => TagType::Unknown,
        };
        TagTypeRaw::from_type(tt)
    })
}

/// Allocates a new `ST_TIFF *` in-memory `GeoTIFF` tag store (`ST_Create`).
#[unsafe(no_mangle)]
pub extern "C" fn ST_Create() -> *mut StTiff {
    catch_ffi(core::ptr::null_mut(), || {
        Box::into_raw(Box::new(SimpleTagsCState::new())).cast::<StTiff>()
    })
}

/// Frees an `ST_TIFF *` store and all internal `ST_KEY` tag buffers (`ST_Destroy`).
#[unsafe(no_mangle)]
pub extern "C" fn ST_Destroy(st: *mut StTiff) {
    catch_ffi((), || {
        if st.is_null() {
            return;
        }
        // SAFETY: `st` was allocated by `ST_Create` with `SimpleTagsCState { abi: StTiff, .. }`.
        let state = unsafe { Box::from_raw(st.cast::<SimpleTagsCState>()) };
        for entry in state.key_slice() {
            c_free(entry.data);
        }
        c_free(state.abi.key_list.cast::<c_void>());
    });
}

/// Inserts or replaces a tag in an `ST_TIFF *` store (`ST_SetKey`).
#[unsafe(no_mangle)]
pub extern "C" fn ST_SetKey(
    st: *mut StTiff,
    tag: c_int,
    mut count: c_int,
    st_type: c_int,
    data: *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        if st.is_null() || data.is_null() || tag <= 0 {
            return 0;
        }
        // SAFETY: `st` is non-null and points to a valid `SimpleTagsCState`.
        let state = unsafe { &mut *st.cast::<SimpleTagsCState>() };

        let cloned_buf = match st_type {
            STT_SHORT | STT_DOUBLE => {
                if count <= 0 {
                    return 0;
                }
                let elem_size = if st_type == STT_SHORT {
                    size_of::<u16>()
                } else {
                    size_of::<f64>()
                };
                usize::try_from(count)
                    .ok()
                    .and_then(|n| n.checked_mul(elem_size))
                    .map_or(core::ptr::null_mut(), |bytes| {
                        // SAFETY: `data` holds `bytes` readable bytes; bytewise copy avoids alignment UB.
                        unsafe { alloc_c_unaligned_bytes(data.cast::<u8>(), bytes) }
                    })
            }
            STT_ASCII => {
                if count <= 0 {
                    let bytes = cstr_bytes(data.cast::<c_char>()).unwrap_or(b"");
                    let Ok(c_len) = c_int::try_from(bytes.len() + 1) else {
                        return 0;
                    };
                    count = c_len;
                    alloc_c_raw_plus_nul(bytes)
                } else {
                    let n = usize::try_from(count).unwrap_or(0);
                    // SAFETY: `data` points to `n` readable bytes for `STT_ASCII`.
                    let slice = unsafe { core::slice::from_raw_parts(data.cast::<u8>(), n) };
                    alloc_c_raw_plus_nul(slice)
                }
            }
            _ => return 0,
        };
        if cloned_buf.is_null() {
            return 0;
        }

        if let Some(existing) = state.key_slice_mut().iter_mut().find(|k| k.tag == tag) {
            c_free(existing.data);
            existing.count = count;
            existing.tag_type = st_type;
            existing.data = cloned_buf;
            return 1;
        }

        let old_count = usize::try_from(state.abi.key_count.max(0)).unwrap_or(0);
        let new_list = old_count
            .checked_add(1)
            .and_then(|n| n.checked_mul(size_of::<StKey>()))
            .map_or(core::ptr::null_mut(), |new_bytes| {
                if state.abi.key_list.is_null() {
                    alloc_c_zeroed(new_bytes)
                } else {
                    c_realloc(state.abi.key_list.cast::<c_void>(), new_bytes)
                }
                .cast::<StKey>()
            });
        if new_list.is_null() {
            c_free(cloned_buf);
            return 0;
        }
        state.abi.key_list = new_list;
        // SAFETY: `new_list` has capacity for `old_count + 1` `StKey` structs.
        unsafe {
            new_list.add(old_count).write(StKey {
                tag,
                count,
                tag_type: st_type,
                data: cloned_buf,
            });
        }
        state.abi.key_count = c_int::try_from(old_count + 1).unwrap_or(c_int::MAX);
        1
    })
}

/// Retrieves a tag value pointer and metadata from an `ST_TIFF *` store (`ST_GetKey`).
#[unsafe(no_mangle)]
pub extern "C" fn ST_GetKey(
    st: *mut StTiff,
    tag: c_int,
    count: *mut c_int,
    st_type: *mut c_int,
    data_ptr: *mut *mut c_void,
) -> c_int {
    catch_ffi(0, || {
        if st.is_null() {
            return 0;
        }
        // SAFETY: `st` is non-null and points to a valid `SimpleTagsCState`.
        let state = unsafe { &*st.cast::<SimpleTagsCState>() };
        let Some(entry) = state.key_slice().iter().find(|k| k.tag == tag) else {
            return 0;
        };
        if !count.is_null() {
            // SAFETY: Caller passed a valid writable `int *count`.
            unsafe { count.write(entry.count) };
        }
        if !st_type.is_null() {
            // SAFETY: Caller passed a valid writable `int *st_type`.
            unsafe { st_type.write(entry.tag_type) };
        }
        if !data_ptr.is_null() {
            // SAFETY: Caller passed a valid writable `void **data_ptr`.
            unsafe { data_ptr.write(entry.data) };
        }
        1
    })
}

/// Returns the `STT_*` tag type constant for a known `GeoTIFF` TIFF tag (`ST_TagType`), or `-1` if unknown.
#[unsafe(no_mangle)]
pub extern "C" fn ST_TagType(tag: c_int) -> c_int {
    catch_ffi(-1, || match tag {
        34737 => STT_ASCII,
        34735 => STT_SHORT,
        33550 | 33922 | 34264 | 34736 => STT_DOUBLE,
        _ => -1,
    })
}

/// Populates `method` with callbacks reading and writing `ST_TIFF *` stores (`GTIFSetSimpleTagsMethods`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFSetSimpleTagsMethods(method: *mut TiffMethod) {
    catch_ffi((), || {
        if method.is_null() {
            return;
        }
        // SAFETY: `method` is a non-null writable `TIFFMethod *`.
        unsafe {
            *method = TiffMethod {
                get: Some(simple_tags_get),
                set: Some(simple_tags_set),
                tag_type: Some(simple_tags_type),
            };
        }
    });
}

/// Returns `true` when `get` points to the built-in `SimpleTags` reader (`simple_tags_get`).
#[inline]
pub(crate) fn is_simple_tags_get(get: GtGetFunction) -> bool {
    get.is_some_and(|f| {
        core::ptr::fn_addr_eq(
            f,
            simple_tags_get
                as unsafe extern "C" fn(*mut Tiff, PinfoT, *mut c_int, *mut c_void) -> c_int,
        )
    })
}

/// Zero-allocation reader copying up to `out.len()` `f64` elements from `ST_TIFF *`.
#[inline]
pub(crate) fn read_simple_tags_double_into(
    tif: *mut Tiff,
    tag: u16,
    out: &mut [f64],
) -> Result<Option<usize>, GeoTiffError> {
    if tif.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller passes a live `ST_TIFF *` (`SimpleTagsCState` has `abi: StTiff` at offset 0).
    let state = unsafe { &*tif.cast::<SimpleTagsCState>() };
    let target = c_int::from(tag);
    let Some(entry) = state.key_slice().iter().find(|k| k.tag == target) else {
        return Ok(None);
    };
    if entry.tag_type != STT_DOUBLE {
        let actual = match entry.tag_type {
            STT_SHORT => KeysTagType::Short,
            STT_ASCII => KeysTagType::Ascii,
            _ => KeysTagType::Unknown,
        };
        return Err(GeoTiffError::TypeMismatch {
            expected: KeysTagType::Double,
            actual,
        });
    }
    if entry.data.is_null() || entry.count <= 0 {
        return Ok(None);
    }
    let total_len = usize::try_from(entry.count).unwrap_or(0);
    // SAFETY: `entry.data` holds `total_len` `f64` elements from `ST_SetKey`.
    Ok(Some(unsafe {
        copy_unaligned_doubles(entry.data.cast::<f64>(), total_len, out)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi_types::TIFFTAG_GEOPIXELSCALE;

    #[test]
    fn read_simple_tags_double_into_covers_types_truncation_and_nulls() {
        let mut buf = [0.0_f64; 2];
        assert_eq!(
            read_simple_tags_double_into(core::ptr::null_mut(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Ok(None)
        );

        let st = ST_Create();
        assert!(!st.is_null());
        assert_eq!(
            read_simple_tags_double_into(st.cast(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Ok(None)
        );

        let mut s_val = 7_u16;
        // SAFETY: Valid `ST_TIFF *` and pointer to initialized `u16`.
        assert_eq!(
            ST_SetKey(
                st,
                c_int::from(TIFFTAG_GEOPIXELSCALE),
                1,
                STT_SHORT,
                (&raw mut s_val).cast()
            ),
            1
        );
        assert_eq!(
            read_simple_tags_double_into(st.cast(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Err(GeoTiffError::TypeMismatch {
                expected: KeysTagType::Double,
                actual: KeysTagType::Short,
            })
        );

        let mut a_val = *b"x\0";
        assert_eq!(
            ST_SetKey(st, 34737, 0, STT_ASCII, a_val.as_mut_ptr().cast()),
            1
        );
        assert_eq!(
            read_simple_tags_double_into(st.cast(), 34737, &mut buf),
            Err(GeoTiffError::TypeMismatch {
                expected: KeysTagType::Double,
                actual: KeysTagType::Ascii,
            })
        );

        let mut d_vals = [10.0_f64, 20.0, 30.0];
        assert_eq!(
            ST_SetKey(
                st,
                c_int::from(TIFFTAG_GEOPIXELSCALE),
                3,
                STT_DOUBLE,
                d_vals.as_mut_ptr().cast()
            ),
            1
        );
        assert_eq!(
            read_simple_tags_double_into(st.cast(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Ok(Some(3))
        );
        assert_eq!(
            buf.map(f64::to_bits),
            [10.0_f64.to_bits(), 20.0_f64.to_bits()]
        );

        // Exercise unknown tag_type and null-data/zero-count guards directly on `SimpleTagsCState`.
        // SAFETY: `st` was allocated by `ST_Create` with `SimpleTagsCState` layout.
        let state = unsafe { &mut *st.cast::<SimpleTagsCState>() };
        let orig_type = state.key_slice()[0].tag_type;
        let orig_data = state.key_slice()[0].data;
        state.key_slice_mut()[0].tag_type = 99;
        assert_eq!(
            read_simple_tags_double_into(st.cast(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Err(GeoTiffError::TypeMismatch {
                expected: KeysTagType::Double,
                actual: KeysTagType::Unknown,
            })
        );
        let mut raw_cnt: c_int = 0;
        let mut raw_ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: Valid `ST_TIFF *` and output slots; invalid `tag_type` returns `0`.
        assert_eq!(
            unsafe {
                simple_tags_get(
                    st.cast(),
                    TIFFTAG_GEOPIXELSCALE,
                    &raw mut raw_cnt,
                    (&raw mut raw_ptr).cast(),
                )
            },
            0
        );
        state.key_slice_mut()[0].tag_type = orig_type;
        state.key_slice_mut()[0].data = core::ptr::null_mut();
        assert_eq!(
            read_simple_tags_double_into(st.cast(), TIFFTAG_GEOPIXELSCALE, &mut buf),
            Ok(None)
        );
        state.key_slice_mut()[0].data = orig_data;

        ST_Destroy(st);
    }
}
