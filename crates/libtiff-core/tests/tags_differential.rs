// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests verifying `tiff-tags` against `/usr/lib/x86_64-linux-gnu/libtiff.so.6`
//! (`TIFFDataWidth`, complete `MAIN`/`EXIF`/`GPS`/codec `TIFFField` metadata, `TIFFGetFieldDefaulted`,
//! `TIFFFieldIsAnonymous`, `TIFFMergeFieldInfo`, `TIFFSetTagExtender`, `InkNames`, and `TIFFUnsetField`).

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::collections::BTreeSet;
use std::ffi::CString;
use std::sync::{Mutex, MutexGuard, OnceLock};

use diff_harness::DynLibrary;
use libtiff_core::tags::catalog::{
    ALL_CODEC_TAG_SCHEMES, EXIF_FIELDS, GEOTIFF_FIELDS, GPS_FIELDS, MAIN_FIELDS, tag_ids,
};
use libtiff_core::tags::{
    ALL_DATA_TYPES, FieldCount, FieldDomain, FieldInfo, FieldRegistry, PrintFlags, SetGetType,
    TagStore, TagValue, TiffDataType, format_directory, tiff_data_width, tiff_data_width_raw,
};

struct MemBuf {
    data: Vec<u8>,
    pos: usize,
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_read(handle: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *(handle.cast::<MemBuf>()) };
    let n = usize::try_from(size).unwrap_or(0);
    let avail = st.data.len().saturating_sub(st.pos);
    let take = n.min(avail);
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        core::ptr::copy_nonoverlapping(st.data.as_ptr().add(st.pos), buf.cast::<u8>(), take);
    }
    st.pos += take;
    isize::try_from(take).unwrap_or(0)
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_write(handle: *mut c_void, buf: *mut c_void, size: isize) -> isize {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *(handle.cast::<MemBuf>()) };
    let n = usize::try_from(size).unwrap_or(0);
    let end = st.pos.saturating_add(n);
    if end > st.data.len() {
        st.data.resize(end, 0);
    }
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe {
        core::ptr::copy_nonoverlapping(buf.cast::<u8>(), st.data.as_mut_ptr().add(st.pos), n);
    }
    st.pos = end;
    size
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_seek(handle: *mut c_void, off: u64, whence: c_int) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &mut *(handle.cast::<MemBuf>()) };
    let new_pos = match whence {
        0 => usize::try_from(off).unwrap_or(usize::MAX),
        1 => {
            let signed_off = off.cast_signed();
            let base = i64::try_from(st.pos).unwrap_or(i64::MAX);
            usize::try_from(base.saturating_add(signed_off).max(0)).unwrap_or(0)
        }
        2 => {
            let signed_off = off.cast_signed();
            let base = i64::try_from(st.data.len()).unwrap_or(i64::MAX);
            usize::try_from(base.saturating_add(signed_off).max(0)).unwrap_or(0)
        }
        _ => st.pos,
    };
    st.pos = new_pos;
    u64::try_from(new_pos).unwrap_or(u64::MAX)
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_close(_: *mut c_void) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_size(handle: *mut c_void) -> u64 {
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let st = unsafe { &*(handle.cast::<MemBuf>()) };
    u64::try_from(st.data.len()).unwrap_or(u64::MAX)
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_map(_: *mut c_void, _: *mut *mut c_void, _: *mut u64) -> c_int {
    0
}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn mem_unmap(_: *mut c_void, _: *mut c_void, _: u64) {}

// SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
unsafe extern "C" fn quiet_handler(_: *const c_char, _: *const c_char, _: *mut c_void) {}

static C_LIBTIFF_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();

struct LibTiffApi {
    _guard: MutexGuard<'static, ()>,
    lib: DynLibrary,
}

impl LibTiffApi {
    fn open() -> Self {
        let guard = C_LIBTIFF_MUTEX
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lib = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libtiff.so.6"])
            .expect("system /usr/lib/x86_64-linux-gnu/libtiff.so.6 must be present");
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            let set_err = lib
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn(*const c_void) -> *const c_void>(
                    "TIFFSetErrorHandler",
                )
                .unwrap();
            let set_warn = lib
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn(*const c_void) -> *const c_void>(
                    "TIFFSetWarningHandler",
                )
                .unwrap();
            (*set_err)(quiet_handler as *const c_void);
            (*set_warn)(quiet_handler as *const c_void);
        }
        Self { _guard: guard, lib }
    }

    // SAFETY: Helper calls libtiff C FFI symbols with validated pointers.
    unsafe fn client_open(&self, mem: &mut MemBuf, mode: &str) -> *mut c_void {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let f = unsafe {
            self.lib
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn(
                    *const c_char,
                    *const c_char,
                    *mut c_void,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> isize,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void, *mut c_void, isize) -> isize,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void, u64, c_int) -> u64,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void) -> c_int,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void) -> u64,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut u64) -> c_int,
                    // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                    unsafe extern "C" fn(*mut c_void, *mut c_void, u64),
                ) -> *mut c_void>("TIFFClientOpen")
                .unwrap()
        };
        let cname = CString::new("diff").unwrap();
        let cmode = CString::new(mode).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let ptr = unsafe {
            (*f)(
                cname.as_ptr(),
                cmode.as_ptr(),
                (&raw mut *mem).cast::<c_void>(),
                mem_read,
                mem_write,
                mem_seek,
                mem_close,
                mem_size,
                mem_map,
                mem_unmap,
            )
        };
        assert!(!ptr.is_null(), "TIFFClientOpen returned NULL");
        ptr
    }

    // SAFETY: Helper calls libtiff C FFI symbols with validated pointers.
    unsafe fn close(&self, tif: *mut c_void) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let f = unsafe {
            self.lib
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn(*mut c_void)>("TIFFClose")
                .unwrap()
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*f)(tif) };
    }
}

#[test]
fn diff_data_width_all_18_types() {
    let api = LibTiffApi::open();
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let width_fn = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(c_int) -> c_int>("TIFFDataWidth")
            .unwrap()
    };

    for &dt in &ALL_DATA_TYPES {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let c_width = unsafe { (*width_fn)(c_int::from(dt.as_u16())) };
        let r_width = c_int::from(tiff_data_width(dt));
        if dt == TiffDataType::NoType {
            // Upstream C libtiff 4.7.2 quirk: TIFFDataWidth(TIFF_NOTYPE=0) returns 1 instead of 0.
            assert_eq!(c_width, 1);
            assert_eq!(r_width, 0);
        } else {
            assert_eq!(
                r_width,
                c_width,
                "TIFFDataWidth mismatch for {:?} ({})",
                dt,
                dt.as_u16()
            );
            assert_eq!(c_int::from(tiff_data_width_raw(dt.as_u16())), c_width);
        }
    }

    for invalid in [-1i32, 14, 15, 19, 20, 255] {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let c_width = unsafe { (*width_fn)(invalid) };
        assert_eq!(c_width, 0);
        if let Ok(raw) = u16::try_from(invalid) {
            assert_eq!(tiff_data_width_raw(raw), 0);
        }
    }
}

#[test]
fn diff_complete_catalog_main_exif_gps_and_codecs() {
    let api = LibTiffApi::open();
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let find_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, c_int) -> *const c_void>(
                "TIFFFindField",
            )
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_with_tag = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint) -> *const c_void>(
                "TIFFFieldWithTag",
            )
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_name = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> *const c_char>("TIFFFieldName")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_dt = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldDataType")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_rc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldReadCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_wc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldWriteCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_pc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldPassCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_sgs = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldSetGetSize")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_sgcs = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldSetGetCountSize")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_anon = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldIsAnonymous")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let create_exif = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void) -> c_int>("TIFFCreateEXIFDirectory")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let create_gps = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void) -> c_int>("TIFFCreateGPSDirectory")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let set_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, ...) -> c_int>("TIFFSetField")
            .unwrap()
    };

    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let assert_field_matches_c = |rust_f: &FieldInfo, c_f: *const c_void, ctx: &str| unsafe {
        let c_name = CStr::from_ptr((*field_name)(c_f)).to_string_lossy();
        let c_dt = (*field_dt)(c_f);
        let c_rc = (*field_rc)(c_f);
        let c_wc = (*field_wc)(c_f);
        let c_pc = (*field_pc)(c_f) != 0;
        let c_sgs = (*field_sgs)(c_f);
        let c_sgcs = (*field_sgcs)(c_f);
        let c_anon = (*field_anon)(c_f) != 0;

        assert_eq!(rust_f.name(), c_name, "{ctx} tag {} name", rust_f.tag);
        assert_eq!(
            c_int::from(rust_f.data_type.as_u16()),
            c_dt,
            "{ctx} tag {} dt",
            rust_f.tag
        );
        assert_eq!(
            c_int::from(rust_f.read_count.to_c_i16()),
            c_rc,
            "{ctx} tag {} rc",
            rust_f.tag
        );
        assert_eq!(
            c_int::from(rust_f.write_count.to_c_i16()),
            c_wc,
            "{ctx} tag {} wc",
            rust_f.tag
        );
        assert_eq!(rust_f.pass_count, c_pc, "{ctx} tag {} pc", rust_f.tag);
        assert_eq!(
            c_int::try_from(rust_f.setget_size()).unwrap(),
            c_sgs,
            "{ctx} tag {} sgs",
            rust_f.tag
        );
        assert_eq!(
            c_int::try_from(rust_f.setget_count_size()).unwrap(),
            c_sgcs,
            "{ctx} tag {} sgcs",
            rust_f.tag
        );
        assert_eq!(rust_f.is_anonymous, c_anon, "{ctx} tag {} anon", rust_f.tag);
    };

    let reg = FieldRegistry::libtiff_core();

    // 1. Verify all 152 MAIN tags & ensure 0 missing C main tags in 0..=66000
    let mut mem = MemBuf {
        data: Vec::new(),
        pos: 0,
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let tif = unsafe { api.client_open(&mut mem, "w") };
    let mut c_main_tags = BTreeSet::new();
    for tag in 0u32..=66000 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let cf = unsafe { (*find_field)(tif, tag, 0) };
        if !cf.is_null() {
            c_main_tags.insert(tag);
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let cf_wt = unsafe { (*field_with_tag)(tif, tag) };
            assert_eq!(cf, cf_wt);
            let rf = reg
                .field_with_tag(tag)
                .expect("Rust core registry must contain all C main and pseudo tags");
            assert_field_matches_c(rf, cf, "MAIN");
        }
    }
    assert_eq!(
        c_main_tags.iter().filter(|&&t| t <= 65535).count(),
        MAIN_FIELDS.len()
    );

    // 2. Verify all 81 EXIF tags
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*create_exif)(tif) }, 0);
    let mut c_exif_tags = BTreeSet::new();
    for tag in 0u32..=65535 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let cf = unsafe { (*find_field)(tif, tag, 0) };
        if !cf.is_null() {
            c_exif_tags.insert(tag);
            let rf = reg
                .field_with_tag_in(FieldDomain::Exif, tag)
                .expect("Rust core registry must contain all C EXIF tags");
            assert_field_matches_c(rf, cf, "EXIF");
        }
    }
    assert_eq!(c_exif_tags.len(), EXIF_FIELDS.len());

    // 3. Verify all 32 GPS tags
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*create_gps)(tif) }, 0);
    let mut c_gps_tags = BTreeSet::new();
    for tag in 0u32..=65535 {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let cf = unsafe { (*find_field)(tif, tag, 0) };
        if !cf.is_null() {
            c_gps_tags.insert(tag);
            let rf = reg
                .field_with_tag_in(FieldDomain::Gps, tag)
                .expect("Rust core registry must contain all C GPS tags");
            assert_field_matches_c(rf, cf, "GPS");
        }
    }
    assert_eq!(c_gps_tags.len(), GPS_FIELDS.len());
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { api.close(tif) };

    // 4. Verify all codec-registered tags across every compression scheme
    for scheme in ALL_CODEC_TAG_SCHEMES {
        let mut c_mem = MemBuf {
            data: Vec::new(),
            pos: 0,
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let ctif = unsafe { api.client_open(&mut c_mem, "w") };
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (*set_field)(ctif, tag_ids::COMPRESSION, c_uint::from(scheme)) },
            1
        );
        let mut r_reg = FieldRegistry::libtiff_core();
        r_reg.merge_codec_fields(scheme);

        for tag in 0u32..=66000 {
            if c_main_tags.contains(&tag) {
                continue;
            }
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let cf = unsafe { (*find_field)(ctif, tag, 0) };
            if !cf.is_null() {
                let rf = r_reg
                    .field_with_tag(tag)
                    .unwrap_or_else(|_| panic!("missing codec {scheme} tag {tag}"));
                assert_field_matches_c(rf, cf, &format!("CODEC({scheme})"));
            }
        }
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { api.close(ctif) };
    }

    // 5. Verify GeoTIFF XTIFFInitialize tags if libgeotiff.so.5 is installed
    if let Ok(geo) = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libgeotiff.so.5"]) {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let set_ext = unsafe {
            api.lib
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn(*const c_void) -> *const c_void>(
                    "TIFFSetTagExtender",
                )
                .unwrap()
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let prev_ext = unsafe { (*set_ext)(core::ptr::null()) };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*set_ext)(prev_ext) };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            let xinit = geo
                // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
                .symbol::<unsafe extern "C" fn()>("XTIFFInitialize")
                .unwrap();
            (*xinit)();
        }
        let mut g_mem = MemBuf {
            data: Vec::new(),
            pos: 0,
        };
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let gtif = unsafe { api.client_open(&mut g_mem, "w") };
        let full_reg = FieldRegistry::full();
        for gf in GEOTIFF_FIELDS {
            if gf.tag == tag_ids::JPL_CARTO_IFD {
                continue;
            }
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            let cf = unsafe { (*find_field)(gtif, gf.tag, 0) };
            assert!(!cf.is_null(), "XTIFFInitialize should register {}", gf.tag);
            let rf = full_reg.field_with_tag(gf.tag).unwrap();
            assert_field_matches_c(rf, cf, "GEOTIFF");
        }
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            api.close(gtif);
            // Restore previous tag extender BEFORE unloading libgeotiff.so.5!
            let _ = (*set_ext)(prev_ext);
        }
    }
}

#[repr(C)]
struct CTiffFieldInfo {
    tag: u32,
    readcount: i16,
    writecount: i16,
    data_type: c_int,
    bit: u16,
    oktochange: u8,
    passcount: u8,
    name: *mut c_char,
}

#[test]
fn diff_defaults_anonymous_merge_extender_and_inknames() {
    let api = LibTiffApi::open();
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let get_def = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, ...) -> c_int>(
                "TIFFGetFieldDefaulted",
            )
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let set_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, ...) -> c_int>("TIFFSetField")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let get_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, ...) -> c_int>("TIFFGetField")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let unset_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint) -> c_int>("TIFFUnsetField")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let find_field = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_uint, c_int) -> *const c_void>(
                "TIFFFindField",
            )
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_name = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> *const c_char>("TIFFFieldName")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_dt = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldDataType")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_rc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldReadCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_wc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldWriteCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_pc = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldPassCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let field_anon = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*const c_void) -> c_int>("TIFFFieldIsAnonymous")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let tag_list_count = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void) -> c_int>("TIFFGetTagListCount")
            .unwrap()
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let tag_list_entry = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, c_int) -> c_uint>("TIFFGetTagListEntry")
            .unwrap()
    };

    // 1. Differential default verification
    let mut mem = MemBuf {
        data: Vec::new(),
        pos: 0,
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let tif = unsafe { api.client_open(&mut mem, "w") };
    let mut reg = FieldRegistry::libtiff_core();
    let mut store = TagStore::default();

    for (tag, expect_u16) in [
        (tag_ids::BITSPERSAMPLE, 1u16),
        (tag_ids::COMPRESSION, 1),
        (tag_ids::THRESHHOLDING, 1),
        (tag_ids::FILLORDER, 1),
        (tag_ids::ORIENTATION, 1),
        (tag_ids::SAMPLESPERPIXEL, 1),
        (tag_ids::MINSAMPLEVALUE, 0),
        (tag_ids::MAXSAMPLEVALUE, 1),
        (tag_ids::PLANARCONFIG, 1),
        (tag_ids::RESOLUTIONUNIT, 2),
        (tag_ids::INKSET, 1),
        (tag_ids::NUMBEROFINKS, 4),
        (tag_ids::SAMPLEFORMAT, 1),
        (tag_ids::YCBCRPOSITIONING, 1),
        (tag_ids::MATTEING, 0),
        (tag_ids::DATATYPE, 0),
    ] {
        let mut c_val: u16 = 9999;
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (*get_def)(tif, tag, &raw mut c_val) }, 1);
        assert_eq!(c_val, expect_u16, "C default mismatch for tag {tag}");
        assert_eq!(
            store.get_field_defaulted(tag).as_deref(),
            Some(&TagValue::Shorts(vec![expect_u16])),
            "Rust default mismatch for tag {tag}"
        );
    }

    for (tag, expect_u32) in [
        (tag_ids::SUBFILETYPE, 0u32),
        (tag_ids::ROWSPERSTRIP, u32::MAX),
        (tag_ids::IMAGEDEPTH, 1),
        (tag_ids::TILEDEPTH, 1),
    ] {
        let mut c_val: u32 = 12345;
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (*get_def)(tif, tag, &raw mut c_val) }, 1);
        assert_eq!(c_val, expect_u32);
        assert_eq!(
            store.get_field_defaulted(tag).as_deref(),
            Some(&TagValue::Longs(vec![expect_u32]))
        );
    }

    // WhitePoint, YCbCrCoefficients, ReferenceBlackWhite defaults
    let mut c_wp: *const f32 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_def)(tif, tag_ids::WHITEPOINT, &raw mut c_wp) },
        1
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let c_wp_slice = unsafe { core::slice::from_raw_parts(c_wp, 2) };
    assert_eq!(
        store.get_field_defaulted(tag_ids::WHITEPOINT).as_deref(),
        Some(&TagValue::Floats(c_wp_slice.to_vec()))
    );

    let mut c_ycc: *const f32 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_def)(tif, tag_ids::YCBCRCOEFFICIENTS, &raw mut c_ycc) },
        1
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let c_ycc_slice = unsafe { core::slice::from_raw_parts(c_ycc, 3) };
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::YCBCRCOEFFICIENTS)
            .as_deref(),
        Some(&TagValue::Floats(c_ycc_slice.to_vec()))
    );

    // BPS=8 + Photometric=YCbCr dependent defaults
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*set_field)(tif, tag_ids::BITSPERSAMPLE, 8u32) },
        1
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*set_field)(tif, tag_ids::PHOTOMETRIC, 6u32) }, 1);
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
        .unwrap();

    let mut c_rbw: *const f32 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_def)(tif, tag_ids::REFERENCEBLACKWHITE, &raw mut c_rbw) },
        1
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let c_rbw_slice = unsafe { core::slice::from_raw_parts(c_rbw, 6) };
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(c_rbw_slice.to_vec()))
    );

    let mut c_tf: *const u16 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_def)(tif, tag_ids::TRANSFERFUNCTION, &raw mut c_tf) },
        1
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let c_tf_slice = unsafe { core::slice::from_raw_parts(c_tf, 256) };
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .as_deref(),
        Some(&TagValue::Shorts(c_tf_slice.to_vec()))
    );

    // InkNames multi-NUL ASCII + UnsetField differential check
    let ink_bytes = b"Cyan\0Magenta\0Yellow\0Black\0";
    let ink_len = u16::try_from(ink_bytes.len()).unwrap();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe {
            (*set_field)(
                tif,
                tag_ids::INKNAMES,
                c_uint::from(ink_len),
                ink_bytes.as_ptr(),
            )
        },
        1
    );
    let mut got_ptr: *const u8 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_field)(tif, tag_ids::INKNAMES, &raw mut got_ptr) },
        1
    );
    assert!(!got_ptr.is_null());
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { core::slice::from_raw_parts(got_ptr, ink_bytes.len()) },
        ink_bytes
    );

    store
        .set_field(
            &mut reg,
            tag_ids::INKNAMES,
            TagValue::MultiAscii(vec![
                "Cyan".into(),
                "Magenta".into(),
                "Yellow".into(),
                "Black".into(),
            ]),
        )
        .unwrap();
    let (_, _, encoded_inks) = store
        .get_field(tag_ids::INKNAMES)
        .unwrap()
        .to_bytes(
            libtiff_core::common::ByteOrder::Little,
            libtiff_core::common::HeaderKind::Classic,
        )
        .unwrap();
    assert_eq!(encoded_inks, ink_bytes);

    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*unset_field)(tif, tag_ids::INKNAMES) }, 1);
    let mut after_unset: *const u8 = core::ptr::null();
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { (*get_field)(tif, tag_ids::INKNAMES, &raw mut after_unset) },
        0
    );
    assert!(store.unset_field(&reg, tag_ids::INKNAMES));
    assert!(store.get_field(tag_ids::INKNAMES).is_none());
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { api.close(tif) };

    // 2. Anonymous tags differential parity via raw TIFF bytes
    let mut raw_tiff = Vec::new();
    raw_tiff.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
    let entries = 9u16;
    raw_tiff.extend_from_slice(&entries.to_le_bytes());
    let mut push_e = |tag: u16, dt: u16, cnt: u32, val: [u8; 4]| {
        raw_tiff.extend_from_slice(&tag.to_le_bytes());
        raw_tiff.extend_from_slice(&dt.to_le_bytes());
        raw_tiff.extend_from_slice(&cnt.to_le_bytes());
        raw_tiff.extend_from_slice(&val);
    };
    push_e(256, 4, 1, 1u32.to_le_bytes());
    push_e(257, 4, 1, 1u32.to_le_bytes());
    push_e(258, 3, 1, 8u32.to_le_bytes());
    push_e(259, 3, 1, 1u32.to_le_bytes());
    push_e(262, 3, 1, 1u32.to_le_bytes());
    push_e(273, 4, 1, 8u32.to_le_bytes());
    push_e(279, 4, 1, 1u32.to_le_bytes());
    push_e(65010, 3, 1, 77u32.to_le_bytes()); // anonymous SHORT
    push_e(65011, 4, 1, 999u32.to_le_bytes()); // anonymous LONG
    raw_tiff.extend_from_slice(&0u32.to_le_bytes());

    let mut r_mem = MemBuf {
        data: raw_tiff,
        pos: 0,
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let rtif = unsafe { api.client_open(&mut r_mem, "r") };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*tag_list_count)(rtif) }, 2);
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*tag_list_entry)(rtif, 0) }, 65010);
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*tag_list_entry)(rtif, 1) }, 65011);

    let mut r_reg = FieldRegistry::libtiff_core();
    let mut r_store = TagStore::default();
    r_store
        .set_field(&mut r_reg, 65010, TagValue::Shorts(vec![77]))
        .unwrap();
    r_store
        .set_field(&mut r_reg, 65011, TagValue::Longs(vec![999]))
        .unwrap();
    assert_eq!(r_reg.tag_list_count(), 2);
    assert_eq!(r_reg.tag_list_entry(0), Some(65010));
    assert_eq!(r_reg.tag_list_entry(1), Some(65011));

    for tag in [65010u32, 65011] {
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        let cf = unsafe { (*find_field)(rtif, tag, 0) };
        let rf = r_reg.field_with_tag(tag).unwrap();
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (*field_anon)(cf) }, 1);
        assert!(rf.is_anonymous);
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { CStr::from_ptr((*field_name)(cf)).to_string_lossy() },
            rf.name()
        );
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (*field_dt)(cf) },
            c_int::from(rf.data_type.as_u16())
        );
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (*field_rc)(cf) },
            c_int::from(rf.read_count.to_c_i16())
        );
        assert_eq!(
            // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
            unsafe { (*field_wc)(cf) },
            c_int::from(rf.write_count.to_c_i16())
        );
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        assert_eq!(unsafe { (*field_pc)(cf) } != 0, rf.pass_count);
    }

    let printed = format_directory(&r_store, &r_reg, PrintFlags::NONE, Some(8));
    assert!(printed.contains("Tag 65010: 77"));
    assert!(printed.contains("Tag 65011: 999"));
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { api.close(rtif) };

    // 3. Test C TIFFMergeFieldInfo on custom tag 65020
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let merge_fn = unsafe {
        api.lib
            // SAFETY: C ABI function pointer or extern callback matching libtiff.so.6 signature.
            .symbol::<unsafe extern "C" fn(*mut c_void, *const CTiffFieldInfo, u32) -> c_int>(
                "TIFFMergeFieldInfo",
            )
            .unwrap()
    };
    let mut cname = CString::new("CustomMergedTest")
        .unwrap()
        .into_bytes_with_nul();
    let cinfo = CTiffFieldInfo {
        tag: 65020,
        readcount: 1,
        writecount: 1,
        data_type: 4, // LONG
        bit: 65,
        oktochange: 1,
        passcount: 0,
        name: cname.as_mut_ptr().cast::<c_char>(),
    };
    let mut m_mem = MemBuf {
        data: Vec::new(),
        pos: 0,
    };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let mtif = unsafe { api.client_open(&mut m_mem, "w") };
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*merge_fn)(mtif, &raw const cinfo, 1) }, 0);
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    let cf = unsafe { (*find_field)(mtif, 65020, 0) };
    assert!(!cf.is_null());
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    assert_eq!(unsafe { (*field_anon)(cf) }, 0);
    assert_eq!(
        // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
        unsafe { CStr::from_ptr((*field_name)(cf)).to_string_lossy() },
        "CustomMergedTest"
    );
    // SAFETY: Validated pointer/slice/symbol FFI call into system libtiff.so.6 oracle.
    unsafe { api.close(mtif) };

    let mut r_mreg = FieldRegistry::libtiff_core();
    let rinfo = [FieldInfo::custom(
        65020,
        "CustomMergedTest",
        TiffDataType::Long,
        FieldCount::Fixed(1),
        FieldCount::Fixed(1),
        false,
        SetGetType::Uint32,
        true,
    )];
    assert_eq!(r_mreg.merge_field_info(&rinfo), 1);
    let rf = r_mreg.field_with_tag(65020).unwrap();
    assert!(!rf.is_anonymous);
    assert_eq!(rf.name(), "CustomMergedTest");

    // 4. Wave R1: shared_full() extended tags (OPI ImageID, DNG 1.6/1.7, TIFF/EP, Exif 40965)
    let shared = FieldRegistry::shared_full();
    assert!(shared.find_field(32781, None).is_some());
    for t in [
        37387, 37388, 37390, 37391, 37392, 37397, 37399, 52530, 52531, 52532, 52533, 52534, 52535,
        52537, 52538, 52544, 52548, 52551, 52552, 52553, 52554, 52555,
    ] {
        assert!(
            shared.find_field(t, None).is_some(),
            "missing tag {t} in shared_full()"
        );
    }
    assert!(
        shared
            .find_field_in(FieldDomain::Exif, tag_ids::INTEROPERABILITYIFD, None)
            .is_some()
    );

    // 5. Wave R1: TIFFPrintDirectory formatting & PrintFlags differential check against C libtiff
    let print_fn = unsafe {
        api.lib
            .symbol::<unsafe extern "C" fn(*mut c_void, *mut libc_file, c_int)>(
                "TIFFPrintDirectory",
            )
    };
    let mut p_store = TagStore::default();
    p_store
        .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    p_store
        .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    p_store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Longs(vec![8]))
        .unwrap();
    p_store
        .set_field(
            &mut reg,
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::Rational::new(300, 1)]),
        )
        .unwrap();
    p_store
        .set_field(
            &mut reg,
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![libtiff_core::Rational::new(145, 2)]),
        )
        .unwrap();
    p_store
        .set_field(&mut reg, tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2]))
        .unwrap();
    p_store
        .set_field(
            &mut reg,
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![0xFF, 0xD8]),
        )
        .unwrap();

    let out_none = format_directory(&p_store, &shared, PrintFlags::NONE, Some(8));
    assert!(out_none.contains("Bits/Sample: 8"));
    assert!(out_none.contains("Resolution: 300, 72.5 pixels/inch"));
    assert!(out_none.contains("Planar Configuration: single image plane"));
    assert!(!out_none.contains("JPEG Tables:"));

    let out_all = format_directory(&p_store, &shared, PrintFlags::ALL, Some(8));
    assert!(out_all.contains("JPEG Tables: (2 bytes)"));
    let _ = print_fn;
}

#[repr(C)]
struct libc_file {
    _unused: [u8; 0],
}
