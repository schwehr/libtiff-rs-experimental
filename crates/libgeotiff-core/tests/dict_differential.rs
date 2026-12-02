// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Character-for-character differential tests against system `libgeotiff.so.5`
//! (`LibGeoTIFF 1.7.4`) via `diff_harness::DynLibrary`.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_ushort, c_void};
use std::ffi::CString;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Upstream `libgeotiff.so.5` (`geo_names.c`) uses a single non-thread-local static `char[]`
/// scratch buffer for `"Unknown-<id>"` formatting, so parallel test threads calling the C oracle
/// must serialize.
static C_ORACLE_LOCK: Mutex<()> = Mutex::new(());

use diff_harness::DynLibrary;
use libgeotiff_core::dict::{
    EpsgDomain, EpsgNameResolver, GeoKeyEntry, GeoKeyValue, GeoTiffMetadata, GeoTiffVersion,
    gtif_import, gtif_print, gtif_print_with_resolver, key_code, key_ids, key_name, key_name_ex,
    tag_code, tag_name, tiff_tags, type_code, type_name, value_code, value_name, value_name_ex,
};

const LIBGEOTIFF_CANDIDATES: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5",
    "/usr/lib/aarch64-linux-gnu/libgeotiff.so.5",
    "libgeotiff.so.5",
];

type GtifPrintCb = unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int;
type GtifReadCb = unsafe extern "C" fn(*mut c_char, *mut c_void) -> c_int;

struct GeoTiffC {
    _guard: MutexGuard<'static, ()>,
    _lib: DynLibrary,
    st_create: unsafe extern "C" fn() -> *mut c_void,
    st_destroy: unsafe extern "C" fn(*mut c_void),
    st_set_key: unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const c_void) -> c_int,
    gtif_new_simple_tags: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    gtif_free: unsafe extern "C" fn(*mut c_void),
    gtif_set_version_numbers:
        unsafe extern "C" fn(*mut c_void, c_ushort, c_ushort, c_ushort) -> c_int,
    gtif_directory_info: unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int),
    gtif_write_keys: unsafe extern "C" fn(*mut c_void) -> c_int,
    gtif_key_set_int: unsafe extern "C" fn(*mut c_void, c_ushort, c_int, c_int, c_int) -> c_int,
    gtif_key_set_ptr:
        unsafe extern "C" fn(*mut c_void, c_ushort, c_int, c_int, *const c_void) -> c_int,
    gtif_key_name: unsafe extern "C" fn(c_ushort) -> *const c_char,
    gtif_key_name_ex: unsafe extern "C" fn(*mut c_void, c_ushort) -> *const c_char,
    gtif_value_name: unsafe extern "C" fn(c_ushort, c_int) -> *const c_char,
    gtif_value_name_ex: unsafe extern "C" fn(*mut c_void, c_ushort, c_int) -> *const c_char,
    gtif_type_name: unsafe extern "C" fn(c_int) -> *const c_char,
    gtif_tag_name: unsafe extern "C" fn(c_int) -> *const c_char,
    gtif_key_code: unsafe extern "C" fn(*const c_char) -> c_int,
    gtif_value_code: unsafe extern "C" fn(c_ushort, *const c_char) -> c_int,
    gtif_type_code: unsafe extern "C" fn(*const c_char) -> c_int,
    gtif_tag_code: unsafe extern "C" fn(*const c_char) -> c_int,
    gtif_print: unsafe extern "C" fn(*mut c_void, GtifPrintCb, *mut c_void),
    gtif_import: unsafe extern "C" fn(*mut c_void, GtifReadCb, *mut c_void) -> c_int,
}

impl GeoTiffC {
    fn open() -> Self {
        let guard = C_ORACLE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let lib = DynLibrary::open_first(LIBGEOTIFF_CANDIDATES)
            .expect("system libgeotiff.so.5 must be loadable for differential testing");
        // SAFETY: Signatures match `<geotiff.h>` and `<geo_simpletags.h>` in LibGeoTIFF 1.7.4.
        unsafe {
            let st_create = *lib.symbol("ST_Create").expect("ST_Create");
            let st_destroy = *lib.symbol("ST_Destroy").expect("ST_Destroy");
            let st_set_key = *lib.symbol("ST_SetKey").expect("ST_SetKey");
            let gtif_new_simple_tags = *lib.symbol("GTIFNewSimpleTags").expect("GTIFNewSimpleTags");
            let gtif_free = *lib.symbol("GTIFFree").expect("GTIFFree");
            let gtif_set_version_numbers = *lib
                .symbol("GTIFSetVersionNumbers")
                .expect("GTIFSetVersionNumbers");
            let gtif_directory_info = *lib.symbol("GTIFDirectoryInfo").expect("GTIFDirectoryInfo");
            let gtif_write_keys = *lib.symbol("GTIFWriteKeys").expect("GTIFWriteKeys");
            let gtif_key_set_int = *lib.symbol("GTIFKeySet").expect("GTIFKeySet");
            let gtif_key_set_ptr = *lib.symbol("GTIFKeySet").expect("GTIFKeySet");
            let gtif_key_name = *lib.symbol("GTIFKeyName").expect("GTIFKeyName");
            let gtif_key_name_ex = *lib.symbol("GTIFKeyNameEx").expect("GTIFKeyNameEx");
            let gtif_value_name = *lib.symbol("GTIFValueName").expect("GTIFValueName");
            let gtif_value_name_ex = *lib.symbol("GTIFValueNameEx").expect("GTIFValueNameEx");
            let gtif_type_name = *lib.symbol("GTIFTypeName").expect("GTIFTypeName");
            let gtif_tag_name = *lib.symbol("GTIFTagName").expect("GTIFTagName");
            let gtif_key_code = *lib.symbol("GTIFKeyCode").expect("GTIFKeyCode");
            let gtif_value_code = *lib.symbol("GTIFValueCode").expect("GTIFValueCode");
            let gtif_type_code = *lib.symbol("GTIFTypeCode").expect("GTIFTypeCode");
            let gtif_tag_code = *lib.symbol("GTIFTagCode").expect("GTIFTagCode");
            let gtif_print = *lib.symbol("GTIFPrint").expect("GTIFPrint");
            let gtif_import = *lib.symbol("GTIFImport").expect("GTIFImport");
            Self {
                _guard: guard,
                _lib: lib,
                st_create,
                st_destroy,
                st_set_key,
                gtif_new_simple_tags,
                gtif_free,
                gtif_set_version_numbers,
                gtif_directory_info,
                gtif_write_keys,
                gtif_key_set_int,
                gtif_key_set_ptr,
                gtif_key_name,
                gtif_key_name_ex,
                gtif_value_name,
                gtif_value_name_ex,
                gtif_type_name,
                gtif_tag_name,
                gtif_key_code,
                gtif_value_code,
                gtif_type_code,
                gtif_tag_code,
                gtif_print,
                gtif_import,
            }
        }
    }

    fn key_name(&self, key: u16) -> String {
        // SAFETY: `GTIFKeyName` returns a NUL-terminated static or scratch buffer string.
        let ptr = unsafe { (self.gtif_key_name)(key) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn key_name_ex(&self, gtif: *mut c_void, key: u16) -> String {
        // SAFETY: `gtif` is a valid non-null `GTIF*` handle.
        let ptr = unsafe { (self.gtif_key_name_ex)(gtif, key) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn value_name(&self, key: u16, value: i32) -> String {
        // SAFETY: `GTIFValueName` returns a NUL-terminated string.
        let ptr = unsafe { (self.gtif_value_name)(key, value) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn value_name_ex(&self, gtif: *mut c_void, key: u16, value: i32) -> String {
        // SAFETY: `gtif` is a valid non-null `GTIF*` handle.
        let ptr = unsafe { (self.gtif_value_name_ex)(gtif, key, value) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn type_name(&self, tag_type: i32) -> String {
        // SAFETY: `GTIFTypeName` returns a NUL-terminated string.
        let ptr = unsafe { (self.gtif_type_name)(tag_type) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn tag_name(&self, tag: i32) -> String {
        // SAFETY: `GTIFTagName` returns a NUL-terminated string.
        let ptr = unsafe { (self.gtif_tag_name)(tag) };
        assert!(!ptr.is_null());
        // SAFETY: Pointer is non-null and NUL-terminated C string from libgeotiff.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }

    fn key_code(&self, name: &str) -> i32 {
        let c = CString::new(name).expect("valid C string");
        // SAFETY: `c` is valid NUL-terminated string.
        unsafe { (self.gtif_key_code)(c.as_ptr()) }
    }

    fn value_code(&self, key: u16, name: &str) -> i32 {
        let c = CString::new(name).expect("valid C string");
        // SAFETY: `c` is valid NUL-terminated string.
        unsafe { (self.gtif_value_code)(key, c.as_ptr()) }
    }

    fn type_code(&self, name: &str) -> i32 {
        let c = CString::new(name).expect("valid C string");
        // SAFETY: `c` is valid NUL-terminated string.
        unsafe { (self.gtif_type_code)(c.as_ptr()) }
    }

    fn tag_code(&self, name: &str) -> i32 {
        let c = CString::new(name).expect("valid C string");
        // SAFETY: `c` is valid NUL-terminated string.
        unsafe { (self.gtif_tag_code)(c.as_ptr()) }
    }

    fn print_gtif(&self, gtif: *mut c_void) -> String {
        // SAFETY: C callback ABI matches libgeotiff function pointer typedef.
        unsafe extern "C" fn collect(s: *const c_char, aux: *mut c_void) -> c_int {
            if s.is_null() || aux.is_null() {
                return 0;
            }
            // SAFETY: `s` is NUL-terminated C string and `aux` points to our `String`.
            let chunk = unsafe { CStr::from_ptr(s) }.to_string_lossy();
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            let buf = unsafe { &mut *aux.cast::<String>() };
            buf.push_str(&chunk);
            1
        }
        let mut out = String::new();
        let aux = (&raw mut out).cast::<c_void>();
        // SAFETY: `gtif` is valid handle and `aux` outlives `GTIFPrint`.
        unsafe { (self.gtif_print)(gtif, collect, aux) };
        out
    }

    fn import_gtif(&self, gtif: *mut c_void, text: &str) -> c_int {
        struct ReadState<'a> {
            lines: Vec<&'a str>,
            idx: usize,
        }
        // SAFETY: C callback ABI matches libgeotiff function pointer typedef.
        unsafe extern "C" fn read_line(buf: *mut c_char, aux: *mut c_void) -> c_int {
            if buf.is_null() || aux.is_null() {
                return 0;
            }
            // SAFETY: `aux` points to `ReadState` alive for `GTIFImport`; `buf` is >= 1024 bytes.
            let state = unsafe { &mut *aux.cast::<ReadState<'_>>() };
            if state.idx >= state.lines.len() {
                return 0;
            }
            let line = state.lines[state.idx].trim();
            state.idx += 1;
            let bytes = line.as_bytes();
            assert!(bytes.len() < 1023, "test line exceeds C buffer");
            // SAFETY: `buf` is at least 1024 bytes per `<geotiff.h>` contract.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
                *buf.add(bytes.len()) = 0;
            }
            1
        }
        let mut state = ReadState {
            lines: text.lines().collect(),
            idx: 0,
        };
        let aux = (&raw mut state).cast::<c_void>();
        // SAFETY: `gtif` is valid handle and `aux` outlives `GTIFImport`.
        unsafe { (self.gtif_import)(gtif, read_line, aux) }
    }
}

struct SimpleHandle<'a> {
    c: &'a GeoTiffC,
    st: *mut c_void,
    gtif: *mut c_void,
}

impl<'a> SimpleHandle<'a> {
    fn new(c: &'a GeoTiffC) -> Self {
        // SAFETY: `ST_Create` and `GTIFNewSimpleTags` allocate valid handles.
        unsafe {
            let st = (c.st_create)();
            assert!(!st.is_null());
            let gtif = (c.gtif_new_simple_tags)(st);
            assert!(!gtif.is_null());
            Self { c, st, gtif }
        }
    }

    fn set_version(&self, ver: GeoTiffVersion) {
        // SAFETY: `self.gtif` is valid.
        let rc = unsafe {
            (self.c.gtif_set_version_numbers)(
                self.gtif,
                ver.version,
                ver.key_revision,
                ver.minor_revision,
            )
        };
        assert_eq!(rc, 1);
    }

    fn set_double_tag(&self, tag: u16, vals: &[f64]) {
        // `STT_DOUBLE` == 2 in `geo_simpletags.h`.
        let count = i32::try_from(vals.len()).expect("count fits i32");
        // SAFETY: `self.st` is valid and `vals.as_ptr()` has `count` doubles.
        let rc = unsafe {
            (self.c.st_set_key)(
                self.st,
                i32::from(tag),
                count,
                2,
                vals.as_ptr().cast::<c_void>(),
            )
        };
        assert_eq!(rc, 1);
    }

    fn set_short_key(&self, key: u16, val: u16) {
        // SAFETY: `TYPE_SHORT = 2`, count 1 takes promoted `c_int`.
        let rc = unsafe { (self.c.gtif_key_set_int)(self.gtif, key, 2, 1, c_int::from(val)) };
        assert_eq!(rc, 1);
    }

    fn set_short_array_key(&self, key: u16, vals: &[u16]) {
        let count = i32::try_from(vals.len()).expect("count fits i32");
        // SAFETY: `TYPE_SHORT = 2`, count != 1 takes `*const u16` pointer.
        // Note: `GTIFKeySet` in C `libgeotiff` 1.7.4 returns `0` on multi-short keys while
        // still recording the key entry (which prints `****Corrupted data****`).
        // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
        let rc = unsafe {
            (self.c.gtif_key_set_ptr)(self.gtif, key, 2, count, vals.as_ptr().cast::<c_void>())
        };
        assert_eq!(rc, 0);
    }

    fn set_double_array_key(&self, key: u16, vals: &[f64]) {
        assert!(
            vals.len() >= 2,
            "use GTIFImport or GeoDoubleParamsTag for 1 double"
        );
        let count = i32::try_from(vals.len()).expect("count fits i32");
        // SAFETY: `TYPE_DOUBLE = 7`, count >= 2 takes `*const f64` pointer.
        let rc = unsafe {
            (self.c.gtif_key_set_ptr)(self.gtif, key, 7, count, vals.as_ptr().cast::<c_void>())
        };
        assert_eq!(rc, 1);
    }

    fn set_ascii_key(&self, key: u16, text: &str) {
        let cstr = CString::new(text).expect("ascii without embedded nul");
        // SAFETY: `TYPE_ASCII = 5`, count 0 derives length from NUL-terminated pointer.
        let rc = unsafe {
            (self.c.gtif_key_set_ptr)(self.gtif, key, 5, 0, cstr.as_ptr().cast::<c_void>())
        };
        assert_eq!(rc, 1);
    }

    fn write_keys(&self) {
        // SAFETY: `self.gtif` is valid.
        let rc = unsafe { (self.c.gtif_write_keys)(self.gtif) };
        assert_eq!(rc, 1);
    }

    fn dir_info(&self) -> (GeoTiffVersion, i32) {
        let mut vers = [0i32; 3];
        let mut kcnt = 0i32;
        // SAFETY: `self.gtif` is valid and out pointers are writable.
        unsafe {
            (self.c.gtif_directory_info)(self.gtif, vers.as_mut_ptr(), &raw mut kcnt);
        }
        (
            GeoTiffVersion::new(
                u16::try_from(vers[0]).unwrap(),
                u16::try_from(vers[1]).unwrap(),
                u16::try_from(vers[2]).unwrap(),
            ),
            kcnt,
        )
    }
}

impl Drop for SimpleHandle<'_> {
    fn drop(&mut self) {
        // SAFETY: handles were allocated in `SimpleHandle::new`.
        unsafe {
            (self.c.gtif_free)(self.gtif);
            (self.c.st_destroy)(self.st);
        }
    }
}

#[test]
fn differential_key_names_exhaustive() {
    let c = GeoTiffC::open();
    let h10 = SimpleHandle::new(&c);
    h10.set_version(GeoTiffVersion::GEOTIFF_1_0);
    let h11 = SimpleHandle::new(&c);
    h11.set_version(GeoTiffVersion::GEOTIFF_1_1);
    let h12 = SimpleHandle::new(&c);
    h12.set_version(GeoTiffVersion::new(1, 1, 2));
    let h_keyrev2 = SimpleHandle::new(&c);
    h_keyrev2.set_version(GeoTiffVersion::new(1, 2, 0));

    for k in 0..=u16::MAX {
        assert_eq!(key_name(k), c.key_name(k), "key_name mismatch at {k}");
        assert_eq!(
            key_name_ex(GeoTiffVersion::GEOTIFF_1_0, k),
            c.key_name_ex(h10.gtif, k),
            "key_name_ex v1.0 mismatch at {k}"
        );
        assert_eq!(
            key_name_ex(GeoTiffVersion::GEOTIFF_1_1, k),
            c.key_name_ex(h11.gtif, k),
            "key_name_ex v1.1 mismatch at {k}"
        );
        assert_eq!(
            key_name_ex(GeoTiffVersion::new(1, 1, 2), k),
            c.key_name_ex(h12.gtif, k),
            "key_name_ex v1.2 mismatch at {k}"
        );
        assert_eq!(
            key_name_ex(GeoTiffVersion::new(1, 2, 0), k),
            c.key_name_ex(h_keyrev2.gtif, k),
            "key_name_ex key_revision=2 mismatch at {k}"
        );
    }
}

#[test]
fn differential_types_and_tags_exhaustive() {
    let c = GeoTiffC::open();

    for t in -10..=30 {
        assert_eq!(type_name(t), c.type_name(t), "type_name mismatch at {t}");
    }
    for name in [
        "Byte",
        "Short",
        "Long",
        "Rational",
        "Ascii",
        "Float",
        "Double",
        "SignedByte",
        "SignedShort",
        "SignedLong",
        "Unknown",
        "Unknown-0",
        "Unknown-12",
        "Unknown--1",
        "Unknown-12x",
        "Unknown-",
        "SByte",
        "byte",
        "",
    ] {
        assert_eq!(
            type_code(name),
            c.type_code(name),
            "type_code mismatch for {name:?}"
        );
    }

    // Check full u16 tag range + negative tags + BUG-GEOTIFF-001 tags.
    for tag in [
        -42, -1, 0, 256, 33550, 33920, 33922, 34263, 34264, 34735, 34736, 34737, 65535,
    ] {
        assert_eq!(tag_name(tag), c.tag_name(tag), "tag_name mismatch at {tag}");
    }
    for tag in 0..=65535 {
        assert_eq!(tag_name(tag), c.tag_name(tag), "tag_name mismatch at {tag}");
    }
    for name in [
        "ModelPixelScaleTag",
        "ModelTiepointTag",
        "ModelTransformationTag",
        "IntergraphMatrixTag",
        "Unknown-33920",
        "Unknown-34735",
        "Unknown-34736",
        "Unknown-34737",
        "GeoKeyDirectoryTag",
        "Unknown--5",
        "Unknown-abc",
        "",
    ] {
        assert_eq!(
            tag_code(name),
            c.tag_code(name),
            "tag_code mismatch for {name:?}"
        );
    }
}

#[test]
fn differential_value_names_and_codes() {
    let c = GeoTiffC::open();
    let sample_keys = [
        0u16,
        key_ids::GTModelTypeGeoKey,
        key_ids::GTRasterTypeGeoKey,
        key_ids::GTCitationGeoKey,
        key_ids::GeographicTypeGeoKey,
        key_ids::GeogCitationGeoKey,
        key_ids::GeogGeodeticDatumGeoKey,
        key_ids::GeogPrimeMeridianGeoKey,
        key_ids::GeogLinearUnitsGeoKey,
        key_ids::GeogAngularUnitsGeoKey,
        key_ids::GeogEllipsoidGeoKey,
        key_ids::GeogSemiMajorAxisGeoKey,
        key_ids::GeogAzimuthUnitsGeoKey,
        key_ids::GeogTOWGS84GeoKey,
        key_ids::ProjectedCSTypeGeoKey,
        key_ids::PCSCitationGeoKey,
        key_ids::ProjectionGeoKey,
        key_ids::ProjCoordTransGeoKey,
        key_ids::ProjLinearUnitsGeoKey,
        key_ids::ProjFalseEastingGeoKey,
        key_ids::VerticalCSTypeGeoKey,
        key_ids::VerticalCitationGeoKey,
        key_ids::VerticalDatumGeoKey,
        key_ids::VerticalUnitsGeoKey,
        key_ids::CoordinateEpochGeoKey,
        32768,
        65535,
    ];

    for &k in &sample_keys {
        for v in [
            -1, 0, 1, 2, 3, 4, 8, 28, 32767, 4001, 4326, 5001, 5103, 6001, 6326, 7001, 7030, 8901,
            9001, 9102, 9815, 10101, 16010, 19926, 20137, 32610, 32760, 40000,
        ] {
            assert_eq!(
                value_name(k, v),
                c.value_name(k, v),
                "value_name mismatch for key={k} val={v}"
            );
        }
    }

    // Sweep 0..=33000 on every value-table-backed key.
    for &k in &[
        key_ids::GTModelTypeGeoKey,
        key_ids::GTRasterTypeGeoKey,
        key_ids::GeographicTypeGeoKey,
        key_ids::GeogGeodeticDatumGeoKey,
        key_ids::GeogPrimeMeridianGeoKey,
        key_ids::GeogLinearUnitsGeoKey,
        key_ids::GeogEllipsoidGeoKey,
        key_ids::ProjectedCSTypeGeoKey,
        key_ids::ProjectionGeoKey,
        key_ids::ProjCoordTransGeoKey,
        key_ids::VerticalCSTypeGeoKey,
        key_ids::VerticalDatumGeoKey,
    ] {
        for v in 0..=33000 {
            let rust_name = value_name(k, v);
            let c_name = c.value_name(k, v);
            assert_eq!(
                rust_name, c_name,
                "value_name sweep mismatch key={k} val={v}"
            );
            if !c_name.starts_with("Unknown-") {
                assert_eq!(
                    value_code(k, &rust_name),
                    c.value_code(k, &c_name),
                    "value_code round-trip mismatch key={k} name={c_name}"
                );
            }
        }
    }

    // Check key_code aliases & Unknown/Code parsing.
    for kname in [
        "GTModelTypeGeoKey",
        "GeographicTypeGeoKey",
        "GeodeticCRSGeoKey",
        "GeodeticCitationGeoKey",
        "GeodeticDatumGeoKey",
        "PrimeMeridianGeoKey",
        "EllipsoidGeoKey",
        "EllipsoidSemiMajorAxisGeoKey",
        "EllipsoidSemiMinorAxisGeoKey",
        "EllipsoidInvFlatteningGeoKey",
        "PrimeMeridianLongitudeGeoKey",
        "ProjectedCRSGeoKey",
        "ProjectedCitationGeoKey",
        "ProjMethodGeoKey",
        "VerticalGeoKey",
        "ProjStdParallelGeoKey",
        "ProjOriginLongGeoKey",
        "ProjOriginLatGeoKey",
        "ProjScaleAtOriginGeoKey",
        "CoordinateEpochGeoKey",
        "Unknown-1024",
        "Unknown-33000",
        "Unknown--42",
        "Unknown- 5",
        "Unknown-+7",
        "Unknown-12x",
        "Unknown-",
        "Code-2048",
        "NotAKey",
        "",
    ] {
        assert_eq!(
            key_code(kname),
            c.key_code(kname),
            "key_code mismatch for {kname:?}"
        );
    }

    // Check value_code aliases and duplicates.
    for &(k, vname) in &[
        (1024u16, "Undefined"),
        (1024, "User-Defined"),
        (1024, "KvUndefined"),
        (1024, "KvUserDefined"),
        (1024, "ModelProjected"),
        (1024, "ModelGeographic"),
        (1024, "ModelGeocentric"),
        (2048, "Code-4326 (WGS 84)"),
        (2048, "Code-4326"),
        (3072, "PCS_ETRS89_Poland_CS2000_zone_6"),
        (3072, "PCS_ETRS89_Poland_CS2000_zone_7"),
        (3072, "PCS_NAD27_BLM_14N_feet"),
        (3072, "PCS_NAD27_Indiana_West"),
        (3075, "CT_LambertConfConic"),
        (3075, "CT_GaussKruger"),
        (3075, "CT_HotineObliqueMercatorAzimuthCenter"),
        (4098, "VDatumBase"),
        (4098, "Unknown-5103"),
        (1024, "BadValue"),
    ] {
        assert_eq!(
            value_code(k, vname),
            c.value_code(k, vname),
            "value_code mismatch key={k} vname={vname:?}"
        );
    }
}

#[test]
fn differential_value_name_ex_v10_and_v11() {
    let c = GeoTiffC::open();
    let h10 = SimpleHandle::new(&c);
    h10.set_version(GeoTiffVersion::GEOTIFF_1_0);
    let h11 = SimpleHandle::new(&c);
    h11.set_version(GeoTiffVersion::GEOTIFF_1_1);

    // 1) Cases without EPSG DB dependency (or static v1.0 hits): direct parity with None resolver.
    let no_db_cases = [
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GTModelTypeGeoKey,
            0,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GTModelTypeGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GTModelTypeGeoKey,
            32767,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GTRasterTypeGeoKey,
            2,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeographicTypeGeoKey,
            4326,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeogGeodeticDatumGeoKey,
            6326,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeogEllipsoidGeoKey,
            7030,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeogPrimeMeridianGeoKey,
            8901,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeogLinearUnitsGeoKey,
            9001,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GeogAngularUnitsGeoKey,
            9102,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::ProjectedCSTypeGeoKey,
            32610,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::ProjectionGeoKey,
            16010,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::ProjCoordTransGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5103,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::VerticalDatumGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::GTCitationGeoKey,
            99,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GTModelTypeGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GTRasterTypeGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::ProjCoordTransGeoKey,
            9815,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GeographicTypeGeoKey,
            0,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::ProjectedCSTypeGeoKey,
            32767,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalDatumGeoKey,
            1,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            29999,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5001,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5011,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5012,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5013,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5014,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5015,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5016,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5018,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5030,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5031,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5033,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::VerticalCSTypeGeoKey,
            5103,
        ),
    ];

    for (ver, gtif, key, val) in no_db_cases {
        assert_eq!(
            value_name_ex(ver, key, val, None),
            c.value_name_ex(gtif, key, val),
            "value_name_ex mismatch ver={ver:?} key={key} val={val}"
        );
    }

    // 2) Cases where C resolves via PROJ DB (`Code-<id> (<name>)`): verify identical formatting
    //    when an `EpsgNameResolver` supplies `<name>` for the expected `EpsgDomain`.
    let db_cases = [
        (
            GeoTiffVersion::GEOTIFF_1_0,
            h10.gtif,
            key_ids::ProjectedCSTypeGeoKey,
            3857,
            EpsgDomain::Crs,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GeographicTypeGeoKey,
            4326,
            EpsgDomain::Crs,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::ProjectedCSTypeGeoKey,
            32610,
            EpsgDomain::Crs,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GeogGeodeticDatumGeoKey,
            6326,
            EpsgDomain::Datum,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GeogPrimeMeridianGeoKey,
            8901,
            EpsgDomain::PrimeMeridian,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::GeogEllipsoidGeoKey,
            7030,
            EpsgDomain::Ellipsoid,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::ProjLinearUnitsGeoKey,
            9001,
            EpsgDomain::UnitOfMeasure,
        ),
        (
            GeoTiffVersion::GEOTIFF_1_1,
            h11.gtif,
            key_ids::ProjectionGeoKey,
            16010,
            EpsgDomain::CoordinateOperation,
        ),
    ];
    for (ver, gtif, key, val, expected_domain) in db_cases {
        let c_str = c.value_name_ex(gtif, key, val);
        if let Some(rest) = c_str.strip_prefix(&format!("Code-{val} ("))
            && let Some(epsg_name) = rest.strip_suffix(')')
        {
            let resolver = |domain: EpsgDomain, code: i32| -> Option<String> {
                assert_eq!(domain, expected_domain);
                assert_eq!(code, val);
                Some(epsg_name.to_owned())
            };
            assert_eq!(
                value_name_ex(ver, key, val, Some(&resolver as &dyn EpsgNameResolver)),
                c_str
            );
        }
    }
}

#[test]
fn differential_gtif_print_and_import_round_trip() {
    let c = GeoTiffC::open();

    // Case 1: Empty v1.0 & v1.1
    for ver in [GeoTiffVersion::GEOTIFF_1_0, GeoTiffVersion::GEOTIFF_1_1] {
        let h = SimpleHandle::new(&c);
        h.set_version(ver);
        let c_text = c.print_gtif(h.gtif);
        let meta = GeoTiffMetadata {
            version: ver,
            ..GeoTiffMetadata::default()
        };
        let rust_text = gtif_print(&meta);
        assert_eq!(rust_text, c_text, "empty GTIFPrint mismatch for {ver:?}");
        let imported = gtif_import(&c_text).expect("import C empty output");
        assert_eq!(imported, meta);
    }

    // Case 2: Rich v1.0 GeoTIFF with tiepoints, pixel scale, transformation, SHORT, DOUBLE array,
    // ASCII with pipe, corrupted multi-short, CoordinateEpochGeoKey, and special f64 values.
    {
        let h = SimpleHandle::new(&c);
        h.set_version(GeoTiffVersion::GEOTIFF_1_0);
        let ties = [
            0.0,
            -0.0,
            0.0,
            500_000.0,
            4_000_000.0,
            0.0,
            1e-10,
            1e15,
            0.0001,
            1.234_567_890_123_456e15,
            core::f64::consts::PI,
            1.0 / 3.0,
        ];
        let scale = [10.5, -10.5, 0.0];
        let matrix = [
            1.0,
            0.0,
            0.0,
            500_000.0,
            0.0,
            -1.0,
            0.0,
            4_000_000.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        h.set_double_tag(tiff_tags::TIFFTAG_GEOTIEPOINTS, &ties);
        h.set_double_tag(tiff_tags::TIFFTAG_GEOPIXELSCALE, &scale);
        h.set_double_tag(tiff_tags::TIFFTAG_GEOTRANSMATRIX, &matrix);

        h.set_short_key(key_ids::GTModelTypeGeoKey, 1);
        h.set_short_key(key_ids::GTRasterTypeGeoKey, 1);
        h.set_ascii_key(key_ids::GTCitationGeoKey, "UTM Zone 10N|WGS84");
        h.set_short_key(key_ids::GeographicTypeGeoKey, 4326);
        let towgs = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 1.5];
        h.set_double_array_key(key_ids::GeogTOWGS84GeoKey, &towgs);
        h.set_short_array_key(33000, &[10, 20, 30]);
        h.set_short_key(key_ids::ProjectedCSTypeGeoKey, 32610);
        h.set_short_key(key_ids::ProjCoordTransGeoKey, 1);
        h.set_short_key(key_ids::CoordinateEpochGeoKey, 999);
        h.write_keys();

        let c_text = c.print_gtif(h.gtif);
        let meta = GeoTiffMetadata {
            version: GeoTiffVersion::GEOTIFF_1_0,
            tiepoints: Some(ties.to_vec()),
            pixel_scale: Some(scale.to_vec()),
            transformation: Some(matrix.to_vec()),
            keys: vec![
                GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
                GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1),
                GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "UTM Zone 10N|WGS84"),
                GeoKeyEntry::short(key_ids::GeographicTypeGeoKey, 4326),
                GeoKeyEntry::double(key_ids::GeogTOWGS84GeoKey, towgs.to_vec()),
                GeoKeyEntry {
                    key: 33000,
                    value: GeoKeyValue::Short(vec![10, 20, 30]),
                },
                GeoKeyEntry::short(key_ids::ProjectedCSTypeGeoKey, 32610),
                GeoKeyEntry::short(key_ids::ProjCoordTransGeoKey, 1),
                GeoKeyEntry::short(key_ids::CoordinateEpochGeoKey, 999),
            ],
        };
        let rust_text = gtif_print(&meta);
        assert_eq!(rust_text, c_text, "full v1.0 GTIFPrint mismatch");

        // Now test C -> Rust round-trip on clean importable subset (without corrupted short-array).
        let clean_meta = GeoTiffMetadata {
            keys: meta
                .keys
                .iter()
                .filter(|k| k.key != 33000)
                .cloned()
                .collect(),
            ..meta
        };
        let clean_rust = gtif_print(&clean_meta);
        let h_imp = SimpleHandle::new(&c);
        assert_eq!(c.import_gtif(h_imp.gtif, &clean_rust), 1);
        let (vers, kcnt) = h_imp.dir_info();
        assert_eq!(vers, GeoTiffVersion::GEOTIFF_1_0);
        assert_eq!(kcnt, 8);
        let c_reprinted = c.print_gtif(h_imp.gtif);
        assert_eq!(clean_rust, c_reprinted);

        let rust_imported = gtif_import(&c_reprinted).expect("Rust import of C reprint");
        assert_eq!(gtif_print(&rust_imported), c_reprinted);
    }

    // Case 3: OGC GeoTIFF 1.1 with Double,1 and PROJ-resolved names round-tripping both ways.
    {
        let meta = GeoTiffMetadata {
            version: GeoTiffVersion::GEOTIFF_1_1,
            tiepoints: None,
            pixel_scale: Some(vec![2.5, 2.5, 0.0]),
            transformation: None,
            keys: vec![
                GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1),
                GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 2),
                GeoKeyEntry::ascii(key_ids::GeodeticCitationGeoKey, "WGS 84"),
                GeoKeyEntry::short(key_ids::GeodeticCRSGeoKey, 4326),
                GeoKeyEntry::double(key_ids::EllipsoidSemiMajorAxisGeoKey, vec![6_378_137.0]),
                GeoKeyEntry::short(key_ids::ProjectedCRSGeoKey, 32610),
                GeoKeyEntry::short(key_ids::ProjMethodGeoKey, 1),
            ],
        };
        let resolver = |domain: EpsgDomain, code: i32| match (domain, code) {
            (EpsgDomain::Crs, 4326) => Some(String::from("WGS 84")),
            (EpsgDomain::Crs, 32610) => Some(String::from("WGS 84 / UTM zone 10N")),
            _ => None,
        };
        let rust_text = gtif_print_with_resolver(&meta, Some(&resolver));
        let h = SimpleHandle::new(&c);
        assert_eq!(c.import_gtif(h.gtif, &rust_text), 1);
        let (vers, kcnt) = h.dir_info();
        assert_eq!(vers, GeoTiffVersion::GEOTIFF_1_1);
        assert_eq!(kcnt, 7);
        let c_text = c.print_gtif(h.gtif);
        // Only compare when C has proj.db (i.e. resolved Code-4326); if no proj.db, compare no-resolver print.
        if c_text.contains("Code-4326") {
            assert_eq!(rust_text, c_text);
        } else {
            assert_eq!(gtif_print(&meta), c_text);
        }

        let rust_reimported = gtif_import(&c_text).expect("import v1.1 from C");
        assert_eq!(rust_reimported.version, GeoTiffVersion::GEOTIFF_1_1);
        assert_eq!(rust_reimported.keys, meta.keys);
    }

    // Case 4: Malformed inputs fail in both C `GTIFImport` and Rust `gtif_import`.
    for bad in [
        "",
        "NotGeotiff:\n",
        "Geotiff_Information:\n   Version: abc\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      End_Of_Keys.\n   End_Of_Geotiff.\n",
        "Geotiff_Information:\n   Version: 1\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      BadKey (Short,1): 1\n      End_Of_Keys.\n   End_Of_Geotiff.\n",
        "Geotiff_Information:\n   Version: 1\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      GTModelTypeGeoKey (Byte,1): 1\n      End_Of_Keys.\n   End_Of_Geotiff.\n",
        "Geotiff_Information:\n   Version: 1\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      GTCitationGeoKey (Ascii,20): \"Hello\"\n      End_Of_Keys.\n   End_Of_Geotiff.\n",
        "Geotiff_Information:\n   Version: 1\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      GeogSemiMajorAxisGeoKey (Double,0): \n      End_Of_Keys.\n   End_Of_Geotiff.\n",
    ] {
        let h = SimpleHandle::new(&c);
        assert_eq!(
            c.import_gtif(h.gtif, bad),
            0,
            "C unexpectedly accepted: {bad}"
        );
        assert!(
            gtif_import(bad).is_err(),
            "Rust unexpectedly accepted: {bad}"
        );
    }

    // Intentional safe divergence: C `GTIFImport` accepts `Version: 2` despite `geotiff.h`
    // specifying readers should reject versions > `GvCurrentVersion (1)`, whereas Rust rejects it.
    let future_ver = "Geotiff_Information:\n   Version: 2\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      End_Of_Keys.\n   End_Of_Geotiff.\n";
    let h_ver2 = SimpleHandle::new(&c);
    assert_eq!(c.import_gtif(h_ver2.gtif, future_ver), 1);
    assert!(gtif_import(future_ver).is_err());
}
