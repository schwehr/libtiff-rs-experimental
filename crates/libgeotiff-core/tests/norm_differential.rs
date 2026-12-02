// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive differential oracle suite comparing 550+ `GeoTIFF` variants,
//! exhaustive `MapSys` mappings, `GTIFGet*Info`, angular helpers, `GTIFPrintDefn`,
//! and `PROJ.4` transforms field-by-field against `libgeotiff.so.5`.

#[allow(
    unsafe_code,
    clippy::borrow_as_ptr,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod c_oracle {
    use core::ffi::{CStr, c_char, c_double, c_int, c_short, c_void};
    use std::ffi::CString;
    use std::mem::{MaybeUninit, size_of};
    use std::sync::{Mutex, MutexGuard};

    static C_ORACLE_MUTEX: Mutex<()> = Mutex::new(());

    use diff_harness::dynlib::DynLibrary;
    use libgeotiff_core::normalize::GtifDefn;
    use libgeotiff_core::{GeoKeyValue, GeoTiff};

    const LIBGEOTIFF_CANDIDATES: &[&str] = &[
        "/usr/lib/x86_64-linux-gnu/libgeotiff.so.5",
        "libgeotiff.so.5",
        "libgeotiff.so",
    ];

    const LIBC_CANDIDATES: &[&str] = &["libc.so.6", "/lib/x86_64-linux-gnu/libc.so.6"];

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CGtifDefn {
        pub model: c_short,
        pub pcs: c_short,
        pub gcs: c_short,
        pub uom_length: c_short,
        pub uom_length_in_meters: c_double,
        pub uom_angle: c_short,
        pub uom_angle_in_degrees: c_double,
        pub datum: c_short,
        pub pm: c_short,
        pub pm_long_to_greenwich: c_double,
        pub ellipsoid: c_short,
        pub semi_major: c_double,
        pub semi_minor: c_double,
        pub towgs84_count: c_int,
        pub towgs84: [c_double; 7],
        pub proj_code: c_short,
        pub projection: c_short,
        pub ct_projection: c_short,
        pub n_parms: c_int,
        pub proj_parm: [c_double; 10],
        pub proj_parm_id: [c_int; 10],
        pub map_sys: c_short,
        pub zone: c_int,
        pub defn_set: c_int,
    }

    pub struct Oracle {
        lib: DynLibrary,
        libc: DynLibrary,
        _guard: MutexGuard<'static, ()>,
    }

    type FnStCreate = unsafe extern "C" fn() -> *mut c_void;
    type FnStDestroy = unsafe extern "C" fn(*mut c_void);
    type FnGtifNewSimpleTags = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnGtifFree = unsafe extern "C" fn(*mut c_void);
    type FnGtifKeySet = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, ...) -> c_int;
    type FnGtifSetVersionNumbers = unsafe extern "C" fn(*mut c_void, c_short, c_short, c_short);
    type FnGtifGetDefn = unsafe extern "C" fn(*mut c_void, *mut CGtifDefn) -> c_int;
    type FnGtifPrintDefn = unsafe extern "C" fn(*const CGtifDefn, *mut c_void);
    type FnGtifPrintDefnEx = unsafe extern "C" fn(*mut c_void, *const CGtifDefn, *mut c_void);
    type FnGtifGetProj4Defn = unsafe extern "C" fn(*const CGtifDefn) -> *mut c_char;
    type FnGtifSetFromProj4 = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
    type FnGtifProj4ToLatLong =
        unsafe extern "C" fn(*const CGtifDefn, c_int, *mut c_double, *mut c_double) -> c_int;
    type FnGtifProj4FromLatLong =
        unsafe extern "C" fn(*const CGtifDefn, c_int, *mut c_double, *mut c_double) -> c_int;
    type FnGtifFreeMemory = unsafe extern "C" fn(*mut c_void);

    type FnGtifGetUomLengthInfo =
        unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_double) -> c_int;
    type FnGtifGetUomAngleInfo =
        unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_double) -> c_int;
    type FnGtifGetPmInfo = unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_double) -> c_int;
    type FnGtifGetEllipsoidInfo =
        unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_double, *mut c_double) -> c_int;
    type FnGtifGetDatumInfo = unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_short) -> c_int;
    type FnGtifGetGcsInfo = unsafe extern "C" fn(
        c_int,
        *mut *mut c_char,
        *mut c_short,
        *mut c_short,
        *mut c_short,
    ) -> c_int;
    type FnGtifGetProjTrfInfo =
        unsafe extern "C" fn(c_int, *mut *mut c_char, *mut c_short, *mut c_double) -> c_int;
    type FnGtifGetPcsInfo = unsafe extern "C" fn(
        c_int,
        *mut *mut c_char,
        *mut c_short,
        *mut c_short,
        *mut c_short,
    ) -> c_int;

    type FnGtifAngleToDd = unsafe extern "C" fn(c_double, c_int) -> c_double;
    type FnGtifAngleStringToDd = unsafe extern "C" fn(*const c_char, c_int) -> c_double;
    type FnGtifDecToDms = unsafe extern "C" fn(c_double, *const c_char, c_int) -> *const c_char;

    type FnGtifPcsToMapSys = unsafe extern "C" fn(c_int, *mut c_int, *mut c_int) -> c_int;
    type FnGtifProjToMapSys = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
    type FnGtifMapSysToPcs = unsafe extern "C" fn(c_int, c_int, c_int) -> c_int;
    type FnGtifMapSysToProj = unsafe extern "C" fn(c_int, c_int) -> c_int;

    type FnTmpfile = unsafe extern "C" fn() -> *mut c_void;
    type FnRewind = unsafe extern "C" fn(*mut c_void);
    type FnFread = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void) -> usize;
    type FnFclose = unsafe extern "C" fn(*mut c_void) -> c_int;

    impl Oracle {
        pub fn open() -> Self {
            let guard = C_ORACLE_MUTEX
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(size_of::<CGtifDefn>(), 288);
            let lib = DynLibrary::open_first(LIBGEOTIFF_CANDIDATES)
                .expect("system libgeotiff.so.5 must be installed for differential tests");
            let libc = DynLibrary::open_first(LIBC_CANDIDATES).expect("libc.so.6 must be loadable");
            Self {
                lib,
                libc,
                _guard: guard,
            }
        }

        fn build_c_gtif(&self, gtif: &GeoTiff<'_>) -> (*mut c_void, *mut c_void) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let st_create = self.lib.symbol::<FnStCreate>("ST_Create").unwrap();
                let new_gtif = self
                    .lib
                    .symbol::<FnGtifNewSimpleTags>("GTIFNewSimpleTags")
                    .unwrap();
                let key_set = self.lib.symbol::<FnGtifKeySet>("GTIFKeySet").unwrap();
                let set_ver = self
                    .lib
                    .symbol::<FnGtifSetVersionNumbers>("GTIFSetVersionNumbers")
                    .unwrap();

                let st = st_create();
                let g = new_gtif(st);
                let ([ver, rev_maj, rev_min], _) = gtif.directory_info();
                if ver != 1 || rev_maj != 1 || rev_min != 0 {
                    set_ver(g, ver as c_short, rev_maj as c_short, rev_min as c_short);
                }
                for (key, val) in gtif.keys() {
                    let k = c_int::from(key);
                    match val {
                        GeoKeyValue::Short(v) => {
                            if v.len() == 1 {
                                key_set(g, k, 2 /* TYPE_SHORT */, 1, c_int::from(v[0]));
                            } else {
                                key_set(g, k, 2, v.len() as c_int, v.as_ptr());
                            }
                        }
                        GeoKeyValue::Double(v) => {
                            if v.len() == 1 {
                                key_set(g, k, 7 /* TYPE_DOUBLE */, 1, v[0]);
                            } else {
                                key_set(g, k, 7, v.len() as c_int, v.as_ptr());
                            }
                        }
                        GeoKeyValue::Ascii(b) => {
                            let cstr = CString::new(b.as_slice()).unwrap();
                            key_set(g, k, 5 /* TYPE_ASCII */, 0, cstr.as_ptr());
                        }
                    }
                }
                (st, g)
            }
        }

        fn free_c_gtif(&self, st: *mut c_void, g: *mut c_void) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let gtif_free = self.lib.symbol::<FnGtifFree>("GTIFFree").unwrap();
                let st_destroy = self.lib.symbol::<FnStDestroy>("ST_Destroy").unwrap();
                gtif_free(g);
                st_destroy(st);
            }
        }

        pub fn inspect_gtif(
            &self,
            gtif: &GeoTiff<'_>,
        ) -> (bool, CGtifDefn, String, String, String) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let get_defn = self.lib.symbol::<FnGtifGetDefn>("GTIFGetDefn").unwrap();
                let print_defn = self.lib.symbol::<FnGtifPrintDefn>("GTIFPrintDefn").unwrap();
                let print_defn_ex = self
                    .lib
                    .symbol::<FnGtifPrintDefnEx>("GTIFPrintDefnEx")
                    .unwrap();
                let get_p4 = self
                    .lib
                    .symbol::<FnGtifGetProj4Defn>("GTIFGetProj4Defn")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();

                let tmpfile = self.libc.symbol::<FnTmpfile>("tmpfile").unwrap();
                let rewind = self.libc.symbol::<FnRewind>("rewind").unwrap();
                let fread = self.libc.symbol::<FnFread>("fread").unwrap();
                let fclose = self.libc.symbol::<FnFclose>("fclose").unwrap();

                let (st, g) = self.build_c_gtif(gtif);
                let mut raw = MaybeUninit::<CGtifDefn>::zeroed();
                let ok = get_defn(g, raw.as_mut_ptr()) != 0;
                let cdefn = raw.assume_init();

                let capture = |is_ex: bool| -> String {
                    let f = tmpfile();
                    if is_ex {
                        print_defn_ex(g, &cdefn, f);
                    } else {
                        print_defn(&cdefn, f);
                    }
                    rewind(f);
                    let mut buf = vec![0u8; 8192];
                    let n = fread(buf.as_mut_ptr().cast(), 1, buf.len(), f);
                    fclose(f);
                    String::from_utf8_lossy(&buf[..n]).into_owned()
                };

                let printed = capture(false);
                let printed_ex = capture(true);

                let p4_ptr = get_p4(&cdefn);
                let p4 = if p4_ptr.is_null() {
                    String::new()
                } else {
                    let s = CStr::from_ptr(p4_ptr).to_string_lossy().into_owned();
                    free_mem(p4_ptr.cast());
                    s
                };

                self.free_c_gtif(st, g);
                (ok, cdefn, printed, printed_ex, p4)
            }
        }

        pub fn set_from_proj4(&self, proj4: &str) -> (bool, Option<CGtifDefn>) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let st_create = self.lib.symbol::<FnStCreate>("ST_Create").unwrap();
                let new_gtif = self
                    .lib
                    .symbol::<FnGtifNewSimpleTags>("GTIFNewSimpleTags")
                    .unwrap();
                let set_p4 = self
                    .lib
                    .symbol::<FnGtifSetFromProj4>("GTIFSetFromProj4")
                    .unwrap();
                let get_defn = self.lib.symbol::<FnGtifGetDefn>("GTIFGetDefn").unwrap();

                let st = st_create();
                let g = new_gtif(st);
                let cstr = CString::new(proj4).unwrap();
                let ok = set_p4(g, cstr.as_ptr()) != 0;
                let defn = if ok {
                    let mut raw = MaybeUninit::<CGtifDefn>::zeroed();
                    get_defn(g, raw.as_mut_ptr());
                    Some(raw.assume_init())
                } else {
                    None
                };
                self.free_c_gtif(st, g);
                (ok, defn)
            }
        }

        pub fn proj4_transform_pair(
            &self,
            gtif: &GeoTiff<'_>,
            lon: f64,
            lat: f64,
        ) -> (bool, (f64, f64), bool, (f64, f64)) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let get_defn = self.lib.symbol::<FnGtifGetDefn>("GTIFGetDefn").unwrap();
                let fwd = self
                    .lib
                    .symbol::<FnGtifProj4FromLatLong>("GTIFProj4FromLatLong")
                    .unwrap();
                let inv = self
                    .lib
                    .symbol::<FnGtifProj4ToLatLong>("GTIFProj4ToLatLong")
                    .unwrap();
                let (st, g) = self.build_c_gtif(gtif);
                let mut raw = MaybeUninit::<CGtifDefn>::zeroed();
                get_defn(g, raw.as_mut_ptr());
                let d = raw.assume_init();
                let mut x = lon;
                let mut y = lat;
                let ok1 = fwd(&d, 1, &mut x, &mut y) != 0;
                let (px, py) = (x, y);
                let ok2 = inv(&d, 1, &mut x, &mut y) != 0;
                self.free_c_gtif(st, g);
                (ok1, (px, py), ok2, (x, y))
            }
        }

        pub fn get_uom_length(&self, code: i32) -> Option<(String, f64)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetUomLengthInfo>("GTIFGetUOMLengthInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut val = 0.0;
                if f(code, &mut ptr, &mut val) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, val))
            }
        }

        pub fn get_uom_angle(&self, code: i32) -> Option<(String, f64)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetUomAngleInfo>("GTIFGetUOMAngleInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut val = 0.0;
                if f(code, &mut ptr, &mut val) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, val))
            }
        }

        pub fn get_pm(&self, code: i32) -> Option<(String, f64)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self.lib.symbol::<FnGtifGetPmInfo>("GTIFGetPMInfo").unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut off = 0.0;
                if f(code, &mut ptr, &mut off) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, off))
            }
        }

        pub fn get_ellipsoid(&self, code: i32) -> Option<(String, f64, f64)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetEllipsoidInfo>("GTIFGetEllipsoidInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut a = 0.0;
                let mut b = 0.0;
                if f(code, &mut ptr, &mut a, &mut b) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, a, b))
            }
        }

        pub fn get_datum(&self, code: i32) -> Option<(String, i16)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetDatumInfo>("GTIFGetDatumInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut ell: c_short = -1;
                if f(code, &mut ptr, &mut ell) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, ell))
            }
        }

        pub fn get_gcs(&self, code: i32) -> Option<(String, i16, i16, i16)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetGcsInfo>("GTIFGetGCSInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut d: c_short = -1;
                let mut pm: c_short = -1;
                let mut uom: c_short = -1;
                if f(code, &mut ptr, &mut d, &mut pm, &mut uom) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, d, pm, uom))
            }
        }

        pub fn get_proj_trf(&self, code: i32) -> Option<(String, i16, [f64; 7])> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetProjTrfInfo>("GTIFGetProjTRFInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut m: c_short = -1;
                let mut parms = [0.0f64; 7];
                if f(code, &mut ptr, &mut m, parms.as_mut_ptr()) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, m, parms))
            }
        }

        pub fn get_pcs(&self, code: i32) -> Option<(String, i16, i16, i16)> {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifGetPcsInfo>("GTIFGetPCSInfo")
                    .unwrap();
                let free_mem = self
                    .lib
                    .symbol::<FnGtifFreeMemory>("GTIFFreeMemory")
                    .unwrap();
                let mut ptr: *mut c_char = core::ptr::null_mut();
                let mut op: c_short = -1;
                let mut uom: c_short = -1;
                let mut gcs: c_short = -1;
                if f(code, &mut ptr, &mut op, &mut uom, &mut gcs) == 0 {
                    return None;
                }
                let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
                free_mem(ptr.cast());
                Some((s, op, uom, gcs))
            }
        }

        pub fn angle_to_dd(&self, angle: f64, uom: i32) -> f64 {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self.lib.symbol::<FnGtifAngleToDd>("GTIFAngleToDD").unwrap();
                f(angle, uom)
            }
        }

        pub fn angle_str_to_dd(&self, s: &str, uom: i32) -> f64 {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifAngleStringToDd>("GTIFAngleStringToDD")
                    .unwrap();
                let cs = CString::new(s).unwrap();
                f(cs.as_ptr(), uom)
            }
        }

        pub fn dec_to_dms(&self, angle: f64, axis: &str, prec: i32) -> String {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self.lib.symbol::<FnGtifDecToDms>("GTIFDecToDMS").unwrap();
                let ca = CString::new(axis).unwrap();
                let p = f(angle, ca.as_ptr(), prec);
                if p.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            }
        }

        pub fn pcs_to_map_sys(&self, pcs: i32) -> (i32, i32, i32) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifPcsToMapSys>("GTIFPCSToMapSys")
                    .unwrap();
                let mut d = 32767;
                let mut z = 32767;
                let ms = f(pcs, &mut d, &mut z);
                (ms, d, z)
            }
        }

        pub fn proj_to_map_sys(&self, proj: i32) -> (i32, i32) {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifProjToMapSys>("GTIFProjToMapSys")
                    .unwrap();
                let mut z = 32767;
                let ms = f(proj, &mut z);
                (ms, z)
            }
        }

        pub fn map_sys_to_pcs(&self, ms: i32, dat: i32, zone: i32) -> i32 {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifMapSysToPcs>("GTIFMapSysToPCS")
                    .unwrap();
                f(ms, dat, zone)
            }
        }

        pub fn map_sys_to_proj(&self, ms: i32, zone: i32) -> i32 {
            // SAFETY: Valid libgeotiff/SimpleTags C handles, C strings, and initialized out-pointers.
            unsafe {
                let f = self
                    .lib
                    .symbol::<FnGtifMapSysToProj>("GTIFMapSysToProj")
                    .unwrap();
                f(ms, zone)
            }
        }
    }

    pub fn assert_defn_matches(label: &str, r: &GtifDefn, c: &CGtifDefn) {
        let approx = |a: f64, b: f64, tol: f64, field: &str| {
            let diff = (a - b).abs();
            let scale = a.abs().max(b.abs()).max(1.0);
            assert!(
                diff <= tol * scale,
                "[{label}] {field} mismatch: rust={a} vs c={b}"
            );
        };
        assert_eq!(r.defn_set, c.defn_set != 0, "[{label}] DefnSet");
        assert_eq!(r.model, i32::from(c.model), "[{label}] Model");
        assert_eq!(r.pcs, i32::from(c.pcs), "[{label}] PCS");
        assert_eq!(r.gcs, i32::from(c.gcs), "[{label}] GCS");
        assert_eq!(r.uom_length, i32::from(c.uom_length), "[{label}] UOMLength");
        approx(
            r.uom_length_in_meters,
            c.uom_length_in_meters,
            1e-11,
            "UOMLengthInMeters",
        );
        assert_eq!(r.uom_angle, i32::from(c.uom_angle), "[{label}] UOMAngle");
        approx(
            r.uom_angle_in_degrees,
            c.uom_angle_in_degrees,
            1e-11,
            "UOMAngleInDegrees",
        );
        assert_eq!(r.datum, i32::from(c.datum), "[{label}] Datum");
        assert_eq!(r.pm, i32::from(c.pm), "[{label}] PM");
        approx(
            r.pm_long_to_greenwich,
            c.pm_long_to_greenwich,
            1e-10,
            "PMLongToGreenwich",
        );
        assert_eq!(r.ellipsoid, i32::from(c.ellipsoid), "[{label}] Ellipsoid");
        approx(r.semi_major, c.semi_major, 1e-9, "SemiMajor");
        approx(r.semi_minor, c.semi_minor, 1e-9, "SemiMinor");
        assert_eq!(
            r.towgs84_count, c.towgs84_count as usize,
            "[{label}] TOWGS84Count"
        );
        for i in 0..7 {
            approx(r.towgs84[i], c.towgs84[i], 1e-12, &format!("TOWGS84[{i}]"));
        }
        assert_eq!(r.proj_code, i32::from(c.proj_code), "[{label}] ProjCode");
        assert_eq!(
            r.projection,
            i32::from(c.projection),
            "[{label}] Projection"
        );
        assert_eq!(
            r.ct_projection,
            i32::from(c.ct_projection),
            "[{label}] CTProjection"
        );
        assert_eq!(r.map_sys, i32::from(c.map_sys), "[{label}] MapSys");
        assert_eq!(r.zone, c.zone, "[{label}] Zone");
        assert_eq!(r.n_parms, c.n_parms as usize, "[{label}] nParms");
        for i in 0..10 {
            assert_eq!(
                i32::from(r.proj_parm_id[i]),
                c.proj_parm_id[i],
                "[{label}] ProjParmId[{i}]"
            );
            approx(
                r.proj_parm[i],
                c.proj_parm[i],
                1e-9,
                &format!("ProjParm[{i}]"),
            );
        }
    }
}

use c_oracle::{Oracle, assert_defn_matches};
use libgeotiff_core::dict::{KV_USER_DEFINED, key_ids};
use libgeotiff_core::normalize::{
    MAPSYS_STATE_PLANE_27, MAPSYS_STATE_PLANE_83, MAPSYS_UTM_NORTH, MAPSYS_UTM_SOUTH,
    gtif_angle_string_to_dd, gtif_angle_to_dd, gtif_dec_to_dms, gtif_get_datum_info, gtif_get_defn,
    gtif_get_ellipsoid_info, gtif_get_gcs_info, gtif_get_pcs_info, gtif_get_pm_info,
    gtif_get_proj_trf_info, gtif_get_proj4_defn, gtif_get_uom_angle_info, gtif_get_uom_length_info,
    gtif_map_sys_to_pcs, gtif_map_sys_to_proj, gtif_pcs_to_map_sys, gtif_print_defn,
    gtif_print_defn_ex, gtif_proj_to_map_sys, gtif_proj4_from_latlong, gtif_proj4_to_latlong,
    gtif_set_from_proj4,
};
use libgeotiff_core::{GeoTiff, SimpleTags};

fn new_gtif() -> GeoTiff<'static> {
    GeoTiff::new(SimpleTags::create()).unwrap()
}

fn check_variant(oracle: &Oracle, label: &str, gtif: &GeoTiff<'_>) {
    let (_, cdefn, cprint, cprint_ex, cp4) = oracle.inspect_gtif(gtif);
    let rdefn = gtif_get_defn(gtif);
    assert_defn_matches(label, &rdefn, &cdefn);
    let rprint = gtif_print_defn(&rdefn);
    assert_eq!(rprint, cprint, "[{label}] GTIFPrintDefn mismatch");
    let rprint_ex = gtif_print_defn_ex(Some(gtif), &rdefn);
    assert_eq!(rprint_ex, cprint_ex, "[{label}] GTIFPrintDefnEx mismatch");
    let rp4 = gtif_get_proj4_defn(&rdefn);
    assert_eq!(rp4, cp4, "[{label}] GTIFGetProj4Defn mismatch");
}

#[test]
fn diff_oracle_550_plus_geotiff_variants() {
    let oracle = Oracle::open();
    let mut variant_count = 0usize;

    // 1. Empty directory
    {
        let g = new_gtif();
        check_variant(&oracle, "empty", &g);
        variant_count += 1;
    }

    // 2. All 60 WGS 84 UTM North zones (32601..=32660) + 60 South zones (32701..=32760)
    for pcs in (32601..=32660).chain(32701..=32760) {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, pcs)
            .unwrap();
        check_variant(&oracle, &format!("pcs_{pcs}"), &g);
        variant_count += 1;
    }

    // 3. NAD27 UTM (26703..=26722), NAD83 UTM (26903..=26923), WGS72 UTM N (32201..=32230), WGS72BE (32401..=32415)
    for pcs in (26703..=26722)
        .chain(26903..=26923)
        .chain(32201..=32230)
        .chain(32401..=32415)
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, pcs)
            .unwrap();
        check_variant(&oracle, &format!("utm_pcs_{pcs}"), &g);
        variant_count += 1;
    }

    // 4. Exhaustive State Plane NAD27 (26729..=26798, 32001..=32059 valid EPSG, 2204, 2205) & NAD83 (26929..=26998, 32100..=32161)
    let mut sp_codes: Vec<u16> = Vec::new();
    for code in (26729..=26798)
        .chain(26929..=26998)
        .chain(32001..=32059)
        .chain(32100..=32161)
        .chain([2204, 2205, 2227])
    {
        if oracle.get_pcs(i32::from(code)).is_some() {
            sp_codes.push(code);
        }
    }
    for pcs in sp_codes {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, pcs)
            .unwrap();
        check_variant(&oracle, &format!("sp_{pcs}"), &g);
        variant_count += 1;
    }

    // 5. Diverse EPSG Projected CRSs across projection methods
    let method_pcs: &[u16] = &[
        2000, 2036, 2046, 2056, 2062, 2066, 2138, 2154, 2163, 27700, 27200, 28992, 2934, 2964,
        3005, 3031, 3035, 3078, 3388, 3410, 3413, 3785, 3786, 3857, 3995, 4087, 4088, 5041, 5070,
        5472, 6933, 8441, 9549, 27701, 31300, 31370, 32663,
        // Non-degree (grad) EPSG PCSs: NTF Paris Lambert, Tunisia, Morocco, Levant, Madagascar Laborde
        22391, 22392, 22780, 26191, 26192, 26193, 26194, 26195, 27500, 27561, 27562, 27563, 27564,
        27571, 27572, 27573, 27574, 29702,
        // S2-T09 Re-Review #1 regression PCSs: exact degree 9102/9122, method 9816, ellipsoid 7034 (clrk80)
        2057, 8065, 22300, 24100, 29871, 29872, 29873,
    ];
    for &pcs in method_pcs {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, pcs)
            .unwrap();
        check_variant(&oracle, &format!("method_pcs_{pcs}"), &g);
        variant_count += 1;
    }

    // 6. Geographic & Geocentric CRSs + OGC 1.1 header variants
    for &gcs in &[
        4030, 4150, 4171, 4267, 4269, 4277, 4289, 4322, 4324, 4326, 4807, 4979,
    ] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, gcs).unwrap();
        check_variant(&oracle, &format!("gcs_{gcs}"), &g);
        variant_count += 1;
    }
    // Geocentric 4978
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 3).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4978)
            .unwrap();
        check_variant(&oracle, "geocentric_4978", &g);
        variant_count += 1;
    }
    // Omitted ModelType with GCS
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        check_variant(&oracle, "no_model_gcs4326", &g);
        variant_count += 1;
    }
    // OGC GeoTIFF 1.1 version (1, 1, 1)
    {
        let mut g = new_gtif();
        g.set_version_1_1().unwrap();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, 32610)
            .unwrap();
        check_variant(&oracle, "ogc_1_1_32610", &g);
        variant_count += 1;
    }

    // 7. All 29 CT_* codes (1..=28, 9815) explicitly constructed + parameter aliases
    let all_cts: &[u16] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 9815,
    ];
    for &ct in all_cts {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, ct).unwrap();
        g.key_set_double(key_ids::ProjNatOriginLatGeoKey, 12.5)
            .unwrap();
        g.key_set_double(key_ids::ProjNatOriginLongGeoKey, -45.25)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterLatGeoKey, 35.0)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterLongGeoKey, 15.0)
            .unwrap();
        g.key_set_double(key_ids::ProjStdParallel1GeoKey, 25.0)
            .unwrap();
        g.key_set_double(key_ids::ProjStdParallel2GeoKey, 50.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseOriginLatGeoKey, 20.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseOriginLongGeoKey, -90.0)
            .unwrap();
        g.key_set_double(key_ids::ProjScaleAtNatOriginGeoKey, 0.9996)
            .unwrap();
        g.key_set_double(key_ids::ProjScaleAtCenterGeoKey, 0.9995)
            .unwrap();
        g.key_set_double(key_ids::ProjAzimuthAngleGeoKey, 33.5)
            .unwrap();
        g.key_set_double(key_ids::ProjRectifiedGridAngleGeoKey, 34.0)
            .unwrap();
        g.key_set_double(key_ids::ProjStraightVertPoleLongGeoKey, -10.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseEastingGeoKey, 500_000.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseNorthingGeoKey, 1_000_000.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseOriginEastingGeoKey, 200.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseOriginNorthingGeoKey, 300.0)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterEastingGeoKey, 400.0)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterNorthingGeoKey, 500.0)
            .unwrap();
        check_variant(&oracle, &format!("explicit_ct_{ct}"), &g);
        variant_count += 1;
    }

    // 7b. Minimal explicit CTs omitting optional scale/std_parallel1/rect_grid_angle (S2-T09-CONF-W3C-002/003)
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, 7).unwrap();
        g.key_set_double(key_ids::ProjNatOriginLatGeoKey, 30.0)
            .unwrap();
        g.key_set_double(key_ids::ProjNatOriginLongGeoKey, -90.0)
            .unwrap();
        check_variant(&oracle, "explicit_ct_7_no_sp1_no_scale", &g);
        variant_count += 1;

        let mut g_sp1 = new_gtif();
        g_sp1.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g_sp1
            .key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g_sp1
            .key_set_short(key_ids::ProjCoordTransGeoKey, 7)
            .unwrap();
        g_sp1
            .key_set_double(key_ids::ProjNatOriginLongGeoKey, -90.0)
            .unwrap();
        g_sp1
            .key_set_double(key_ids::ProjStdParallel1GeoKey, 20.0)
            .unwrap();
        check_variant(&oracle, "explicit_ct_7_sp1_no_scale", &g_sp1);
        variant_count += 1;
    }
    for &ct in &[18_u16, 22] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, ct).unwrap();
        g.key_set_double(key_ids::ProjNatOriginLatGeoKey, 10.0)
            .unwrap();
        g.key_set_double(key_ids::ProjNatOriginLongGeoKey, 20.0)
            .unwrap();
        check_variant(&oracle, &format!("explicit_ct_{ct}_no_scale"), &g);
        variant_count += 1;
    }
    for &ct in &[3_u16, 9815] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, ct).unwrap();
        g.key_set_double(key_ids::ProjCenterLatGeoKey, 45.0)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterLongGeoKey, -90.0)
            .unwrap();
        g.key_set_double(key_ids::ProjAzimuthAngleGeoKey, 30.0)
            .unwrap();
        check_variant(&oracle, &format!("explicit_ct_{ct}_no_rect_grid"), &g);
        variant_count += 1;
    }

    // 8. libgeotiff 1.7.3+ angular unit conversion rule across all angular UOMs & CTs
    let angular_uoms: &[(u16, f64)] = &[
        (9101, 0.5),
        (9102, 35.0),
        (9103, 1800.0),
        (9104, 36000.0),
        (9105, 50.0),
        (9106, 40.0),
        (9107, 25.0),
        (9108, 25.0),
        (9109, 500_000.0),
        (9110, 45.3015),
        (9112, 100.0),
        (9114, 400.0),
        (9122, 30.0),
        (KV_USER_DEFINED, 22.5),
    ];
    for &(ang_uom, v) in angular_uoms {
        for &ct in &[1_u16, 3, 7, 8, 11, 15, 17, 28, 9815] {
            let mut g = new_gtif();
            g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
            g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
                .unwrap();
            g.key_set_short(key_ids::GeogAngularUnitsGeoKey, ang_uom)
                .unwrap();
            g.key_set_short(key_ids::ProjCoordTransGeoKey, ct).unwrap();
            g.key_set_double(key_ids::ProjNatOriginLatGeoKey, v)
                .unwrap();
            g.key_set_double(key_ids::ProjNatOriginLongGeoKey, -v)
                .unwrap();
            g.key_set_double(key_ids::ProjCenterLatGeoKey, v).unwrap();
            g.key_set_double(key_ids::ProjCenterLongGeoKey, -v).unwrap();
            g.key_set_double(key_ids::ProjFalseOriginLatGeoKey, v)
                .unwrap();
            g.key_set_double(key_ids::ProjFalseOriginLongGeoKey, -v)
                .unwrap();
            g.key_set_double(key_ids::ProjStdParallel1GeoKey, v * 0.5)
                .unwrap();
            g.key_set_double(key_ids::ProjStdParallel2GeoKey, v * 0.75)
                .unwrap();
            g.key_set_double(key_ids::ProjAzimuthAngleGeoKey, v * 0.25)
                .unwrap();
            g.key_set_double(key_ids::ProjRectifiedGridAngleGeoKey, v * 0.25)
                .unwrap();
            g.key_set_double(key_ids::ProjStraightVertPoleLongGeoKey, -v)
                .unwrap();
            g.key_set_double(key_ids::ProjFalseEastingGeoKey, 1000.0)
                .unwrap();
            g.key_set_double(key_ids::ProjFalseNorthingGeoKey, 2000.0)
                .unwrap();
            check_variant(&oracle, &format!("ang_{ang_uom}_ct_{ct}"), &g);
            variant_count += 1;
        }
    }

    // 9. Linear unit overrides (standard + custom ProjLinearUnitSizeGeoKey) + ProjectionGeoKey + overrides
    for &lin_uom in &[9001_u16, 9002, 9003, 9005, 9014, 9036] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, 24).unwrap();
        g.key_set_short(key_ids::ProjLinearUnitsGeoKey, lin_uom)
            .unwrap();
        g.key_set_double(key_ids::ProjCenterLongGeoKey, 15.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseEastingGeoKey, 500.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseNorthingGeoKey, 600.0)
            .unwrap();
        check_variant(&oracle, &format!("lin_uom_{lin_uom}"), &g);
        variant_count += 1;
    }
    for &scale_m in &[0.1, 0.5, 2.5, 1000.0] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjLinearUnitsGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_double(key_ids::ProjLinearUnitSizeGeoKey, scale_m)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseEastingGeoKey, 100.0)
            .unwrap();
        check_variant(&oracle, &format!("lin_size_{scale_m}"), &g);
        variant_count += 1;
    }
    // ProjectionGeoKey 16010 without vs with CT override
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::GeogAngularUnitsGeoKey, 9105)
            .unwrap();
        g.key_set_short(key_ids::ProjectionGeoKey, 16010).unwrap();
        g.key_set_double(key_ids::ProjNatOriginLongGeoKey, 100.0)
            .unwrap();
        check_variant(&oracle, "proj16010_no_ct", &g);
        variant_count += 1;

        g.key_set_short(key_ids::ProjCoordTransGeoKey, 1).unwrap();
        check_variant(&oracle, "proj16010_with_ct", &g);
        variant_count += 1;
    }

    // 10. Custom Datum / Ellipsoid (a+b, a+invf, a only) / PM / TOWGS84(3 & 7) / PolarS south
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_short(key_ids::GeogGeodeticDatumGeoKey, 6326)
            .unwrap();
        g.key_set_short(key_ids::GeogEllipsoidGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_double(key_ids::GeogSemiMajorAxisGeoKey, 6_378_137.0)
            .unwrap();
        g.key_set_double(key_ids::GeogInvFlatteningGeoKey, 298.257_223_563)
            .unwrap();
        g.key_set_short(key_ids::GeogPrimeMeridianGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_short(key_ids::GeogAngularUnitsGeoKey, 9105)
            .unwrap();
        g.key_set_double(key_ids::GeogPrimeMeridianLongGeoKey, 10.0)
            .unwrap();
        g.key_set_doubles(
            key_ids::GeogTOWGS84GeoKey,
            &[1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 1.5],
        )
        .unwrap();
        check_variant(&oracle, "custom_geog_tow7_invf_pm", &g);
        variant_count += 1;
    }
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_short(key_ids::GeogEllipsoidGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_double(key_ids::GeogSemiMajorAxisGeoKey, 6_371_000.0)
            .unwrap();
        g.key_set_doubles(key_ids::GeogTOWGS84GeoKey, &[10.0, -20.0, 30.0])
            .unwrap();
        check_variant(&oracle, "custom_sphere_tow3", &g);
        variant_count += 1;
    }
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, 32610)
            .unwrap();
        g.key_set_short(key_ids::GeogEllipsoidGeoKey, KV_USER_DEFINED)
            .unwrap();
        g.key_set_double(key_ids::GeogSemiMajorAxisGeoKey, 6_370_000.0)
            .unwrap();
        g.key_set_double(key_ids::GeogSemiMinorAxisGeoKey, 6_350_000.0)
            .unwrap();
        check_variant(&oracle, "pcs32610_custom_ell", &g);
        variant_count += 1;
    }
    {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, 15).unwrap();
        g.key_set_double(key_ids::ProjNatOriginLatGeoKey, -71.0)
            .unwrap();
        g.key_set_double(key_ids::ProjStraightVertPoleLongGeoKey, 10.0)
            .unwrap();
        g.key_set_double(key_ids::ProjScaleAtNatOriginGeoKey, 1.0)
            .unwrap();
        check_variant(&oracle, "polar_south_explicit", &g);
        variant_count += 1;
    }

    assert!(
        variant_count >= 500,
        "expected >= 500 distinct GeoTIFF variants, ran {variant_count}"
    );
}

#[test]
fn diff_oracle_exhaustive_mapsys_0_to_65535() {
    let oracle = Oracle::open();
    for code in 0..=65535 {
        assert_eq!(
            gtif_pcs_to_map_sys(code),
            oracle.pcs_to_map_sys(code),
            "GTIFPCSToMapSys mismatch for {code}"
        );
        assert_eq!(
            gtif_proj_to_map_sys(code),
            oracle.proj_to_map_sys(code),
            "GTIFProjToMapSys mismatch for {code}"
        );
    }

    for &ms in &[
        MAPSYS_UTM_NORTH,
        MAPSYS_UTM_SOUTH,
        MAPSYS_STATE_PLANE_27,
        MAPSYS_STATE_PLANE_83,
        0,
        32767,
    ] {
        for zone in (-1..=65).chain([101, 403, 1601, 1900, 3601, 4100, 5101, 5201, 5302]) {
            assert_eq!(
                gtif_map_sys_to_proj(ms, zone),
                oracle.map_sys_to_proj(ms, zone),
                "GTIFMapSysToProj({ms}, {zone})"
            );
            for &dat in &[4267, 4269, 4322, 4324, 4326, 6326, 32767] {
                assert_eq!(
                    gtif_map_sys_to_pcs(ms, dat, zone),
                    oracle.map_sys_to_pcs(ms, dat, zone),
                    "GTIFMapSysToPCS({ms}, {dat}, {zone})"
                );
            }
        }
    }
}

#[test]
fn diff_oracle_info_helpers() {
    let oracle = Oracle::open();
    for u in [
        9001, 9002, 9003, 9004, 9005, 9006, 9014, 9036, 9102, 9122, 0, 32767, 65000,
    ] {
        let r = gtif_get_uom_length_info(u).ok();
        let c = oracle.get_uom_length(i32::from(u));
        assert_eq!(r.is_some(), c.is_some(), "UOMLength {u}");
        if let (Some(ri), Some((cn, cf))) = (r, c) {
            assert_eq!(ri.uom_name, cn);
            assert!((ri.in_meters - cf).abs() < 1e-12);
        }
    }
    for u in [
        9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108, 9109, 9110, 9111, 9112, 9113, 9114, 9122,
        9001, 0, 32767,
    ] {
        let r = gtif_get_uom_angle_info(u).ok();
        let c = oracle.get_uom_angle(i32::from(u));
        assert_eq!(r.is_some(), c.is_some(), "UOMAngle {u}");
        if let (Some(ri), Some((cn, cf))) = (r, c) {
            assert_eq!(ri.uom_name, cn, "UOMAngle name {u}");
            assert!((ri.in_degrees - cf).abs() < 1e-12, "UOMAngle factor {u}");
        }
    }
    for pm in [
        8901, 8902, 8903, 8905, 8909, 8913, 8914, 1026, 0, 32767, 65000,
    ] {
        let r = gtif_get_pm_info(pm).ok();
        let c = oracle.get_pm(i32::from(pm));
        assert_eq!(r.is_some(), c.is_some(), "PM {pm}");
        if let (Some(ri), Some((cn, off))) = (r, c) {
            assert_eq!(ri.pm_name, cn);
            assert!((ri.offset_deg - off).abs() < 1e-11);
        }
    }
    for ell in [
        7001, 7004, 7007, 7008, 7011, 7019, 7022, 7030, 7035, 7043, 7048, 7059, 0, 32767,
    ] {
        let r = gtif_get_ellipsoid_info(ell).ok();
        let c = oracle.get_ellipsoid(i32::from(ell));
        assert_eq!(r.is_some(), c.is_some(), "Ellipsoid {ell}");
        if let (Some(ri), Some((cn, a, b))) = (r, c) {
            assert_eq!(ri.ellipsoid_name, cn);
            assert!((ri.semi_major_m - a).abs() < 1e-7);
            assert!((ri.semi_minor_m - b).abs() < 1e-7);
        }
    }
    for dat in [6030, 6035, 6150, 6267, 6269, 6277, 6326, 6807, 0, 32767] {
        let r = gtif_get_datum_info(dat).ok();
        let c = oracle.get_datum(i32::from(dat));
        assert_eq!(r.is_some(), c.is_some(), "Datum {dat}");
        if let (Some(ri), Some((cn, ell))) = (r, c) {
            assert_eq!(ri.datum_name, cn);
            assert_eq!(i16::try_from(ri.ellipsoid_code).unwrap(), ell);
        }
    }
    for gcs in [
        4030, 4150, 4171, 4267, 4269, 4277, 4326, 4807, 4978, 4979, 0, 32767,
    ] {
        let r = gtif_get_gcs_info(gcs).ok();
        let c = oracle.get_gcs(i32::from(gcs));
        assert_eq!(r.is_some(), c.is_some(), "GCS {gcs}");
        if let (Some(ri), Some((cn, cd, cpm, cuom))) = (r, c) {
            assert_eq!(ri.gcs_name, cn);
            assert_eq!(ri.datum_code.cast_signed(), cd);
            assert_eq!(ri.pm_code.cast_signed(), cpm);
            assert_eq!(ri.uom_angle_code.cast_signed(), cuom);
        }
    }
    for trf in [
        3856, 5068, 5471, 8440, 10403, 15020, 15309, 16010, 16110, 18085, 19847, 19865, 19884,
        19914, 19916, 19917, 19924, 19941, 19944, 19950, 19968, 19986, 19992, 0, 32767,
    ] {
        let r = gtif_get_proj_trf_info(trf).ok();
        let c = oracle.get_proj_trf(i32::from(trf));
        assert_eq!(r.is_some(), c.is_some(), "ProjTRF {trf}");
        if let (Some(ri), Some((cn, cm, cp))) = (r, c) {
            assert_eq!(ri.proj_name, cn, "TRF name {trf}");
            assert_eq!(ri.proj_method.cast_signed(), cm, "TRF method {trf}");
            for (i, (&rp, &cpv)) in ri.parms.iter().zip(cp.iter()).enumerate() {
                assert!((rp - cpv).abs() < 1e-8, "TRF {trf} parm[{i}]");
            }
        }
    }
    for pcs in [
        2227, 26743, 27700, 3031, 32610, 32710, 3857, 4326, 5514, 6200, 6933, 27701, 0, 32767,
    ] {
        let r = gtif_get_pcs_info(pcs).ok();
        let c = oracle.get_pcs(i32::from(pcs));
        assert_eq!(r.is_some(), c.is_some(), "PCS {pcs}");
        if let (Some(ri), Some((cn, cop, cuom, cgcs))) = (r, c) {
            assert_eq!(ri.pcs_name, cn);
            assert_eq!(ri.proj_trf_code.cast_signed(), cop);
            assert_eq!(ri.uom_length_code.cast_signed(), cuom);
            assert_eq!(ri.gcs_code.cast_signed(), cgcs);
        }
    }
}

#[test]
fn diff_oracle_angles_and_dms() {
    let oracle = Oracle::open();
    for &uom in &[
        9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108, 9109, 9112, 9114, 9122, 32767, 0,
    ] {
        for &val in &[0.0, 1.0, 45.3015, -45.3015, -120.3015] {
            let r = gtif_angle_to_dd(val, uom);
            let c = oracle.angle_to_dd(val, uom);
            assert!(
                (r - c).abs() < 1e-11,
                "AngleToDD({val}, {uom}): r={r} vs c={c}"
            );
        }
    }
    // EPSG:9110: libgeotiff 1.7.4 matches positive and <= -100, and has a documented bug for (-100..0).
    assert!((gtif_angle_to_dd(45.3015, 9110) - oracle.angle_to_dd(45.3015, 9110)).abs() < 1e-12);
    assert!(
        (gtif_angle_to_dd(-120.3015, 9110) - oracle.angle_to_dd(-120.3015, 9110)).abs() < 1e-12
    );
    // Rust fixes upstream libgeotiff 1.7.4 bug dropping sign on -45.3015:
    assert!((gtif_angle_to_dd(-45.3015, 9110) - (-45.504_166_666_666_67)).abs() < 1e-12);
    assert!(oracle.angle_to_dd(-45.3015, 9110) > 0.0);

    for s in ["-12.345", "123.3015", "000102.5", "bad", ""] {
        for &uom in &[9101, 9102, 9105, 9110] {
            let r = gtif_angle_string_to_dd(s, uom);
            let c = oracle.angle_str_to_dd(s, uom);
            assert!(
                (r - c).abs() < 1e-10,
                "AngleStrToDD({s:?}, {uom}): r={r} vs c={c}"
            );
        }
    }
    // Scientific notation and non-numeric DMS suffixes parsed via strtod prefix (for non-9110);
    // note libgeotiff 1.7.4 parses under 9110 via atoi + strchr('.') ("123d30'15.5\"W" -> 123.5, "1e2" -> 1).
    for s in ["  1e2", "123d30'15.5\"W"] {
        for &uom in &[9101, 9102, 9105] {
            let r = gtif_angle_string_to_dd(s, uom);
            let c = oracle.angle_str_to_dd(s, uom);
            assert!((r - c).abs() < 1e-10);
        }
    }

    for &ang in &[
        0.0,
        45.5,
        -45.5,
        122.999_999_9,
        -122.999_999_9,
        0.0001,
        -0.0001,
        365.25,
    ] {
        for axis in ["Lat", "Long"] {
            for prec in 0..=4 {
                assert_eq!(
                    gtif_dec_to_dms(ang, axis, prec),
                    oracle.dec_to_dms(ang, axis, i32::try_from(prec).unwrap()),
                    "DecToDMS({ang}, {axis}, {prec})"
                );
            }
        }
    }
}

#[test]
fn diff_oracle_set_from_proj4_and_transforms() {
    let oracle = Oracle::open();
    let proj4_cases = [
        ("+proj=longlat +datum=WGS84 +no_defs", true),
        ("+proj=latlong +ellps=clrk66", true),
        ("+proj=longlat +a=6378137 +rf=298.257223563", true),
        ("+proj=longlat +a=6378137 +b=6356752.31424518", true),
        ("+proj=utm +zone=10 +datum=WGS84", true),
        ("+proj=utm +zone=10 +south +datum=WGS84", true),
        ("+proj=utm +zone=15 +datum=NAD83", true),
        ("+proj=utm +zone=15 +datum=NAD27", true),
        (
            "+proj=tmerc +lat_0=36.5 +lon_0=-120.5 +k=0.9999 +x_0=2000000 +y_0=500000 +datum=NAD83 +units=us-ft",
            true,
        ),
        (
            "+proj=tmerc +lat_0=0 +lon_0=15 +k=1 +x_0=500000 +y_0=0 +ellps=WGS84 +to_meter=0.5",
            true,
        ),
        (
            "+proj=tmerc +lat_0=0 +lon_0=9 +k=1 +x_0=500000 +y_0=0 +ellps=intl +units=ft",
            true,
        ),
        (
            "+proj=lcc +lat_1=38.4333333333333 +lat_2=37.0666666666667 +lat_0=36.5 +lon_0=-120.5 +x_0=2000000 +y_0=500000 +datum=NAD83 +units=m",
            true,
        ),
        (
            "+proj=lcc +lat_1=40 +lat_0=40 +lon_0=0 +k_0=0.998 +x_0=600000 +y_0=600000 +ellps=WGS84",
            true,
        ),
        (
            "+proj=lcc +lat_1=45 +lat_2=45 +lat_0=45 +lon_0=-100 +k_0=0.999 +x_0=100000 +y_0=200000 +datum=WGS84",
            true,
        ),
        (
            "+proj=lcc +lat_1=45 +lat_2=45 +lat_0=35 +lon_0=-100 +datum=WGS84",
            true,
        ),
        (
            "+proj=aea +lat_1=29.5 +lat_2=45.5 +lat_0=23 +lon_0=-96 +datum=NAD83",
            false,
        ),
    ];
    for &(p4, expect_ok) in &proj4_cases {
        let mut g = new_gtif();
        let rok = gtif_set_from_proj4(&mut g, p4).is_ok();
        let (cok, cdefn) = oracle.set_from_proj4(p4);
        assert_eq!(rok, expect_ok, "SetFromProj4 ok mismatch [{p4}]");
        assert_eq!(rok, cok, "SetFromProj4 oracle ok mismatch [{p4}]");
        if let Some(cd) = cdefn {
            let rdefn = gtif_get_defn(&g);
            assert_defn_matches(p4, &rdefn, &cd);
        }
    }

    // Coordinate transform comparison across diverse CRSs
    let xform_cases: &[(u16, f64, f64)] = &[
        (32610, -122.0, 37.5),
        (32710, -122.0, -37.5),
        (26943, -122.0, 37.5),
        (2964, -150.0, 60.0),
        (3857, -122.0, 37.5),
        (3031, 15.0, -75.0),
        (2056, 7.5, 47.0),
        (3035, 10.0, 52.0),
        (3078, -85.0, 45.0),
        (27700, -2.0, 52.0),
        (28992, 5.4, 52.2),
        (27200, 173.0, -41.0),
        (2066, -60.6, 11.2),
        (5472, -80.5, 8.5),
        (3410, 15.0, 20.0),
        (4087, 15.0, 20.0),
        (8441, 46.5, -19.0),
        (27572, 2.3522, 48.8566),
    ];
    for &(pcs, lon, lat) in xform_cases {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::ProjectedCSTypeGeoKey, pcs)
            .unwrap();
        let d = gtif_get_defn(&g);
        let mut pts = [(lon, lat)];
        gtif_proj4_from_latlong(&d, &mut pts).unwrap();
        let (cok1, cproj, cok2, cback) = oracle.proj4_transform_pair(&g, lon, lat);
        assert!(cok1 && cok2);
        assert!(
            (pts[0].0 - cproj.0).abs() < 1e-4 && (pts[0].1 - cproj.1).abs() < 1e-4,
            "PCS={pcs} fwd mismatch: rust={:?} vs c={:?}",
            pts[0],
            cproj
        );
        gtif_proj4_to_latlong(&d, &mut pts).unwrap();
        assert!(
            (pts[0].0 - cback.0).abs() < 1e-7 && (pts[0].1 - cback.1).abs() < 1e-7,
            "PCS={pcs} inv mismatch: rust={:?} vs c={:?}",
            pts[0],
            cback
        );
    }

    // Also Geographic & explicit +R_A CTs (Miller 20, VanDerGrinten 25)
    for &ct in &[20_u16, 25] {
        let mut g = new_gtif();
        g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
            .unwrap();
        g.key_set_short(key_ids::ProjCoordTransGeoKey, ct).unwrap();
        g.key_set_double(key_ids::ProjCenterLatGeoKey, 0.0).unwrap();
        g.key_set_double(key_ids::ProjCenterLongGeoKey, 10.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseEastingGeoKey, 100.0)
            .unwrap();
        g.key_set_double(key_ids::ProjFalseNorthingGeoKey, 200.0)
            .unwrap();
        let d = gtif_get_defn(&g);
        let mut pts = [(15.0, 25.0)];
        gtif_proj4_from_latlong(&d, &mut pts).unwrap();
        let (cok1, cproj, cok2, _) = oracle.proj4_transform_pair(&g, 15.0, 25.0);
        assert!(cok1 && cok2);
        assert!(
            (pts[0].0 - cproj.0).abs() < 1e-3 && (pts[0].1 - cproj.1).abs() < 1e-3,
            "CT={ct} +R_A fwd mismatch: rust={:?} vs c={:?}",
            pts[0],
            cproj
        );
        gtif_proj4_to_latlong(&d, &mut pts).unwrap();
        assert!((pts[0].0 - 15.0).abs() < 1e-7 && (pts[0].1 - 25.0).abs() < 1e-7);
    }
}
