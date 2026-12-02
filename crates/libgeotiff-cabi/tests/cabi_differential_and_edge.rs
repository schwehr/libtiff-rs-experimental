// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests against system `libgeotiff.so.5`, null/error/boundary coverage,
//! and FFI panic-containment (`catch_unwind`) verification.

// Tests directly call `unsafe extern "C"` FFI symbols and define `unsafe extern "C"` callbacks;
// every `unsafe` item/block carries an explicit `// SAFETY:` justification.
#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_short, c_uint, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use diff_harness::dynlib::DynLibrary;
use geotiff::abi_types::{
    CFile, CPLE_APP_DEFINED, CplErr, CplErrorHandler, GtErrorCallback, GtGetFunction,
    GtSetFunction, GtTypeFunction, GtifPrintMethod, GtifReadMethod, Gtiff, MAPSYS_UTM_NORTH,
    STT_ASCII, STT_DOUBLE, STT_SHORT, TagType, TagTypeRaw, Tiff, TiffMethod,
};

static CPL_HANDLER_LOCK: Mutex<()> = Mutex::new(());
use geotiff::{
    _GTIFFree, _GTIFSetDefaultTIFF, _GTIFcalloc, _GTIFmemcpy, _GTIFrealloc, _gtiff_size,
    GTIFAllocDefn, GTIFAngleStringToDD, GTIFAngleToDD, GTIFAttachPROJContext, GTIFDeaccessCSV,
    GTIFDecToDMS, GTIFDirectoryInfo, GTIFFree, GTIFFreeDefn, GTIFFreeMemory, GTIFGetDatumInfo,
    GTIFGetDatumInfoEx, GTIFGetDefn, GTIFGetEllipsoidInfo, GTIFGetEllipsoidInfoEx, GTIFGetGCSInfo,
    GTIFGetGCSInfoEx, GTIFGetPCSInfo, GTIFGetPCSInfoEx, GTIFGetPMInfo, GTIFGetPMInfoEx,
    GTIFGetPROJContext, GTIFGetProj4Defn, GTIFGetProjTRFInfo, GTIFGetProjTRFInfoEx,
    GTIFGetUOMAngleInfo, GTIFGetUOMAngleInfoEx, GTIFGetUOMLengthInfo, GTIFGetUOMLengthInfoEx,
    GTIFGetUserData, GTIFImageToPCS, GTIFImport, GTIFKeyCode, GTIFKeyGet, GTIFKeyGetASCII,
    GTIFKeyGetDOUBLE, GTIFKeyGetSHORT, GTIFKeyInfo, GTIFKeyName, GTIFKeyNameEx, GTIFKeySet,
    GTIFMapSysToPCS, GTIFMapSysToProj, GTIFNew, GTIFNewEx, GTIFNewSimpleTags, GTIFNewWithMethods,
    GTIFNewWithMethodsEx, GTIFPCSToImage, GTIFPCSToMapSys, GTIFPrint, GTIFPrintDefn,
    GTIFPrintDefnEx, GTIFProj4FromLatLong, GTIFProj4ToLatLong, GTIFProjToMapSys, GTIFSetFromProj4,
    GTIFSetSimpleTagsMethods, GTIFSetVersionNumbers, GTIFStrtod, GTIFTagCode, GTIFTagName,
    GTIFTypeCode, GTIFTypeName, GTIFValueCode, GTIFValueName, GTIFValueNameEx, GTIFWriteKeys,
    ST_Create, ST_Destroy, ST_GetKey, ST_SetKey, ST_TagType, XTIFFClientOpen, XTIFFClientOpenExt,
    XTIFFClose, XTIFFFdOpen, XTIFFFdOpenExt, XTIFFInitialize, XTIFFOpen, XTIFFOpenExt,
    gt_CPLAssert, gtCPLCalloc, gtCPLError, gtCPLErrorReset, gtCPLGetLastErrorMsg,
    gtCPLGetLastErrorNo, gtCPLMalloc, gtCPLReadLine, gtCPLRealloc, gtCPLSetErrorHandler,
    gtCPLStrdup, gtCSLAddString, gtCSLCount, gtCSLDestroy, gtCSLDuplicate, gtCSLGetField,
    gtCSLTokenizeString, gtCSLTokenizeStringComplex, gtSetCSVFilenameHook,
};

// SAFETY: Standard C stdio `fopen`/`fclose` symbols from libc.
unsafe extern "C" {
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut CFile;
    fn fclose(stream: *mut CFile) -> c_int;
}

fn cpl_err_fn() -> unsafe extern "C" fn(c_int, c_int, *const c_char, ...) {
    let raw = gtCPLError as *const ();
    // SAFETY: `gtCPLError` exports the `(c_int, c_int, *const c_char, ...)` C ABI naked trampoline.
    unsafe {
        core::mem::transmute::<*const (), unsafe extern "C" fn(c_int, c_int, *const c_char, ...)>(
            raw,
        )
    }
}

fn key_set_fn() -> unsafe extern "C" fn(*mut Gtiff, c_uint, c_uint, c_int, ...) -> c_int {
    let raw = GTIFKeySet as *const ();
    // SAFETY: `GTIFKeySet` exports the `(*mut Gtiff, c_uint, c_uint, c_int, ...)` C ABI naked trampoline.
    unsafe {
        core::mem::transmute::<
            *const (),
            unsafe extern "C" fn(*mut Gtiff, c_uint, c_uint, c_int, ...) -> c_int,
        >(raw)
    }
}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Caller ensures non-null `ptr` points to a NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn differential_against_system_libgeotiff_if_present() {
    // Run `dlopen("libgeotiff.so.5")` in a child process so its transitive `DT_NEEDED: libtiff.so.6`
    // does not alter `LIBTIFF_C_BRIDGE` for sibling tests exercising the standalone `XtiffHandle` paths.
    if std::env::var_os("GEOTIFF_SYS_DIFF_CHILD").is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "differential_against_system_libgeotiff_if_present",
            ])
            .env("GEOTIFF_SYS_DIFF_CHILD", "1")
            .output()
            .expect("spawn system differential child");
        assert!(
            out.status.success(),
            "system differential child failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }
    let Ok(sys) = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libgeotiff.so.5"]) else {
        return;
    };

    // SAFETY: Resolving exact ABI symbols from system `libgeotiff.so.5`.
    unsafe {
        let sys_strtod = core::mem::transmute::<
            *mut c_void,
            extern "C" fn(*const c_char, *mut *mut c_char) -> f64,
        >(sys.resolve_raw("GTIFStrtod").expect("GTIFStrtod"));
        let sys_key_name = core::mem::transmute::<*mut c_void, extern "C" fn(c_uint) -> *mut c_char>(
            sys.resolve_raw("GTIFKeyName").expect("GTIFKeyName"),
        );
        let sys_key_code = core::mem::transmute::<*mut c_void, extern "C" fn(*const c_char) -> c_int>(
            sys.resolve_raw("GTIFKeyCode").expect("GTIFKeyCode"),
        );
        let sys_type_name = core::mem::transmute::<*mut c_void, extern "C" fn(c_uint) -> *mut c_char>(
            sys.resolve_raw("GTIFTypeName").expect("GTIFTypeName"),
        );
        let sys_type_code = core::mem::transmute::<
            *mut c_void,
            extern "C" fn(*const c_char) -> c_int,
        >(sys.resolve_raw("GTIFTypeCode").expect("GTIFTypeCode"));
        let sys_angle_dd =
            core::mem::transmute::<*mut c_void, extern "C" fn(*const c_char, c_int) -> f64>(
                sys.resolve_raw("GTIFAngleStringToDD")
                    .expect("GTIFAngleStringToDD"),
            );
        let sys_map_pcs = core::mem::transmute::<
            *mut c_void,
            extern "C" fn(c_int, c_int, c_int) -> c_int,
        >(sys.resolve_raw("GTIFMapSysToPCS").expect("GTIFMapSysToPCS"));
        let sys_pcs_map = core::mem::transmute::<
            *mut c_void,
            extern "C" fn(c_int, *mut c_int, *mut c_int) -> c_int,
        >(sys.resolve_raw("GTIFPCSToMapSys").expect("GTIFPCSToMapSys"));
        let sys_st_tag_type = core::mem::transmute::<*mut c_void, extern "C" fn(c_int) -> c_int>(
            sys.resolve_raw("ST_TagType").expect("ST_TagType"),
        );

        for s in [c"0.0", c"  +1.25e-3xyz", c"-99.5", c"abc", c"inf"] {
            let mut e1 = core::ptr::null_mut();
            let mut e2 = core::ptr::null_mut();
            let v1 = GTIFStrtod(s.as_ptr(), &raw mut e1);
            let v2 = sys_strtod(s.as_ptr(), &raw mut e2);
            if v2.is_infinite() {
                assert!(v1.is_infinite() && v1.is_sign_positive() == v2.is_sign_positive());
            } else {
                assert!((v1 - v2).abs() < 1e-12, "mismatch on {s:?}: {v1} vs {v2}");
            }
            assert_eq!(e1.addr() - s.as_ptr().addr(), e2.addr() - s.as_ptr().addr());
        }

        for k in [1024_u32, 1025, 1026, 2048, 3072, 3076] {
            let ours = cstr_to_string(GTIFKeyName(k));
            let theirs = cstr_to_string(sys_key_name(k));
            assert_eq!(ours, theirs);
            assert_eq!(GTIFKeyCode(GTIFKeyName(k)), sys_key_code(sys_key_name(k)));
        }

        for t in [1_u32, 2, 3, 5, 7, 11] {
            assert_eq!(
                cstr_to_string(GTIFTypeName(t)),
                cstr_to_string(sys_type_name(t))
            );
            assert_eq!(
                GTIFTypeCode(GTIFTypeName(t)),
                sys_type_code(sys_type_name(t))
            );
        }

        for ang in [c"122d30'0\"W", c"45d15'30\"N"] {
            assert!(
                (GTIFAngleStringToDD(ang.as_ptr(), 9102) - sys_angle_dd(ang.as_ptr(), 9102)).abs()
                    < 1e-9
            );
        }

        assert_eq!(
            GTIFMapSysToPCS(MAPSYS_UTM_NORTH, 6326, 10),
            sys_map_pcs(MAPSYS_UTM_NORTH, 6326, 10)
        );
        let (mut d1, mut z1, mut d2, mut z2) = (0, 0, 0, 0);
        assert_eq!(
            GTIFPCSToMapSys(32610, &raw mut d1, &raw mut z1),
            sys_pcs_map(32610, &raw mut d2, &raw mut z2)
        );
        assert_eq!((d1, z1), (d2, z2));

        for tag in [33550, 33920, 33922, 34264, 34735, 34736, 34737, 99999] {
            assert_eq!(ST_TagType(tag), sys_st_tag_type(tag));
        }
    }
}

#[test]
fn cpl_alloc_csl_strtod_and_error_edges() {
    let _cpl_lock = CPL_HANDLER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(_GTIFcalloc(-1).is_null());
    assert!(_GTIFrealloc(core::ptr::null_mut(), -1).is_null());
    _GTIFFree(core::ptr::null_mut());
    _GTIFmemcpy(core::ptr::null_mut(), core::ptr::null(), 10);
    _GTIFmemcpy(core::ptr::null_mut(), core::ptr::null(), -1);
    GTIFFreeMemory(core::ptr::null_mut());
    assert_eq!(_gtiff_size[2], 2);

    assert!(gtCPLMalloc(-1).is_null());
    assert_eq!(gtCPLGetLastErrorNo(), 5);
    assert!(gtCPLCalloc(-1, 4).is_null());
    assert!(gtCPLCalloc(4, -1).is_null());
    assert!(gtCPLCalloc(i32::MAX, i32::MAX).is_null());
    let realloc_from_null = gtCPLRealloc(core::ptr::null_mut(), 16);
    assert!(!realloc_from_null.is_null());
    _GTIFFree(realloc_from_null);
    assert!(gtCPLRealloc(core::ptr::null_mut(), -1).is_null());
    let sdup = gtCPLStrdup(c"edge".as_ptr());
    assert_eq!(cstr_to_string(sdup), "edge");
    GTIFFreeMemory(sdup);

    let cpl_err = cpl_err_fn();
    gtCPLErrorReset();
    // SAFETY: `gtCPLError` handles null format string and formatting classes safely.
    unsafe {
        cpl_err(CplErr::None as c_int, 123, core::ptr::null());
        assert_eq!(gtCPLGetLastErrorNo(), 0);
        cpl_err(CplErr::Log as c_int, 10, c"log %d".as_ptr(), 1);
        cpl_err(
            CplErr::Failure as c_int,
            11,
            c"fail %s %d".as_ptr(),
            core::ptr::null::<c_char>(),
            2,
        );
        cpl_err(CplErr::Fatal as c_int, 12, c"fatal %z".as_ptr());
    }
    assert_eq!(gtCPLGetLastErrorNo(), 12);
    assert!(!cstr_to_string(gtCPLGetLastErrorMsg()).is_empty());
    gt_CPLAssert(core::ptr::null(), core::ptr::null(), 42);
    gtCPLErrorReset();

    // gtCPLReadLine on null & multi-chunk (>512 bytes) line
    assert!(gtCPLReadLine(core::ptr::null_mut()).is_null());
    let dir = std::env::temp_dir().join("libgeotiff_cabi_edge_tests");
    let _ = std::fs::create_dir_all(&dir);
    let long_file = dir.join("long_line.txt");
    let long_payload = "A".repeat(700) + "\r\nsecond\n";
    std::fs::write(&long_file, &long_payload).expect("write long line");
    let cpath = std::ffi::CString::new(long_file.to_str().expect("utf8")).expect("cstr");
    // SAFETY: `fopen`/`fclose` with valid C strings.
    let fp = unsafe { fopen(cpath.as_ptr(), c"rb".as_ptr()) };
    assert!(!fp.is_null());
    assert_eq!(cstr_to_string(gtCPLReadLine(fp)).len(), 700);
    assert_eq!(cstr_to_string(gtCPLReadLine(fp)), "second");
    assert!(gtCPLReadLine(fp).is_null());
    // SAFETY: `fp` is non-null open `FILE*`.
    unsafe { fclose(fp) };
    let _ = std::fs::remove_file(&long_file);
    let _ = std::fs::remove_dir_all(&dir);

    // CSL null & edge paths
    assert_eq!(gtCSLCount(core::ptr::null_mut()), 0);
    assert_eq!(cstr_to_string(gtCSLGetField(core::ptr::null_mut(), 0)), "");
    assert_eq!(cstr_to_string(gtCSLGetField(core::ptr::null_mut(), -1)), "");
    gtCSLDestroy(core::ptr::null_mut());
    assert!(gtCSLDuplicate(core::ptr::null_mut()).is_null());
    assert!(gtCSLTokenizeString(core::ptr::null()).is_null());
    let empty_toks = gtCSLTokenizeStringComplex(c"".as_ptr(), c",".as_ptr(), 1, 0);
    assert_eq!(gtCSLCount(empty_toks), 0);
    gtCSLDestroy(empty_toks);
    let escaped = gtCSLTokenizeStringComplex(c"\"a\"\"b\\\"\" c".as_ptr(), c" ".as_ptr(), 1, 1);
    assert_eq!(gtCSLCount(escaped), 2);
    assert_eq!(cstr_to_string(gtCSLGetField(escaped, 0)), "ab\"");
    assert!(gtCSLAddString(escaped, core::ptr::null()) == escaped);
    gtCSLDestroy(escaped);

    // Trailing delimiters do not emit an extra empty trailing token (upstream cpl_serv.c parity).
    let trail = gtCSLTokenizeStringComplex(c"a,,b,".as_ptr(), c",".as_ptr(), 1, 1);
    assert_eq!(gtCSLCount(trail), 3);
    assert_eq!(cstr_to_string(gtCSLGetField(trail, 0)), "a");
    assert_eq!(cstr_to_string(gtCSLGetField(trail, 1)), "");
    assert_eq!(cstr_to_string(gtCSLGetField(trail, 2)), "b");
    gtCSLDestroy(trail);
    let lead_trail = gtCSLTokenizeStringComplex(c",a,b,".as_ptr(), c",".as_ptr(), 1, 1);
    assert_eq!(gtCSLCount(lead_trail), 3);
    assert_eq!(cstr_to_string(gtCSLGetField(lead_trail, 0)), "");
    assert_eq!(cstr_to_string(gtCSLGetField(lead_trail, 1)), "a");
    assert_eq!(cstr_to_string(gtCSLGetField(lead_trail, 2)), "b");
    gtCSLDestroy(lead_trail);

    // Strtod edge cases: nan, inf, exponent without digits, null
    assert!(GTIFStrtod(core::ptr::null(), core::ptr::null_mut()).abs() < 1e-12);
    assert!(GTIFStrtod(c"NaN".as_ptr(), core::ptr::null_mut()).is_nan());
    assert!(GTIFStrtod(c"INFINITY".as_ptr(), core::ptr::null_mut()).is_infinite());
    assert!((GTIFStrtod(c".5".as_ptr(), core::ptr::null_mut()) - 0.5).abs() < 1e-12);
    let mut ep = core::ptr::null_mut();
    let e_noop = GTIFStrtod(c"12e+x".as_ptr(), &raw mut ep);
    assert!((e_noop - 12.0).abs() < 1e-12);
    assert_eq!(cstr_to_string(ep), "e+x");

    gtSetCSVFilenameHook(None);
}

#[test]
fn simpletags_xtiff_geotiff_and_normalize_edges() {
    static ERR_CB_COUNT: AtomicUsize = AtomicUsize::new(0);
    // SAFETY: Test-only `GTErrorCallback` helper receiving `(gtif, level, fmt, arg)`.
    unsafe extern "C" fn record_gt_err(
        _gtif: *mut Gtiff,
        _level: c_int,
        _fmt: *const c_char,
        _msg: *const c_char,
    ) {
        ERR_CB_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: Test-only `TIFFMethod.get` returning 0 (missing).
    unsafe extern "C" fn fail_get(_: *mut Tiff, _: u16, _: *mut c_int, _: *mut c_void) -> c_int {
        0
    }
    // SAFETY: Test-only `TIFFMethod.set` returning 0 (write error).
    unsafe extern "C" fn fail_set(_: *mut Tiff, _: u16, _: c_int, _: *mut c_void) -> c_int {
        0
    }
    // SAFETY: Test-only `TIFFMethod.tag_type` returning invalid raw code `99`.
    unsafe extern "C" fn bad_type(_: *mut Tiff, _: u16) -> TagTypeRaw {
        TagTypeRaw(99)
    }
    // SAFETY: Test-only failing `TIFFSeekProc` returning `u64::MAX`.
    unsafe extern "C" fn err_seek(_: *mut c_void, _: u64, _: c_int) -> u64 {
        u64::MAX
    }
    // SAFETY: Test-only failing `TIFFReadWriteProc` returning 0.
    unsafe extern "C" fn err_rw(_: *mut c_void, _: *mut c_void, _: isize) -> isize {
        0
    }

    let key_set = key_set_fn();

    // SimpleTags edges
    ST_Destroy(core::ptr::null_mut());
    assert_eq!(
        ST_SetKey(
            core::ptr::null_mut(),
            1,
            1,
            STT_SHORT,
            core::ptr::null_mut()
        ),
        0
    );
    assert_eq!(
        ST_GetKey(
            core::ptr::null_mut(),
            1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(ST_TagType(-1), -1);
    assert_eq!(ST_TagType(12345), -1);
    GTIFSetSimpleTagsMethods(core::ptr::null_mut());
    _GTIFSetDefaultTIFF(core::ptr::null_mut());

    let st = ST_Create();
    let mut s1 = 42_u16;
    assert_eq!(ST_SetKey(st, 34735, 0, STT_SHORT, (&raw mut s1).cast()), 0);
    assert_eq!(ST_SetKey(st, 34736, 0, STT_DOUBLE, (&raw mut s1).cast()), 0);
    assert_eq!(ST_SetKey(st, 34735, 1, 99, (&raw mut s1).cast()), 0);
    assert_eq!(ST_SetKey(st, 34735, 1, STT_SHORT, (&raw mut s1).cast()), 1);
    s1 = 43;
    assert_eq!(ST_SetKey(st, 34735, 1, STT_SHORT, (&raw mut s1).cast()), 1);
    // Corrupt 1-short GeoKeyDirectory fails GeoTiff directory validation cleanly -> NULL.
    assert!(GTIFNewSimpleTags(st.cast()).is_null());
    let mut hdr = [1_u16, 1, 0, 0];
    assert_eq!(
        ST_SetKey(st, 34735, 4, STT_SHORT, hdr.as_mut_ptr().cast()),
        1
    );
    assert_eq!(
        ST_SetKey(st, 34737, 0, STT_ASCII, c"ABC|".as_ptr().cast_mut().cast()),
        1
    );
    assert_eq!(
        ST_SetKey(st, 34737, 3, STT_ASCII, c"XYZ".as_ptr().cast_mut().cast()),
        1
    );
    assert_eq!(
        ST_GetKey(
            st,
            99999,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    let g_st = GTIFNewSimpleTags(st.cast());
    assert!(!g_st.is_null());
    GTIFFree(g_st);
    ST_Destroy(st);

    // XTIFF null & bad inputs
    XTIFFInitialize();
    assert!(XTIFFOpen(core::ptr::null(), c"r".as_ptr()).is_null());
    assert!(
        XTIFFOpen(
            c"/nonexistent_libgeotiff_cabi_path.tif".as_ptr(),
            c"r".as_ptr()
        )
        .is_null()
    );
    assert!(XTIFFFdOpen(-1, c"bad".as_ptr(), c"r".as_ptr()).is_null());
    XTIFFClose(core::ptr::null_mut());

    // GTIF null & invalid arguments
    GTIFFree(core::ptr::null_mut());
    assert_eq!(GTIFWriteKeys(core::ptr::null_mut()), 0);
    GTIFDirectoryInfo(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert!(GTIFGetUserData(core::ptr::null_mut()).is_null());
    assert_eq!(GTIFSetVersionNumbers(core::ptr::null_mut(), 1, 1, 0), 0);
    assert_eq!(
        GTIFKeyInfo(
            core::ptr::null_mut(),
            1024,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFKeyGet(core::ptr::null_mut(), 1024, core::ptr::null_mut(), 0, 1),
        0
    );
    assert_eq!(
        GTIFKeyGetASCII(core::ptr::null_mut(), 1024, core::ptr::null_mut(), 0),
        0
    );
    assert_eq!(
        GTIFKeyGetSHORT(core::ptr::null_mut(), 1024, core::ptr::null_mut(), 0, 1),
        0
    );
    assert_eq!(
        GTIFKeyGetDOUBLE(core::ptr::null_mut(), 1024, core::ptr::null_mut(), 0, 1),
        0
    );
    // SAFETY: Variadic `GTIFKeySet` handles null `gtif` safely.
    assert_eq!(
        unsafe { key_set(core::ptr::null_mut(), 1024, TagType::Short as u32, 1, 1) },
        0
    );
    GTIFPrint(core::ptr::null_mut(), None, core::ptr::null_mut());
    assert_eq!(
        GTIFImport(core::ptr::null_mut(), None, core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFImageToPCS(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFPCSToImage(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(GTIFKeyCode(core::ptr::null()), -1);
    assert_eq!(GTIFValueCode(1024, core::ptr::null()), -1);
    assert_eq!(GTIFValueCode(999_999, c"x".as_ptr()), -1);
    assert_eq!(GTIFTypeCode(core::ptr::null()), -1);
    assert_eq!(GTIFTagCode(core::ptr::null()), -1);
    assert_eq!(cstr_to_string(GTIFTagName(33550)), "ModelPixelScaleTag");
    assert_eq!(cstr_to_string(GTIFTagName(34735)), "Unknown-34735");
    assert_eq!(cstr_to_string(GTIFKeyName(999_999)), "Unknown-999999");
    assert_eq!(
        cstr_to_string(GTIFKeyNameEx(core::ptr::null_mut(), 999_999)),
        "Unknown-999999"
    );
    assert_eq!(cstr_to_string(GTIFValueName(999_999, 5)), "Unknown-5");
    assert_eq!(
        cstr_to_string(GTIFValueNameEx(core::ptr::null_mut(), 999_999, 5)),
        "Unknown-5"
    );

    // GTIFNewEx / GTIFNewWithMethodsEx / GTIFKeyGet* / GTIFKeySet edge cases
    let mut cookie = 7_u32;
    let g_ex = GTIFNewEx(core::ptr::null_mut(), None, (&raw mut cookie).cast());
    assert_eq!(GTIFGetUserData(g_ex), (&raw mut cookie).cast());
    GTIFFree(g_ex);

    let st_err = ST_Create();
    // Corrupt GeoKeyDirectory entry referencing out-of-range offset in GeoDoubleParams -> invokes error_callback!
    let mut bad_dir = [1_u16, 1, 0, 1, 2057, 34736, 1, 99];
    assert_eq!(
        ST_SetKey(st_err, 34735, 8, STT_SHORT, bad_dir.as_mut_ptr().cast()),
        1
    );
    let mut sm_methods = TiffMethod::default();
    GTIFSetSimpleTagsMethods(&raw mut sm_methods);
    // SAFETY: Transmuting fixed-arg test callback to `GtErrorCallback` matching `make_error_callback`'s call shape.
    let err_cb = unsafe {
        core::mem::transmute::<
            unsafe extern "C" fn(*mut Gtiff, c_int, *const c_char, *const c_char),
            GtErrorCallback,
        >(record_gt_err)
    };
    let g_err = GTIFNewWithMethodsEx(
        st_err.cast(),
        &raw mut sm_methods,
        err_cb,
        core::ptr::null_mut(),
    );
    if !g_err.is_null() {
        GTIFFree(g_err);
    }
    ST_Destroy(st_err);

    // Custom TIFFMethod failures & raw tag_type fallback coverage
    let mut bag_dummy = 1_u32;
    let mut m_fail = TiffMethod {
        get: Some(fail_get),
        set: Some(fail_set),
        tag_type: Some(bad_type),
    };
    let g_fail = GTIFNewWithMethods((&raw mut bag_dummy).cast(), &raw mut m_fail);
    assert!(!g_fail.is_null());
    // SAFETY: Set a key then fail `GTIFWriteKeys` through `fail_set` -> `0`.
    unsafe {
        assert_eq!(key_set(g_fail, 1024, TagType::Short as u32, 1, 1), 1);
    }
    assert_eq!(GTIFWriteKeys(g_fail), 0);
    let (mut px, mut py) = (0.0, 0.0);
    assert_eq!(GTIFImageToPCS(g_fail, &raw mut px, &raw mut py), 0);
    assert_eq!(GTIFPCSToImage(g_fail, &raw mut px, &raw mut py), 0);
    GTIFFree(g_fail);

    // Default TIFF method null/error returns
    let mut def_m = TiffMethod::default();
    _GTIFSetDefaultTIFF(&raw mut def_m);
    if let (Some(dg), Some(ds), Some(dt)) = (def_m.get, def_m.set, def_m.tag_type) {
        let mut cnt: c_int = 0;
        let mut ptr = core::ptr::null_mut::<c_void>();
        // SAFETY: Calling default TIFF callbacks directly with invalid/null handles for error coverage.
        unsafe {
            assert_eq!(
                dg(
                    core::ptr::null_mut(),
                    34735,
                    &raw mut cnt,
                    (&raw mut ptr).cast()
                ),
                0
            );
            assert_eq!(
                ds(core::ptr::null_mut(), 34735, -1, (&raw mut cnt).cast()),
                0
            );
            assert_eq!(dt(core::ptr::null_mut(), 9999).0, TagType::Unknown as u32);
        }
    }

    assert!(
        XTIFFClientOpen(
            c"err.tif".as_ptr(),
            c"r".as_ptr(),
            core::ptr::null_mut(),
            Some(err_rw),
            Some(err_rw),
            Some(err_seek),
            None,
            None,
            None,
            None,
        )
        .is_null()
    );

    let g = GTIFNewWithMethodsEx(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        None,
        core::ptr::null_mut(),
    );
    assert!(!g.is_null());
    assert_eq!(GTIFSetVersionNumbers(g, 99, 1, 0), 0);
    // Unmodified directory writes cleanly as no-op; once dirty, writing to null TIFF handle returns 0.
    assert_eq!(GTIFWriteKeys(g), 1);
    assert_eq!(
        GTIFKeyInfo(g, 999_999, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    // SAFETY: Multi-short `GTIFKeySet`, invalid counts, `TYPE_ASCII` edges, and `TYPE_UNKNOWN` removal.
    unsafe {
        let arr2 = [10_u16, 20_u16];
        let dbl2 = [6_378_137.0_f64, 6_356_752.314_245_f64];
        assert_eq!(key_set(g, 999_999, TagType::Short as u32, 1, 1), 0);
        assert_eq!(key_set(g, 1024, 99, 1, 1), 0);
        assert_eq!(key_set(g, 1024, TagType::Short as u32, 2, arr2.as_ptr()), 1);
        assert_eq!(
            key_set(g, 2057, TagType::Double as u32, 2, dbl2.as_ptr()),
            1
        );
        assert_eq!(GTIFWriteKeys(g), 0);
        assert_eq!(key_set(g, 1024, TagType::Short as u32, -1, 0), 0);
        assert_eq!(key_set(g, 2057, TagType::Double as u32, -1, 0.0), 0);
        assert_eq!(key_set(g, 1024, TagType::Short as u32, 0), 1);
        assert_eq!(
            key_set(g, 1024, TagType::Short as u32, 1001, arr2.as_ptr()),
            0
        );
        assert_eq!(
            key_set(g, 1024, TagType::Short as u32, 2, core::ptr::null::<u16>()),
            0
        );
        assert_eq!(key_set(g, 2057, TagType::Double as u32, 0), 1);
        assert_eq!(
            key_set(g, 2057, TagType::Double as u32, 1001, dbl2.as_ptr()),
            0
        );
        assert_eq!(
            key_set(g, 2057, TagType::Double as u32, 2, core::ptr::null::<f64>()),
            0
        );
        // Exercise `n > 16` heap fallback and unaligned buffer reads for Short and Double.
        let mut unaligned_s = [0_u8; 41];
        for (i, chunk) in unaligned_s[1..].chunks_exact_mut(2).enumerate() {
            chunk.copy_from_slice(&(u16::try_from(i).unwrap_or(0) + 10).to_ne_bytes());
        }
        assert_eq!(
            key_set(
                g,
                1024,
                TagType::Short as u32,
                20,
                unaligned_s[1..].as_ptr()
            ),
            1
        );
        assert_eq!(
            GTIFKeyGetSHORT(g, 1024, unaligned_s[1..].as_mut_ptr().cast(), 0, 20),
            20
        );
        let mut unaligned_d = [0_u8; 161];
        for (i, chunk) in unaligned_d[1..].chunks_exact_mut(8).enumerate() {
            chunk.copy_from_slice(&(f64::from(u16::try_from(i).unwrap_or(0)) + 1.5).to_ne_bytes());
        }
        assert_eq!(
            key_set(
                g,
                2057,
                TagType::Double as u32,
                20,
                unaligned_d[1..].as_ptr()
            ),
            1
        );
        assert_eq!(
            GTIFKeyGetDOUBLE(g, 2057, unaligned_d[1..].as_mut_ptr().cast(), 0, 20),
            20
        );
        assert_eq!(key_set(g, 1024, TagType::Short as u32, 2, arr2.as_ptr()), 1);
        assert_eq!(
            key_set(g, 2057, TagType::Double as u32, 2, dbl2.as_ptr()),
            1
        );
        assert_eq!(
            key_set(g, 1026, TagType::Ascii as u32, -1, c"x".as_ptr()),
            0
        );
        assert_eq!(
            key_set(
                g,
                1026,
                TagType::Ascii as u32,
                0,
                core::ptr::null::<c_char>()
            ),
            0
        );
        // Upstream TYPE_ASCII ignores positive count and stores full NUL-terminated C string.
        assert_eq!(
            key_set(g, 1026, TagType::Ascii as u32, 2000, c"x".as_ptr()),
            1
        );
        assert_eq!(
            key_set(g, 1026, TagType::Ascii as u32, 3, c"ABCDEF".as_ptr()),
            1
        );
        // Query paths on `g`: `GTIFKeyGet`, `GTIFKeyGetASCII`, `GTIFKeyGetSHORT`, `GTIFKeyGetDOUBLE` error & count=0
        let mut s_all = [0_u16; 2];
        assert_eq!(GTIFKeyGetSHORT(g, 1024, s_all.as_mut_ptr(), 0, 0), 2);
        assert_eq!(GTIFKeyGetSHORT(g, 1024, core::ptr::null_mut(), 0, 1), 0);
        assert_eq!(GTIFKeyGetSHORT(g, 999_999, s_all.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFKeyGetSHORT(g, 2057, s_all.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFKeyGetSHORT(g, 1024, s_all.as_mut_ptr(), 9, 1), 0);
        let mut d_all = [0.0_f64; 2];
        assert_eq!(GTIFKeyGetDOUBLE(g, 2057, d_all.as_mut_ptr(), 0, 0), 2);
        assert_eq!(GTIFKeyGetDOUBLE(g, 2057, core::ptr::null_mut(), 0, 1), 0);
        assert_eq!(GTIFKeyGetDOUBLE(g, 999_999, d_all.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFKeyGetDOUBLE(g, 1024, d_all.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFKeyGetDOUBLE(g, 2057, d_all.as_mut_ptr(), 9, 1), 0);
        assert_eq!(GTIFKeyGet(g, 999_999, d_all.as_mut_ptr().cast(), 0, 1), 0);
        assert_eq!(GTIFKeyGet(g, 3072, d_all.as_mut_ptr().cast(), 0, 1), 0);
        assert_eq!(GTIFKeyGet(g, 1026, core::ptr::null_mut(), 0, 1), 0);
        assert_eq!(GTIFKeyGetASCII(g, 999_999, core::ptr::null_mut(), 4), 0);
        let mut tiny_a: [c_char; 4] = [0; 4];
        assert_eq!(GTIFKeyGetASCII(g, 999_999, tiny_a.as_mut_ptr(), 4), 0);
        assert_eq!(GTIFKeyGetASCII(g, 1024, tiny_a.as_mut_ptr(), 4), 0);
        assert_eq!(key_set(g, 1024, TagType::Unknown as u32, 0), 0);
    }
    let mut asc_buf = [0_u8; 8];
    assert_eq!(GTIFKeyGet(g, 1026, asc_buf.as_mut_ptr().cast(), 0, 8), 7);
    assert_eq!(&asc_buf[..7], b"ABCDEF\0");
    assert_eq!(GTIFKeyGet(g, 1026, asc_buf.as_mut_ptr().cast(), 10, 8), 0);
    assert_eq!(GTIFKeyGet(g, 1026, asc_buf.as_mut_ptr().cast(), 10, 0), 0);
    assert_eq!(GTIFKeyGet(g, 1026, asc_buf.as_mut_ptr().cast(), 0, 0), 7);
    // Restore `"ABC"` (`count = 4`) before downstream citation assertions, plus test empty `""` index=0.
    // SAFETY: Valid `GTIF *` and NUL-terminated string.
    unsafe {
        assert_eq!(key_set(g, 1026, TagType::Ascii as u32, 0, c"".as_ptr()), 1);
        assert_eq!(GTIFKeyGet(g, 1026, asc_buf.as_mut_ptr().cast(), 0, 4), 1);
        assert_eq!(
            key_set(g, 1026, TagType::Ascii as u32, 0, c"ABC".as_ptr()),
            1
        );
    }
    assert_eq!(
        cstr_to_string(GTIFValueNameEx(g, 3072, 32610)),
        "PCS_WGS84_UTM_zone_10N"
    );
    assert!(cstr_to_string(GTIFValueNameEx(g, 3072, 3857)).contains("Pseudo-Mercator"));
    assert_eq!(GTIFSetFromProj4(g, core::ptr::null()), 0);
    assert_eq!(
        GTIFSetFromProj4(core::ptr::null_mut(), c"+proj=utm +zone=10".as_ptr()),
        0
    );
    assert_eq!(
        GTIFSetFromProj4(g, c"+proj=totally_invalid_proj".as_ptr()),
        0
    );
    GTIFFree(g);

    // Normalize null & invalid code coverage (including *InfoEx calls)
    let mut s_out: c_short = 0;
    let mut d_out = 0.0_f64;
    assert_eq!(
        GTIFGetPCSInfoEx(
            core::ptr::null_mut(),
            32610,
            core::ptr::null_mut(),
            &raw mut s_out,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        1
    );
    assert_eq!(
        GTIFGetPCSInfo(
            -1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetPCSInfo(
            65534,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetProjTRFInfoEx(
            core::ptr::null_mut(),
            16010,
            core::ptr::null_mut(),
            &raw mut s_out,
            core::ptr::null_mut(),
        ),
        1
    );
    assert_eq!(
        GTIFGetProjTRFInfo(
            -1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetProjTRFInfo(
            65534,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetGCSInfoEx(
            core::ptr::null_mut(),
            4326,
            core::ptr::null_mut(),
            &raw mut s_out,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        1
    );
    assert_eq!(
        GTIFGetGCSInfo(
            -1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetGCSInfo(
            65534,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetDatumInfoEx(
            core::ptr::null_mut(),
            6326,
            core::ptr::null_mut(),
            &raw mut s_out,
        ),
        1
    );
    assert_eq!(
        GTIFGetDatumInfo(-1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetDatumInfo(65534, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetEllipsoidInfoEx(
            core::ptr::null_mut(),
            7030,
            core::ptr::null_mut(),
            &raw mut d_out,
            core::ptr::null_mut(),
        ),
        1
    );
    assert_eq!(
        GTIFGetEllipsoidInfo(
            -1,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetEllipsoidInfo(
            65534,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    assert_eq!(
        GTIFGetPMInfoEx(
            core::ptr::null_mut(),
            8901,
            core::ptr::null_mut(),
            &raw mut d_out,
        ),
        1
    );
    assert_eq!(
        GTIFGetPMInfo(-1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetPMInfo(65534, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetUOMLengthInfoEx(
            core::ptr::null_mut(),
            9001,
            core::ptr::null_mut(),
            &raw mut d_out,
        ),
        1
    );
    assert_eq!(
        GTIFGetUOMLengthInfo(-1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetUOMLengthInfo(65534, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetUOMAngleInfoEx(
            core::ptr::null_mut(),
            9102,
            core::ptr::null_mut(),
            &raw mut d_out,
        ),
        1
    );
    assert_eq!(
        GTIFGetUOMAngleInfo(-1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFGetUOMAngleInfo(65534, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert!(GTIFAngleStringToDD(core::ptr::null(), 9102).abs() < 1e-12);
    assert!((GTIFAngleToDD(1.0, 9102) - 1.0).abs() < 1e-12);
    assert!(!cstr_to_string(GTIFDecToDMS(45.5, core::ptr::null(), -1)).is_empty());
    GTIFAttachPROJContext(core::ptr::null_mut(), core::ptr::null_mut());
    let mut own = 99;
    assert!(GTIFGetPROJContext(core::ptr::null_mut(), 1, &raw mut own).is_null());
    assert_eq!(own, 0);
    assert_eq!(GTIFGetDefn(core::ptr::null_mut(), core::ptr::null_mut()), 0);
    GTIFPrintDefn(core::ptr::null_mut(), core::ptr::null_mut());
    GTIFPrintDefnEx(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    GTIFFreeDefn(core::ptr::null_mut());
    assert!(GTIFGetProj4Defn(core::ptr::null_mut()).is_null());
    assert_eq!(
        GTIFProj4ToLatLong(
            core::ptr::null_mut(),
            0,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        0
    );
    let defn = GTIFAllocDefn();
    assert_eq!(
        GTIFProj4ToLatLong(defn, 0, core::ptr::null_mut(), core::ptr::null_mut()),
        1
    );
    assert_eq!(
        GTIFProj4ToLatLong(defn, 1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    assert_eq!(
        GTIFProj4FromLatLong(defn, 1, core::ptr::null_mut(), core::ptr::null_mut()),
        0
    );
    let (mut x, mut y) = (0.0, 0.0);
    assert_eq!(GTIFProj4ToLatLong(defn, 1, &raw mut x, &raw mut y), 0);
    GTIFFreeDefn(defn);
    let _ = GTIFMapSysToProj(0, 0);
    let _ = GTIFProjToMapSys(0, core::ptr::null_mut());
    GTIFDeaccessCSV();
}

#[test]
fn panic_containment_across_c_callbacks() {
    static HANDLER_PANICS: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: Test-only unwinding callback simulating a C++/SEH exception across C callback ABI.
    unsafe extern "C-unwind" fn panicking_cpl_handler(_: CplErr, _: c_int, _: *const c_char) {
        HANDLER_PANICS.fetch_add(1, Ordering::Relaxed);
        panic!("simulated C callback panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `TIFFMethod.get`.
    unsafe extern "C-unwind" fn panicking_get(
        _: *mut Tiff,
        _: u16,
        _: *mut c_int,
        _: *mut c_void,
    ) -> c_int {
        panic!("simulated TIFFMethod.get panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `TIFFMethod.set`.
    unsafe extern "C-unwind" fn panicking_set(
        _: *mut Tiff,
        _: u16,
        _: c_int,
        _: *mut c_void,
    ) -> c_int {
        panic!("simulated TIFFMethod.set panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `TIFFMethod.tag_type`.
    unsafe extern "C-unwind" fn panicking_type(_: *mut Tiff, _: u16) -> TagTypeRaw {
        panic!("simulated TIFFMethod.tag_type panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `GTIFPrintMethod`.
    unsafe extern "C-unwind" fn panicking_print(_: *mut c_char, _: *mut c_void) -> c_int {
        panic!("simulated GTIFPrintMethod panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `GTIFReadMethod`.
    unsafe extern "C-unwind" fn panicking_read(_: *mut c_char, _: *mut c_void) -> c_int {
        panic!("simulated GTIFReadMethod panic");
    }
    // SAFETY: Test-only unwinding callback simulating a panic inside `TIFFSeekProc`.
    unsafe extern "C-unwind" fn panicking_seek(_: *mut c_void, _: u64, _: c_int) -> u64 {
        panic!("simulated TIFFSeekProc panic");
    }

    let _cpl_lock = CPL_HANDLER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cpl_err = cpl_err_fn();
    // SAFETY: Transmuting `C-unwind` fn pointers for unwinding panic-containment verification inside `catch_ffi`.
    let (h_cpl, h_get, h_set, h_type, h_print, h_read, h_seek) = unsafe {
        (
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(CplErr, c_int, *const c_char),
                CplErrorHandler,
            >(panicking_cpl_handler),
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut Tiff, u16, *mut c_int, *mut c_void) -> c_int,
                GtGetFunction,
            >(panicking_get),
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut Tiff, u16, c_int, *mut c_void) -> c_int,
                GtSetFunction,
            >(panicking_set),
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut Tiff, u16) -> TagTypeRaw,
                GtTypeFunction,
            >(panicking_type),
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut c_char, *mut c_void) -> c_int,
                GtifPrintMethod,
            >(panicking_print),
            core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut c_char, *mut c_void) -> c_int,
                GtifReadMethod,
            >(panicking_read),
            Some(core::mem::transmute::<
                unsafe extern "C-unwind" fn(*mut c_void, u64, c_int) -> u64,
                unsafe extern "C" fn(*mut c_void, u64, c_int) -> u64,
            >(panicking_seek)),
        )
    };
    gtCPLSetErrorHandler(h_cpl);
    // SAFETY: `gtCPLError` must catch panic inside user callback and not unwind.
    unsafe {
        cpl_err(
            CplErr::Warning as c_int,
            CPLE_APP_DEFINED,
            c"boom %d".as_ptr(),
            1,
        );
    }
    assert_eq!(HANDLER_PANICS.load(Ordering::Relaxed), 1);
    gtCPLSetErrorHandler(None);

    let mut dummy_tif = 1_u32;
    let mut m = TiffMethod {
        get: h_get,
        set: h_set,
        tag_type: h_type,
    };
    assert!(GTIFNewWithMethods((&raw mut dummy_tif).cast(), &raw mut m).is_null());

    let g = GTIFNew(core::ptr::null_mut());
    GTIFPrint(g, h_print, core::ptr::null_mut());
    assert_eq!(GTIFImport(g, h_read, core::ptr::null_mut()), 0);
    GTIFFree(g);

    assert!(
        XTIFFClientOpen(
            c"panic.tif".as_ptr(),
            c"r".as_ptr(),
            core::ptr::null_mut(),
            None,
            None,
            h_seek,
            None,
            None,
            None,
            None,
        )
        .is_null()
    );
}

// SAFETY: Test-only `GTIFReadMethod` streaming lines from `(&[u8], usize)`.
unsafe extern "C" fn feed_import(line: *mut c_char, aux: *mut c_void) -> c_int {
    if line.is_null() || aux.is_null() {
        return 0;
    }
    // SAFETY: `aux` points to `(&[u8], usize)`.
    let (src, pos) = unsafe { &mut *aux.cast::<(&[u8], usize)>() };
    if *pos >= src.len() {
        return 0;
    }
    let rem = &src[*pos..];
    let len = rem
        .iter()
        .position(|&b| b == b'\n')
        .map_or(rem.len(), |idx| idx + 1)
        .min(1000);
    // SAFETY: `line` has >= 1001 bytes in caller buffer (`GTIFImport`).
    unsafe {
        core::ptr::copy_nonoverlapping(rem.as_ptr(), line.cast::<u8>(), len);
        *line.add(len) = 0;
    }
    *pos += len;
    1
}

#[test]
fn xtiff_normalize_and_error_callback_coverage() {
    use std::ffi::CString;
    #[cfg(unix)]
    use std::os::fd::IntoRawFd as _;

    static LOCAL_ERR_CB: AtomicUsize = AtomicUsize::new(0);
    // SAFETY: Test-only `GTErrorCallback` counting invocations.
    unsafe extern "C" fn count_gt_err(
        _gtif: *mut Gtiff,
        _level: c_int,
        _fmt: *const c_char,
        _msg: *const c_char,
    ) {
        LOCAL_ERR_CB.fetch_add(1, Ordering::Relaxed);
    }

    struct MemBuf {
        data: Vec<u8>,
        pos: usize,
        closed: bool,
        unmapped: usize,
    }
    // SAFETY: `h` points to `MemBuf`; `buf` is valid for `size` writable bytes.
    unsafe extern "C" fn mem_read(h: *mut c_void, buf: *mut c_void, size: isize) -> isize {
        if h.is_null() || buf.is_null() || size <= 0 {
            return 0;
        }
        // SAFETY: `h` is a valid `&mut MemBuf` passed through `XTIFFClientOpen*`.
        let m = unsafe { &mut *h.cast::<MemBuf>() };
        let avail = m.data.len().saturating_sub(m.pos);
        let want = usize::try_from(size).unwrap_or(0).min(avail);
        // SAFETY: Both pointers are valid for `want` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(m.data.as_ptr().add(m.pos), buf.cast::<u8>(), want);
        }
        m.pos += want;
        isize::try_from(want).unwrap_or(0)
    }
    // SAFETY: `h` points to `MemBuf`; `buf` is valid for `size` readable bytes.
    unsafe extern "C" fn mem_write(h: *mut c_void, buf: *mut c_void, size: isize) -> isize {
        if h.is_null() || buf.is_null() || size <= 0 {
            return 0;
        }
        // SAFETY: `h` is a valid `&mut MemBuf`.
        let m = unsafe { &mut *h.cast::<MemBuf>() };
        let Ok(n) = usize::try_from(size) else {
            return 0;
        };
        let end = m.pos.saturating_add(n);
        if end > m.data.len() {
            m.data.resize(end, 0);
        }
        // SAFETY: Both slices do not overlap and are valid for `n` bytes.
        let src = unsafe { core::slice::from_raw_parts(buf.cast::<u8>(), n) };
        m.data[m.pos..end].copy_from_slice(src);
        m.pos = end;
        size
    }
    // SAFETY: `h` points to `MemBuf`.
    unsafe extern "C" fn mem_seek(h: *mut c_void, off: u64, whence: c_int) -> u64 {
        // SAFETY: `h` is a valid `&mut MemBuf`.
        let m = unsafe { &mut *h.cast::<MemBuf>() };
        let off_usize = usize::try_from(off).unwrap_or(0);
        m.pos = match whence {
            0 => off_usize,
            1 => m.pos.saturating_add(off_usize),
            2 => m.data.len().saturating_add(off_usize),
            _ => m.pos,
        };
        u64::try_from(m.pos).unwrap_or(u64::MAX)
    }
    // SAFETY: `h` points to `MemBuf`.
    unsafe extern "C" fn mem_close(h: *mut c_void) -> c_int {
        // SAFETY: `h` is a valid `&mut MemBuf`.
        let m = unsafe { &mut *h.cast::<MemBuf>() };
        m.closed = true;
        0
    }
    // SAFETY: `h` points to `MemBuf`.
    unsafe extern "C" fn mem_size(h: *mut c_void) -> u64 {
        // SAFETY: `h` is a valid `&MemBuf`.
        let m = unsafe { &*h.cast::<MemBuf>() };
        u64::try_from(m.data.len()).unwrap_or(u64::MAX)
    }
    // SAFETY: `h` points to `MemBuf`; `base` and `size` are valid out-pointers.
    unsafe extern "C" fn mem_map_active(
        h: *mut c_void,
        base: *mut *mut c_void,
        size: *mut u64,
    ) -> c_int {
        // SAFETY: `h`, `base`, and `size` are non-null valid pointers.
        unsafe {
            let m = &mut *h.cast::<MemBuf>();
            *base = m.data.as_mut_ptr().cast::<c_void>();
            *size = u64::try_from(m.data.len()).unwrap_or(u64::MAX);
        }
        1
    }
    // SAFETY: `h` points to `MemBuf`.
    unsafe extern "C" fn mem_unmap_track(h: *mut c_void, _base: *mut c_void, _size: u64) {
        // SAFETY: `h` is a valid `&mut MemBuf`.
        let m = unsafe { &mut *h.cast::<MemBuf>() };
        m.unmapped += 1;
    }
    // SAFETY: Test-only `GTIFPrintMethod` capturing printed lines and optionally stopping early.
    unsafe extern "C" fn cap_print(line: *mut c_char, aux: *mut c_void) -> c_int {
        // SAFETY: `aux` is `&mut (String, c_int)` and `line` is a valid C string.
        let (buf, ret) = unsafe { &mut *aux.cast::<(String, c_int)>() };
        buf.push_str(&cstr_to_string(line));
        *ret
    }
    // SAFETY: Returns `_GTIFcalloc`-allocated `u16` buffer matching upstream `TIFFMethod.get` ownership.
    unsafe extern "C" fn ok_get_raw(
        _: *mut Tiff,
        tag: u16,
        cnt: *mut c_int,
        val: *mut c_void,
    ) -> c_int {
        if tag == 34735 {
            let buf = _GTIFcalloc(2).cast::<u16>();
            if buf.is_null() {
                return 0;
            }
            // SAFETY: Non-null `_GTIFcalloc` slot and caller `cnt`/`val` slots.
            unsafe {
                buf.write(1);
                cnt.write(1);
                val.cast::<*mut u16>().write(buf);
            }
            return 1;
        }
        0
    }
    // SAFETY: Returns `TagType::Unknown` for every tag.
    unsafe extern "C" fn unknown_type(_: *mut Tiff, _: u16) -> TagTypeRaw {
        TagTypeRaw(TagType::Unknown as u32)
    }
    // SAFETY: Test CSV filename hook returning input pointer unchanged.
    unsafe extern "C" fn id_csv_hook(p: *const c_char) -> *const c_char {
        p
    }
    // SAFETY: Helper callback returning 0 bytes to exercise short EOF (`mem_read_zero`).
    unsafe extern "C" fn mem_read_zero(_: *mut c_void, _: *mut c_void, _: isize) -> isize {
        0
    }
    // SAFETY: Reports 16-byte size so header read requests 8 bytes and hits unexpected EOF.
    unsafe extern "C" fn mem_size_16(_: *mut c_void) -> u64 {
        16
    }
    // SAFETY: Writes 0 bytes to trigger short write error in `ClientCallbackIo::write_at`.
    unsafe extern "C" fn mem_write_zero(_: *mut c_void, _: *mut c_void, _: isize) -> isize {
        0
    }
    // SAFETY: Feeds chunk without trailing `\n` to exercise `!input.ends_with('\n')`.
    unsafe extern "C" fn feed_import_no_nl(line: *mut c_char, aux: *mut c_void) -> c_int {
        // SAFETY: `aux` points to `(&[u8], usize)`.
        let (src, pos) = unsafe { &mut *aux.cast::<(&[u8], usize)>() };
        if *pos >= src.len() {
            return 0;
        }
        let rem = &src[*pos..];
        let len = rem
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(rem.len())
            .min(1000);
        let adv = (len + 1).min(rem.len());
        // SAFETY: `line` has >= 1024 writable bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(rem.as_ptr(), line.cast::<u8>(), len);
            *line.add(len) = 0;
        }
        *pos += adv;
        1
    }

    XTIFFInitialize();
    let dir = std::env::temp_dir().join("libgeotiff_cabi_rust_xtiff");
    let _ = std::fs::create_dir_all(&dir);
    let tif_path = dir.join("test_rust.tif");
    let c_tif = CString::new(tif_path.to_str().expect("utf8")).expect("cstr");
    let key_set = key_set_fn();

    // 1. Write full GeoTIFF with XTIFFOpenExt, PROJ4, scale/tie/keys.
    let wt = XTIFFOpenExt(c_tif.as_ptr(), c"w".as_ptr(), core::ptr::null_mut());
    assert!(!wt.is_null());
    let wg = GTIFNew(wt.cast());
    assert!(!wg.is_null());
    assert_eq!(
        GTIFSetFromProj4(
            wg,
            c"+proj=utm +zone=10 +datum=WGS84 +units=m +no_defs".as_ptr(),
        ),
        1
    );
    // SAFETY: Valid `GTIFKeySet` calls with promoted types matching `TYPE_*`.
    unsafe {
        assert_eq!(key_set(wg, 1025, TagType::Short as u32, 1, 1), 1);
        assert_eq!(
            key_set(wg, 2057, TagType::Double as u32, 1, 6_378_137.0_f64),
            1
        );
        assert_eq!(
            key_set(
                wg,
                1026,
                TagType::Ascii as u32,
                0,
                c"Rust XTIFF Test".as_ptr()
            ),
            1
        );
    }
    assert_eq!(GTIFWriteKeys(wg), 1);
    GTIFFree(wg);
    XTIFFClose(wt);

    // 2. Read with XTIFFOpen("r"), check read-only write fails, normalize, PROJ ctx, Print/Import.
    let rt = XTIFFOpen(c_tif.as_ptr(), c"r".as_ptr());
    assert!(!rt.is_null());
    let rg = GTIFNew(rt.cast());
    assert!(!rg.is_null());
    let mut ver: [c_int; 3] = [0; 3];
    let mut kcnt: c_int = 0;
    GTIFDirectoryInfo(rg, ver.as_mut_ptr(), &raw mut kcnt);
    assert!(kcnt >= 3);
    let mut d_val = 0.0_f64;
    assert_eq!(GTIFKeyGet(rg, 2057, (&raw mut d_val).cast(), 0, 1), 1);
    assert!((d_val - 6_378_137.0).abs() < 1e-6);

    // All 6 EpsgDomain arms via GTIFValueNameEx bypassing static tables:
    for (k, v, needle) in [
        (3072_u32, 25832_i32, "ETRS89"),
        (2048_u32, 4167_i32, "NZGD2000"),
        (2050_u32, 6167_i32, "New Zealand"),
        (2051_u32, 8913_i32, "Oslo"),
        (2056_u32, 7052_i32, "Clarke"),
        (3076_u32, 9036_i32, "kilometre"),
        (2054_u32, 9122_i32, "degree"),
        (3074_u32, 19916_i32, "British"),
    ] {
        let s = cstr_to_string(GTIFValueNameEx(rg, k, v));
        assert!(s.contains(needle), "missing {needle} in {s}");
    }

    let mut own = 0;
    let ctx = GTIFGetPROJContext(rg, 1, &raw mut own);
    assert!(!ctx.is_null() && own == 1);
    let rg_owned = GTIFNew(rt.cast());
    let mut own2 = 0;
    assert!(!GTIFGetPROJContext(rg_owned, 1, &raw mut own2).is_null() && own2 == 1);
    GTIFFree(rg_owned);
    GTIFAttachPROJContext(rg, core::ptr::null_mut());

    let defn = GTIFAllocDefn();
    assert_eq!(GTIFGetDefn(rg, defn), 1);
    let p4 = GTIFGetProj4Defn(defn);
    assert!(!p4.is_null());
    GTIFFreeMemory(p4);
    let defn_txt = dir.join("defn_rust.txt");
    let c_defn = CString::new(defn_txt.to_str().expect("utf8")).expect("cstr");
    // SAFETY: `fopen`/`fclose` with valid C strings.
    let dfp = unsafe { fopen(c_defn.as_ptr(), c"wb".as_ptr()) };
    assert!(!dfp.is_null());
    GTIFPrintDefn(defn, dfp);
    GTIFPrintDefnEx(rg, defn, dfp);
    // SAFETY: Non-null `FILE*`.
    unsafe { fclose(dfp) };
    let (mut x, mut y) = (500_000.0_f64, 4_400_000.0_f64);
    assert_eq!(GTIFProj4ToLatLong(defn, 1, &raw mut x, &raw mut y), 1);
    assert_eq!(GTIFProj4FromLatLong(defn, 1, &raw mut x, &raw mut y), 1);
    assert!((x - 500_000.0).abs() < 1.0 && (y - 4_400_000.0).abs() < 1.0);
    GTIFFreeDefn(defn);

    let mut early = (String::new(), 0 as c_int);
    GTIFPrint(rg, Some(cap_print), (&raw mut early).cast());
    assert!(!early.0.is_empty());
    let mut full = (String::new(), 1 as c_int);
    GTIFPrint(rg, Some(cap_print), (&raw mut full).cast());
    assert!(full.0.contains("Geotiff_Information:") && full.0.contains("GTCitationGeoKey"));

    // Read-only handle write attempt fails cleanly.
    // SAFETY: Sets a key on a read-only `XTIFF` handle to test read-only write rejection.
    unsafe {
        assert_eq!(key_set(rg, 1025, TagType::Short as u32, 1, 2), 1);
    }
    assert_eq!(GTIFWriteKeys(rg), 0);
    GTIFFree(rg);
    XTIFFClose(rt);

    // Append mode open/close + POSIX XTIFFFdOpen / XTIFFFdOpenExt.
    let at = XTIFFOpen(c_tif.as_ptr(), c"a".as_ptr());
    assert!(!at.is_null());
    XTIFFClose(at);
    #[cfg(unix)]
    {
        let fd1 = std::fs::File::open(&tif_path)
            .expect("open fd1")
            .into_raw_fd();
        let ft1 = XTIFFFdOpen(fd1, c_tif.as_ptr(), c"r".as_ptr());
        assert!(!ft1.is_null());
        XTIFFClose(ft1);
        let fd2 = std::fs::File::open(&tif_path)
            .expect("open fd2")
            .into_raw_fd();
        let ft2 = XTIFFFdOpenExt(fd2, c_tif.as_ptr(), c"r".as_ptr(), core::ptr::null_mut());
        assert!(!ft2.is_null());
        XTIFFClose(ft2);
    }

    // 3. SimpleTags + GTIFImport (tiepoints/pixelscale/matrix + FILE* + bad text) + GTIFImageToPCS.
    let imp_text = concat!(
        "Geotiff_Information:\n",
        "   Version: 1\n",
        "   Key_Revision: 1.0\n",
        "   Tagged_Information:\n",
        "      ModelTiepointTag (2,3):\n",
        "         0 0 0\n",
        "         500000 4400000 0\n",
        "      ModelPixelScaleTag (1,3):\n",
        "         10 10 0\n",
        "      ModelTransformationTag (4,4):\n",
        "         10 0 0 500000\n",
        "         0 -10 0 4400000\n",
        "         0 0 1 0\n",
        "         0 0 0 1\n",
        "      End_Of_Tags.\n",
        "   Keyed_Information:\n",
        "      ProjectedCSTypeGeoKey (Short,1): PCS_WGS84_UTM_zone_10N\n",
        "      GeogSemiMajorAxisGeoKey (Double,1): 6378137\n",
        "      GTCitationGeoKey (Ascii,13): \"UTM 10N Test\"\n",
        "      End_Of_Keys.\n",
        "   End_Of_Geotiff.\n",
    );
    let imp_file = dir.join("import_rust.txt");
    std::fs::write(&imp_file, imp_text).expect("write import txt");
    let c_imp = CString::new(imp_file.to_str().expect("utf8")).expect("cstr");
    let st = ST_Create();
    let mut sm = TiffMethod::default();
    GTIFSetSimpleTagsMethods(&raw mut sm);
    if let (Some(sm_set), Some(sm_type)) = (sm.set, sm.tag_type) {
        let mut s_dummy = 1_u16;
        // SAFETY: Direct callback checks on `ST_TIFF*` for invalid tag `9999` and known tags.
        unsafe {
            assert_eq!(sm_set(st.cast(), 9999, 1, (&raw mut s_dummy).cast()), 0);
            assert_eq!(sm_type(st.cast(), 9999).0, TagType::Unknown as u32);
            assert_eq!(sm_type(st.cast(), 34736).0, TagType::Double as u32);
            assert_eq!(sm_type(st.cast(), 34737).0, TagType::Ascii as u32);
        }
    }
    assert_eq!(ST_TagType(9999), -1);
    assert_eq!(ST_TagType(33920), -1);
    let g_imp = GTIFNewSimpleTags(st.cast());
    // SAFETY: Valid `fopen`/`fclose` around `GTIFImport`.
    let ifp = unsafe { fopen(c_imp.as_ptr(), c"rb".as_ptr()) };
    assert!(!ifp.is_null());
    assert_eq!(GTIFImport(g_imp, None, ifp.cast()), 1);
    // SAFETY: Closing open `FILE*`.
    unsafe { fclose(ifp) };
    let mut imp_print = (String::new(), 1 as c_int);
    GTIFPrint(g_imp, Some(cap_print), (&raw mut imp_print).cast());
    assert!(imp_print.0.contains("ModelTiepointTag"));
    assert!(imp_print.0.contains("ModelPixelScaleTag"));
    assert!(imp_print.0.contains("ModelTransformationTag"));
    let mut gget_s = 0_u16;
    assert_eq!(GTIFKeyGet(g_imp, 3072, (&raw mut gget_s).cast(), 0, 1), 1);
    assert_eq!(gget_s, 32610);
    let mut gget_a: [c_char; 32] = [0; 32];
    assert_eq!(GTIFKeyGetASCII(g_imp, 1026, gget_a.as_mut_ptr(), 32), 13);
    let (mut ix, mut iy) = (2.0_f64, 3.0_f64);
    assert_eq!(GTIFImageToPCS(g_imp, &raw mut ix, &raw mut iy), 1);
    assert_eq!(GTIFPCSToImage(g_imp, &raw mut ix, &raw mut iy), 1);
    let mut feed_ok = (imp_text.as_bytes(), 0_usize);
    assert_eq!(
        GTIFImport(g_imp, Some(feed_import), (&raw mut feed_ok).cast()),
        1
    );
    let mut feed_bad = (b"not_geotiff\n".as_slice(), 0_usize);
    assert_eq!(
        GTIFImport(g_imp, Some(feed_import), (&raw mut feed_bad).cast()),
        0
    );
    let mut feed_unsupported_type = (
        concat!(
            "Geotiff_Information:\n",
            "   Version: 1\n",
            "   Key_Revision: 1.0\n",
            "   Tagged_Information:\n",
            "      End_Of_Tags.\n",
            "   Keyed_Information:\n",
            "      GTModelTypeGeoKey (Long,1): 1\n",
            "      End_Of_Keys.\n",
            "   End_Of_Geotiff.\n",
        )
        .as_bytes(),
        0_usize,
    );
    assert_eq!(
        GTIFImport(
            g_imp,
            Some(feed_import),
            (&raw mut feed_unsupported_type).cast(),
        ),
        0
    );
    GTIFFree(g_imp);
    ST_Destroy(st);

    // Extra rlib + merged edge coverage: alloc, normalize non-null outs, default tag_type fallback, CSL/Strtod.
    let alloc_p = _GTIFcalloc(16);
    assert!(!alloc_p.is_null());
    let alloc_p2 = _GTIFrealloc(alloc_p, 32);
    assert!(!alloc_p2.is_null());
    _GTIFFree(alloc_p2);

    let mut norm_name: *mut c_char = core::ptr::null_mut();
    assert_eq!(
        GTIFGetPCSInfo(
            32610,
            &raw mut norm_name,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        1
    );
    GTIFFreeMemory(norm_name);
    let mut trf_method: c_short = 0;
    let mut trf_parms = [0.0_f64; 7];
    assert_eq!(
        GTIFGetProjTRFInfo(
            16010,
            &raw mut norm_name,
            &raw mut trf_method,
            trf_parms.as_mut_ptr(),
        ),
        1
    );
    GTIFFreeMemory(norm_name);
    assert!(cstr_to_string(GTIFDecToDMS(45.5, c"Lat".as_ptr(), 2)).contains('N'));

    let mut no_type_m = TiffMethod {
        get: Some(ok_get_raw),
        set: None,
        tag_type: None,
    };
    let mut dummy_t = 1_u32;
    let g_nt = GTIFNewWithMethods((&raw mut dummy_t).cast(), &raw mut no_type_m);
    if !g_nt.is_null() {
        GTIFFree(g_nt);
    }

    let st_empty_str = ST_Create();
    assert_eq!(
        ST_SetKey(
            st_empty_str,
            34737,
            0,
            STT_ASCII,
            c"".as_ptr().cast_mut().cast(),
        ),
        1
    );
    ST_Destroy(st_empty_str);

    {
        let _cpl_lock = CPL_HANDLER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        gtCPLSetErrorHandler(None);
        // SAFETY: Logs warning with string argument using default stderr handler.
        unsafe {
            cpl_err_fn()(
                CplErr::Warning as c_int,
                1,
                c"warn %s".as_ptr(),
                c"ok".as_ptr(),
            );
        }
        gtCPLErrorReset();
    }
    let csl_oob = gtCSLAddString(core::ptr::null_mut(), c"only".as_ptr());
    assert_eq!(cstr_to_string(gtCSLGetField(csl_oob, 5)), "");
    gtCSLDestroy(csl_oob);
    let csl_esc = gtCSLTokenizeStringComplex(c"a,b,".as_ptr(), c",".as_ptr(), 0, 0);
    assert_eq!(gtCSLCount(csl_esc), 2);
    gtCSLDestroy(csl_esc);
    assert!(GTIFStrtod(c"abc".as_ptr(), core::ptr::null_mut()).abs() < 1e-12);

    // 4. Error callback invocation on missing/corrupt directory and GTIFKeyGet*.
    // SAFETY: Transmuting fixed-arg callback to variadic `GtErrorCallback`.
    let err_cb = unsafe {
        core::mem::transmute::<
            unsafe extern "C" fn(*mut Gtiff, c_int, *const c_char, *const c_char),
            GtErrorCallback,
        >(count_gt_err)
    };
    let st_cb = ST_Create();
    let g_cb = GTIFNewWithMethodsEx(st_cb.cast(), &raw mut sm, err_cb, core::ptr::null_mut());
    assert!(!g_cb.is_null());
    // SAFETY: Setting an inline SHORT key then reading missing/mismatched keys to trigger `err_cb`.
    unsafe {
        assert_eq!(key_set(g_cb, 1024, TagType::Short as u32, 1, 1), 1);
    }
    let mut s_miss = 0_u16;
    let mut d_miss = 0.0_f64;
    let mut a_miss: [c_char; 8] = [0; 8];
    assert_eq!(GTIFKeyGetSHORT(g_cb, 9999, &raw mut s_miss, 0, 1), 0);
    assert_eq!(GTIFKeyGetDOUBLE(g_cb, 1024, &raw mut d_miss, 0, 1), 0);
    assert_eq!(GTIFKeyGetASCII(g_cb, 9999, a_miss.as_mut_ptr(), 8), 0);
    assert_eq!(GTIFKeyGetASCII(g_cb, 1024, a_miss.as_mut_ptr(), 8), 0);
    GTIFFree(g_cb);
    assert!(LOCAL_ERR_CB.load(Ordering::Relaxed) >= 2);
    ST_Destroy(st_cb);

    // 5. XTIFFClientOpenExt active map/unmap + size_proc=None + missing-callback failures.
    let mut mem = MemBuf {
        data: Vec::new(),
        pos: 0,
        closed: false,
        unmapped: 0,
    };
    let ct_w = XTIFFClientOpen(
        c"mem.tif".as_ptr(),
        c"w".as_ptr(),
        (&raw mut mem).cast(),
        Some(mem_read),
        Some(mem_write),
        Some(mem_seek),
        Some(mem_close),
        Some(mem_size),
        None,
        None,
    );
    assert!(!ct_w.is_null());
    let cg_w = GTIFNew(ct_w.cast());
    // SAFETY: Valid `GTIFKeySet` short write.
    unsafe {
        assert_eq!(key_set(cg_w, 3072, TagType::Short as u32, 1, 32618), 1);
    }
    assert_eq!(GTIFWriteKeys(cg_w), 1);
    GTIFFree(cg_w);
    XTIFFClose(ct_w);
    assert!(mem.closed && mem.data.len() > 8);

    mem.pos = 0;
    mem.closed = false;
    let ct_r = XTIFFClientOpenExt(
        c"mem.tif".as_ptr(),
        c"r".as_ptr(),
        (&raw mut mem).cast(),
        Some(mem_read),
        Some(mem_write),
        Some(mem_seek),
        Some(mem_close),
        None,
        Some(mem_map_active),
        Some(mem_unmap_track),
        core::ptr::null_mut(),
    );
    assert!(!ct_r.is_null());
    let cg_r = GTIFNew(ct_r.cast());
    let mut pcs_r = 0_u16;
    assert_eq!(GTIFKeyGetSHORT(cg_r, 3072, &raw mut pcs_r, 0, 1), 1);
    assert_eq!(pcs_r, 32618);
    GTIFFree(cg_r);
    XTIFFClose(ct_r);
    assert_eq!(mem.unmapped, 1);

    // Missing callback error paths: no read_proc on "r", no seek_proc with size_proc=None, no write_proc on "w".
    mem.pos = 0;
    assert!(
        XTIFFClientOpen(
            c"no_read.tif".as_ptr(),
            c"r".as_ptr(),
            (&raw mut mem).cast(),
            None,
            None,
            Some(mem_seek),
            None,
            Some(mem_size),
            None,
            None,
        )
        .is_null()
    );
    mem.pos = 0;
    assert!(
        XTIFFClientOpen(
            c"no_seek.tif".as_ptr(),
            c"r".as_ptr(),
            (&raw mut mem).cast(),
            Some(mem_read),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_null()
    );
    let mut ro_mem = MemBuf {
        data: Vec::new(),
        pos: 0,
        closed: false,
        unmapped: 0,
    };
    let ct_nowrite = XTIFFClientOpen(
        c"no_write.tif".as_ptr(),
        c"w".as_ptr(),
        (&raw mut ro_mem).cast(),
        Some(mem_read),
        None,
        Some(mem_seek),
        None,
        Some(mem_size),
        None,
        None,
    );
    if !ct_nowrite.is_null() {
        let g_nw = GTIFNew(ct_nowrite.cast());
        // SAFETY: Setting key to flush write against missing `write_proc`.
        unsafe {
            let _ = key_set(g_nw, 1025, TagType::Short as u32, 1, 1);
        }
        assert_eq!(GTIFWriteKeys(g_nw), 0);
        GTIFFree(g_nw);
        XTIFFClose(ct_nowrite);
    }

    // 6. Additional rlib + edge coverage paths:
    // - Short EOF in `TIFFReadProc` (`size_proc > 0`, `read_proc -> 0`), short write in `TIFFWriteProc`
    assert!(
        XTIFFClientOpen(
            c"eof.tif".as_ptr(),
            c"r".as_ptr(),
            (&raw mut mem).cast(),
            Some(mem_read_zero),
            None,
            Some(mem_seek),
            None,
            Some(mem_size_16),
            None,
            None,
        )
        .is_null()
    );
    let ct_short_w = XTIFFClientOpen(
        c"short_w.tif".as_ptr(),
        c"w".as_ptr(),
        (&raw mut mem).cast(),
        Some(mem_read_zero),
        Some(mem_write_zero),
        Some(mem_seek),
        None,
        Some(mem_size),
        None,
        None,
    );
    if !ct_short_w.is_null() {
        let g_sw = GTIFNew(ct_short_w.cast());
        // SAFETY: Sets a key then attempts write with 0-byte `write_proc` -> short write error.
        unsafe {
            let _ = key_set(g_sw, 1025, TagType::Short as u32, 1, 1);
        }
        assert_eq!(GTIFWriteKeys(g_sw), 0);
        GTIFFree(g_sw);
        XTIFFClose(ct_short_w);
    }

    // - Null modes in XTIFF*Ext, unregistered handle in XTIFFClose, dir fd in XTIFFFdOpen
    assert!(XTIFFOpenExt(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()).is_null());
    assert!(
        XTIFFFdOpenExt(
            -1,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        )
        .is_null()
    );
    assert!(
        XTIFFClientOpenExt(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            core::ptr::null_mut(),
        )
        .is_null()
    );
    let mut bogus_tif = 1_u32;
    XTIFFClose((&raw mut bogus_tif).cast());
    #[cfg(unix)]
    if let Ok(dir_file) = std::fs::File::open(&dir) {
        let dir_fd = dir_file.into_raw_fd();
        assert!(XTIFFFdOpen(dir_fd, c".".as_ptr(), c"r".as_ptr()).is_null());
    }

    // - _GTIFSetDefaultTIFF unhandled tag types & CMethodsHost empty / unknown tag_type
    let rt_def = XTIFFOpen(c_tif.as_ptr(), c"r".as_ptr());
    assert!(!rt_def.is_null());
    let mut dm = TiffMethod::default();
    _GTIFSetDefaultTIFF(&raw mut dm);
    if let (Some(dg), Some(ds)) = (dm.get, dm.set) {
        let mut cnt: c_int = 0;
        let mut ptr = core::ptr::null_mut::<c_void>();
        // SAFETY: Calls default TIFF get/set directly for non-GeoTIFF tag `256` (`Long`) & `9999` (`Unknown`).
        unsafe {
            assert_eq!(dg(rt_def, 256, &raw mut cnt, (&raw mut ptr).cast()), 0);
            assert_eq!(ds(rt_def, 9999, 1, (&raw mut cnt).cast()), 0);
        }
    }
    let g_def = GTIFNew(rt_def.cast());
    assert!(!g_def.is_null());
    assert_eq!(GTIFSetVersionNumbers(g_def, 1, 1, 1), 1);
    let mut ksz: c_int = 0;
    let mut ktt = TagTypeRaw(0);
    assert_eq!(GTIFKeyInfo(g_def, 1026, &raw mut ksz, &raw mut ktt), 16);
    assert_eq!(ksz, 1);
    assert_eq!(
        GTIFKeyInfo(g_def, 1026, core::ptr::null_mut(), core::ptr::null_mut()),
        16
    );
    assert_eq!(GTIFKeyInfo(g_def, 9999, &raw mut ksz, &raw mut ktt), 0);
    assert_eq!(
        cstr_to_string(GTIFKeyNameEx(g_def, 3072)),
        "ProjectedCRSGeoKey"
    );
    assert_eq!(cstr_to_string(GTIFValueName(1024, 1)), "ModelTypeProjected");
    assert_eq!(
        cstr_to_string(GTIFValueNameEx(g_def, 3072, -1)),
        "Unknown--1"
    );
    assert_eq!(
        cstr_to_string(GTIFValueNameEx(g_def, 2054, 9109)),
        "Code-9109 (microradian)"
    );
    assert!(!cstr_to_string(GTIFValueNameEx(g_def, 3076, 9110)).is_empty());
    assert!(cstr_to_string(GTIFValueNameEx(g_def, 4096, 5703)).contains("NAVD88"));
    assert!(cstr_to_string(GTIFValueNameEx(g_def, 4098, 5103)).contains("Vertical"));
    assert_eq!(
        cstr_to_string(GTIFValueNameEx(g_def, 4098, 32000)),
        "Unknown-32000"
    );
    assert_eq!(GTIFValueCode(1024, c"ModelTypeProjected".as_ptr()), 1);
    assert_eq!(GTIFTagCode(c"ModelPixelScaleTag".as_ptr()), 33550);
    GTIFDirectoryInfo(g_def, core::ptr::null_mut(), core::ptr::null_mut());
    GTIFDirectoryInfo(g_def, ver.as_mut_ptr(), core::ptr::null_mut());
    GTIFDirectoryInfo(g_def, core::ptr::null_mut(), &raw mut kcnt);
    let mut tmp_a: [c_char; 8] = [0; 8];
    let mut one_b = [0_u8; 1];
    assert_eq!(GTIFKeyGet(g_def, 1026, one_b.as_mut_ptr().cast(), 0, 1), 1);
    let mut tmp_s = 0_u16;
    assert_eq!(
        GTIFKeyGetASCII(core::ptr::null_mut(), 1026, tmp_a.as_mut_ptr(), 8),
        0
    );
    assert_eq!(
        GTIFKeyGetSHORT(core::ptr::null_mut(), 1024, &raw mut tmp_s, 0, 1),
        0
    );
    assert_eq!(GTIFKeyGetSHORT(g_def, 9999, &raw mut tmp_s, 0, 0), 0);
    assert_eq!(GTIFKeyGetSHORT(g_def, 1025, &raw mut tmp_s, 10, 0), 0);
    assert_eq!(
        GTIFImageToPCS(core::ptr::null_mut(), &raw mut x, &raw mut y),
        0
    );
    assert_eq!(
        GTIFPCSToImage(core::ptr::null_mut(), &raw mut x, &raw mut y),
        0
    );
    // Insert > MAX_KEYS (100) keys so 101st hits `key_set` failure (`0`).
    // SAFETY: Setting distinct synthetic SHORT keys cleanly within bounds until `MAX_KEYS`.
    unsafe {
        for idx in 0..105_u32 {
            let _ = key_set(g_def, 10_000 + idx, TagType::Short as u32, 1, 1);
        }
        assert_eq!(key_set(g_def, 20_000, TagType::Short as u32, 1, 1), 0);
    }
    let defn_null = GTIFAllocDefn();
    assert_eq!(GTIFGetDefn(core::ptr::null_mut(), defn_null), 0);
    let mut fake_ctx = 1_u32;
    GTIFAttachPROJContext(g_def, (&raw mut fake_ctx).cast());
    assert_eq!(
        GTIFGetPROJContext(g_def, 0, &raw mut own),
        (&raw mut fake_ctx).cast()
    );
    assert_eq!(GTIFGetDefn(g_def, defn_null), 1);
    GTIFAttachPROJContext(g_def, core::ptr::null_mut());
    GTIFFreeDefn(defn_null);
    // Test XTIFFOpenExt with null mode + ST_GetKey with null out pointers.
    let xt_nm = XTIFFOpenExt(c_tif.as_ptr(), core::ptr::null(), core::ptr::null_mut());
    assert!(!xt_nm.is_null());
    XTIFFClose(xt_nm);
    let st_null_outs = ST_Create();
    let mut st_short = 1_u16;
    assert_eq!(
        ST_SetKey(
            st_null_outs,
            34735,
            1,
            STT_SHORT,
            (&raw mut st_short).cast()
        ),
        1
    );
    assert_eq!(
        ST_GetKey(
            st_null_outs,
            34735,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        ),
        1
    );
    ST_Destroy(st_null_outs);
    let mut ep_cpl = core::ptr::null_mut();
    assert!((GTIFStrtod(c"1E2".as_ptr(), &raw mut ep_cpl) - 100.0).abs() < 1e-9);
    assert!(GTIFStrtod(c"abc".as_ptr(), &raw mut ep_cpl).abs() < 1e-12);
    let empty_tok2 = gtCSLTokenizeStringComplex(c"a,\"\"".as_ptr(), c",".as_ptr(), 1, 0);
    assert_eq!(gtCSLCount(empty_tok2), 2);
    gtCSLDestroy(empty_tok2);
    // Print to stdout + import lines without trailing `\n` via callback and `FILE*`.
    GTIFPrint(g_def, None, core::ptr::null_mut());
    let nonl_text = b"Geotiff_Information:\n   Version: 1\n   Key_Revision: 1.0\n   Tagged_Information:\n      End_Of_Tags.\n   Keyed_Information:\n      End_Of_Keys.\n   End_Of_Geotiff.";
    let nonl_path = dir.join("nonl.txt");
    std::fs::write(&nonl_path, nonl_text).expect("write nonl");
    let c_nonl = CString::new(nonl_path.to_str().expect("utf8")).expect("cstr");
    // SAFETY: `fopen`/`fclose` with valid C strings.
    let fp_nonl = unsafe { fopen(c_nonl.as_ptr(), c"rb".as_ptr()) };
    assert!(!fp_nonl.is_null());
    assert_eq!(GTIFImport(g_def, None, fp_nonl.cast()), 1);
    // SAFETY: Closing open `FILE*`.
    unsafe { fclose(fp_nonl) };
    let mut feed_nonl = (nonl_text.as_slice(), 0_usize);
    assert_eq!(
        GTIFImport(g_def, Some(feed_import_no_nl), (&raw mut feed_nonl).cast()),
        1
    );
    GTIFFree(g_def);
    XTIFFClose(rt_def);

    // - Empty TiffMethod (None/None/None) & Unknown tag_type with valid `get`
    let mut dummy_bag = 1_u32;
    let mut empty_m = TiffMethod::default();
    let g_empty = GTIFNewWithMethods((&raw mut dummy_bag).cast(), &raw mut empty_m);
    assert!(!g_empty.is_null());
    // SAFETY: Writes key then calls `GTIFWriteKeys` against `methods.set == None`.
    unsafe {
        assert_eq!(key_set(g_empty, 1025, TagType::Short as u32, 1, 1), 1);
    }
    assert_eq!(GTIFWriteKeys(g_empty), 0);
    GTIFFree(g_empty);

    let mut unk_m = TiffMethod {
        get: Some(ok_get_raw),
        set: None,
        tag_type: Some(unknown_type),
    };
    let g_unk = GTIFNewWithMethods((&raw mut dummy_bag).cast(), &raw mut unk_m);
    assert!(!g_unk.is_null());
    GTIFFree(g_unk);
    {
        // SAFETY: Returns invalid raw tag type `99` to exercise `CMethodsHost::tag_type` fallback.
        unsafe extern "C" fn raw_invalid_type(_: *mut Tiff, _: u16) -> TagTypeRaw {
            TagTypeRaw(99)
        }
        let mut bad_type_m = TiffMethod {
            get: Some(ok_get_raw),
            set: None,
            tag_type: Some(raw_invalid_type),
        };
        let g_bt = GTIFNewWithMethods((&raw mut dummy_bag).cast(), &raw mut bad_type_m);
        assert!(g_bt.is_null());
    }

    // - CPL/CSL/Hook/memcpy extra rlib coverage
    let mut overlap = *b"abcdefgh";
    _GTIFmemcpy(overlap.as_mut_ptr().cast(), overlap.as_ptr().cast(), 4);
    let cp_p = gtCPLMalloc(8);
    let cp_p2 = gtCPLRealloc(cp_p, 32);
    assert!(!cp_p2.is_null());
    _GTIFFree(cp_p2);
    let _cpl_lock = CPL_HANDLER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    gtSetCSVFilenameHook(Some(id_csv_hook));
    gtSetCSVFilenameHook(None);
    gt_CPLAssert(c"1 == 0".as_ptr(), c"test.rs".as_ptr(), 9);
    gtCPLErrorReset();
    let mut csl = core::ptr::null_mut();
    csl = gtCSLAddString(csl, c"first".as_ptr());
    csl = gtCSLAddString(csl, c"second".as_ptr());
    assert_eq!(cstr_to_string(gtCSLGetField(csl, 1)), "second");
    let csl_dup = gtCSLDuplicate(csl);
    assert_eq!(gtCSLCount(csl_dup), 2);
    gtCSLDestroy(csl_dup);
    gtCSLDestroy(csl);
    let toks = gtCSLTokenizeString(c"alpha \"beta gamma\"".as_ptr());
    assert_eq!(gtCSLCount(toks), 2);
    gtCSLDestroy(toks);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn client_callback_seek_errors() {
    // SAFETY: Test-only `TIFFReadWriteProc` / `TIFFSeekProc` / `TIFFSizeProc` helpers.
    unsafe extern "C" fn ok_rw(_: *mut c_void, _: *mut c_void, sz: isize) -> isize {
        sz
    }
    // SAFETY: Failing seek proc returning `u64::MAX`.
    unsafe extern "C" fn bad_seek(_: *mut c_void, _: u64, _: c_int) -> u64 {
        u64::MAX
    }
    // SAFETY: Reports 16 bytes so `"r"` read hits `bad_seek` inside `ClientCallbackIo::read_at`.
    unsafe extern "C" fn fixed_size(_: *mut c_void) -> u64 {
        16
    }

    assert!(
        XTIFFClientOpen(
            c"seek_r.tif".as_ptr(),
            c"r".as_ptr(),
            core::ptr::null_mut(),
            Some(ok_rw),
            None,
            Some(bad_seek),
            None,
            Some(fixed_size),
            None,
            None,
        )
        .is_null()
    );
    let wt = XTIFFClientOpen(
        c"seek_w.tif".as_ptr(),
        c"w".as_ptr(),
        core::ptr::null_mut(),
        Some(ok_rw),
        Some(ok_rw),
        Some(bad_seek),
        None,
        Some(fixed_size),
        None,
        None,
    );
    if !wt.is_null() {
        let g = GTIFNew(wt.cast());
        // SAFETY: Sets a key then writes to trigger `bad_seek` inside `ClientCallbackIo::write_at`.
        unsafe {
            let _ = key_set_fn()(g, 1025, TagType::Short as u32, 1, 1);
        }
        assert_eq!(GTIFWriteKeys(g), 0);
        GTIFFree(g);
        XTIFFClose(wt);
    }
}

#[test]
fn extra_edge_branches_for_cabi_coverage() {
    XTIFFInitialize();
    let dir = std::env::temp_dir().join("libgeotiff_cabi_cov_extra");
    let _ = std::fs::create_dir_all(&dir);
    let blank_tif = dir.join("blank.tif");
    let c_blank = std::ffi::CString::new(blank_tif.to_str().expect("utf8")).expect("cstr");
    // Open writable XTIFF with 0 tags set & close immediately to exercise ensure_writable_image_defaults.
    let wt_blank = XTIFFOpen(c_blank.as_ptr(), c"w".as_ptr());
    assert!(!wt_blank.is_null());
    XTIFFClose(wt_blank);

    // Reopen read-only + GTIFNew to confirm blank TIFF opens cleanly, then exercise bad fd/mode/null error paths.
    let rt_blank = XTIFFOpen(c_blank.as_ptr(), c"r".as_ptr());
    assert!(!rt_blank.is_null());
    let g_blank = GTIFNew(rt_blank.cast());
    assert!(!g_blank.is_null());
    assert_eq!(GTIFWriteKeys(g_blank), 1);
    GTIFFree(g_blank);
    XTIFFClose(rt_blank);

    assert!(XTIFFFdOpen(-1, c"mem".as_ptr(), c"r".as_ptr()).is_null());
    assert!(XTIFFFdOpenExt(-1, c"mem".as_ptr(), c"r".as_ptr(), core::ptr::null_mut()).is_null());
    let missing = dir.join("does_not_exist/sub/file.tif");
    let c_missing = std::ffi::CString::new(missing.to_str().expect("utf8")).expect("cstr");
    assert!(XTIFFOpenExt(c_missing.as_ptr(), c"r".as_ptr(), core::ptr::null_mut()).is_null());
    assert!(XTIFFOpen(c_blank.as_ptr(), c"z".as_ptr()).is_null());
    assert!(
        XTIFFClientOpenExt(
            c"bad_mode".as_ptr(),
            c"z".as_ptr(),
            core::ptr::null_mut(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            core::ptr::null_mut(),
        )
        .is_null()
    );

    // ST_SetKey invalid tag type & empty inputs + gtCSL null edge cases.
    let st = ST_Create();
    let mut s_val = 7_u16;
    assert_eq!(
        ST_SetKey(st, 34735, 0, STT_SHORT, (&raw mut s_val).cast()),
        0
    );
    assert_eq!(ST_SetKey(st, 34735, 1, 99, (&raw mut s_val).cast()), 0);
    assert_eq!(
        ST_SetKey(st, 34736, 0, STT_DOUBLE, (&raw mut s_val).cast()),
        0
    );
    let mut d_val = 42.0_f64;
    assert_eq!(
        ST_SetKey(st, 34736, 1, STT_DOUBLE, (&raw mut d_val).cast()),
        1
    );
    assert_eq!(
        ST_SetKey(st, 34737, 4, STT_ASCII, c"ABCD".as_ptr().cast_mut().cast()),
        1
    );
    assert_eq!(
        ST_SetKey(st, 34737, 4, STT_ASCII, c"WXYZ".as_ptr().cast_mut().cast()),
        1
    );
    ST_Destroy(st);

    assert!(gtCSLAddString(core::ptr::null_mut(), core::ptr::null()).is_null());
    assert!(gtCSLDuplicate(core::ptr::null_mut()).is_null());
    assert_eq!(cstr_to_string(gtCSLGetField(core::ptr::null_mut(), 0)), "");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave3c_safety_ownership_and_bounds_edges() {
    type CplErrorFn = unsafe extern "C" fn(c_int, c_int, *const c_char, ...);
    static ASCII_SET_COUNT: AtomicUsize = AtomicUsize::new(usize::MAX);
    static INIT_ERR_SAW_NONNULL: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: `_GTIFcalloc` directory getter returning `SHORT` (`34735`), `DOUBLE` (`cnt = 0`), and `ASCII` (`34737`).
    unsafe extern "C" fn custom_get(
        _: *mut Tiff,
        tag: u16,
        cnt: *mut c_int,
        val: *mut c_void,
    ) -> c_int {
        if tag == 34735 {
            let p = _GTIFcalloc(16).cast::<u16>();
            // SAFETY: Allocated 8 `u16` items `[1,1,0,1, 1024,0,1,2]`.
            unsafe {
                core::slice::from_raw_parts_mut(p, 8).copy_from_slice(&[1, 1, 0, 1, 1024, 0, 1, 2]);
                cnt.write(8);
                val.cast::<*mut u16>().write(p);
            }
            return 1;
        }
        if tag == 34736 {
            let p = _GTIFcalloc(8);
            // SAFETY: Non-null `_GTIFcalloc` pointer with `cnt = 0` exercises drop-free on `count <= 0`.
            unsafe {
                cnt.write(0);
                val.cast::<*mut c_void>().write(p);
            }
            return 1;
        }
        if tag == 34737 {
            let p = _GTIFcalloc(4).cast::<u8>();
            // SAFETY: Allocated 4 bytes `"Hi|\0"` to exercise ASCII custom `get` + ownership drop.
            unsafe {
                core::slice::from_raw_parts_mut(p, 4).copy_from_slice(b"Hi|\0");
                cnt.write(4);
                val.cast::<*mut u8>().write(p);
            }
            return 1;
        }
        0
    }
    // SAFETY: Records `count` passed by `CMethodsHost::set_tag` for tag `34737`.
    unsafe extern "C" fn custom_set(_: *mut Tiff, tag: u16, cnt: c_int, _: *mut c_void) -> c_int {
        if tag == 34737 {
            ASCII_SET_COUNT.store(
                usize::try_from(cnt).unwrap_or(usize::MAX),
                Ordering::Relaxed,
            );
        }
        1
    }
    // SAFETY: Standard GeoTIFF tag types.
    unsafe extern "C" fn custom_type(_: *mut Tiff, tag: u16) -> TagTypeRaw {
        let t = match tag {
            34735 => TagType::Short,
            34736 => TagType::Double,
            34737 => TagType::Ascii,
            _ => TagType::Unknown,
        };
        TagTypeRaw(t as c_uint)
    }
    // SAFETY: Test-only `GTErrorCallback` invoked by `make_error_callback` with `(gtif, level, "%s", c_msg)`.
    unsafe extern "C" fn init_err_cb(
        gtif: *mut Gtiff,
        _level: c_int,
        _fmt: *const c_char,
        _msg: *const c_char,
    ) {
        if !gtif.is_null() && !GTIFGetUserData(gtif).is_null() {
            INIT_ERR_SAW_NONNULL.fetch_add(1, Ordering::Relaxed);
        }
    }
    // SAFETY: Directory with invalid double tag count/offset triggers error callback during `read_keys()`.
    unsafe extern "C" fn bad_init_get(
        _: *mut Tiff,
        tag: u16,
        cnt: *mut c_int,
        val: *mut c_void,
    ) -> c_int {
        if tag == 34735 {
            let p = _GTIFcalloc(16).cast::<u16>();
            // Key 2057 expects DOUBLE, location=34736 count=1 offset=999 (OOB triggers error/warning).
            // SAFETY: Allocated 8 `u16` items.
            unsafe {
                core::slice::from_raw_parts_mut(p, 8)
                    .copy_from_slice(&[1, 1, 0, 1, 2057, 34736, 1, 999]);
                cnt.write(8);
                val.cast::<*mut u16>().write(p);
            }
            return 1;
        }
        0
    }
    // SAFETY: Intentionally returns `rem + 1` to test `n > rem` bounds check in `ClientCallbackIo`.
    unsafe extern "C" fn bad_overrw(_: *mut c_void, _: *mut c_void, rem: isize) -> isize {
        rem + 1
    }
    // SAFETY: Reports 64-byte size.
    unsafe extern "C" fn size_64(_: *mut c_void) -> u64 {
        64
    }
    // SAFETY: Dummy seek.
    unsafe extern "C" fn seek_zero(_: *mut c_void, _: u64, _: c_int) -> u64 {
        0
    }

    // SAFETY: `gtCPLError` is a `#[unsafe(naked)]` variadic C ABI trampoline.
    let cpl_err: CplErrorFn =
        unsafe { core::mem::transmute::<unsafe extern "C" fn(), CplErrorFn>(gtCPLError) };

    // 1. Huge width specifier in `gtCPLError` formats via bounded stack `SliceByteSink` without OOM.
    {
        let _cpl_lock = CPL_HANDLER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        gtCPLSetErrorHandler(None);
        gtCPLErrorReset();
        // SAFETY: Valid format string and `c_int` argument matching `%200000000d`.
        unsafe {
            cpl_err(
                CplErr::Log as c_int,
                CPLE_APP_DEFINED,
                c"%200000000d".as_ptr(),
                1_i32,
            );
        }
        let len = cstr_to_string(gtCPLGetLastErrorMsg()).len();
        assert_eq!(len, 4095);
        gtCPLErrorReset();
    }

    // 2. `proj4_batch` supports aliased `x == y` and unaligned coordinate buffers without UB.
    let st = ST_Create();
    let g = GTIFNewSimpleTags(st.cast());
    assert!(!g.is_null());
    // SAFETY: `GTIFKeySet` is a `#[unsafe(naked)]` C variadic trampoline.
    let key_set: unsafe extern "C" fn(*mut Gtiff, c_uint, c_uint, c_int, ...) -> c_int = unsafe {
        core::mem::transmute::<
            unsafe extern "C" fn(*mut Gtiff, c_uint, c_uint, c_int) -> c_int,
            unsafe extern "C" fn(*mut Gtiff, c_uint, c_uint, c_int, ...) -> c_int,
        >(GTIFKeySet)
    };
    // SAFETY: Valid handle + `TYPE_SHORT` scalars.
    unsafe {
        assert_eq!(key_set(g, 1024, TagType::Short as u32, 1, 1), 1);
        assert_eq!(key_set(g, 3072, TagType::Short as u32, 1, 32610), 1);
    }
    let defn = GTIFAllocDefn();
    assert!(!defn.is_null());
    assert_eq!(GTIFGetDefn(g, defn), 1);
    let mut aliased = [500_000.0_f64, 500_000.0_f64];
    assert_eq!(
        GTIFProj4ToLatLong(defn, 2, aliased.as_mut_ptr(), aliased.as_mut_ptr()),
        1
    );
    assert_eq!(
        GTIFProj4FromLatLong(defn, 2, aliased.as_mut_ptr(), aliased.as_mut_ptr()),
        1
    );
    let mut unaligned_xy = [0_u8; 24];
    unaligned_xy[1..9].copy_from_slice(&500_000.0_f64.to_ne_bytes());
    unaligned_xy[9..17].copy_from_slice(&4_400_000.0_f64.to_ne_bytes());
    assert_eq!(
        GTIFProj4ToLatLong(
            defn,
            1,
            unaligned_xy[1..].as_mut_ptr().cast(),
            unaligned_xy[9..].as_mut_ptr().cast()
        ),
        1
    );
    GTIFFreeDefn(defn);
    GTIFFree(g);

    // 3. `ST_SetKey` with unaligned SHORT/DOUBLE + `simple_tags_get` returning `_GTIFcalloc` copies.
    let mut un_s = [0_u8; 5];
    un_s[1..3].copy_from_slice(&1024_u16.to_ne_bytes());
    un_s[3..5].copy_from_slice(&1_u16.to_ne_bytes());
    assert_eq!(
        ST_SetKey(st, 34735, 2, STT_SHORT, un_s[1..].as_mut_ptr().cast()),
        1
    );
    let mut un_d = [0_u8; 9];
    un_d[1..9].copy_from_slice(&42.5_f64.to_ne_bytes());
    assert_eq!(
        ST_SetKey(st, 34736, 1, STT_DOUBLE, un_d[1..].as_mut_ptr().cast()),
        1
    );
    assert_eq!(
        ST_SetKey(
            st,
            34737,
            0,
            STT_ASCII,
            c"Hello|".as_ptr().cast_mut().cast()
        ),
        1
    );
    let mut sm = TiffMethod {
        get: None,
        set: None,
        tag_type: None,
    };
    GTIFSetSimpleTagsMethods(&raw mut sm);
    let get_fn = sm.get.expect("simple_tags_get");
    for tag in [34735_u16, 34736_u16, 34737_u16] {
        let mut cnt: c_int = 0;
        let mut out: *mut c_void = core::ptr::null_mut();
        // SAFETY: `simple_tags_get` returns `_GTIFcalloc` copies freed via `_GTIFFree`.
        unsafe {
            assert_eq!(
                get_fn(
                    st.cast(),
                    tag,
                    &raw mut cnt,
                    (&raw mut out).cast::<c_void>()
                ),
                1
            );
            assert!(!out.is_null() && cnt > 0);
            _GTIFFree(out);
        }
    }
    // Null args & unknown tag on `simple_tags_get`.
    // SAFETY: Testing explicit null guards in `simple_tags_get`.
    unsafe {
        assert_eq!(
            get_fn(
                core::ptr::null_mut(),
                34735,
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            0
        );
        let mut cnt: c_int = 0;
        let mut out: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            get_fn(st.cast(), 9999, &raw mut cnt, (&raw mut out).cast()),
            0
        );
    }
    ST_Destroy(st);

    // 4. `CMethodsHost::set_tag` passes `count = 0` for `TIFFTAG_GEOASCIIPARAMS` & frees custom `get` buffers.
    // SAFETY: Matches `GTErrorCallback` variadic C ABI signature when invoked with `("%s", msg)`.
    let init_cb: GtErrorCallback = Some(unsafe {
        core::mem::transmute::<
            unsafe extern "C" fn(*mut Gtiff, c_int, *const c_char, *const c_char),
            unsafe extern "C" fn(*mut Gtiff, c_int, *const c_char, ...),
        >(init_err_cb)
    });
    let mut cookie = 77_i32;
    let mut bad_init_m = TiffMethod {
        get: Some(bad_init_get),
        set: Some(custom_set),
        tag_type: Some(custom_type),
    };
    let mut fake_tif = 1_u8;
    let cg_bad_init = GTIFNewWithMethodsEx(
        (&raw mut fake_tif).cast(),
        &raw mut bad_init_m,
        init_cb,
        (&raw mut cookie).cast(),
    );
    if !cg_bad_init.is_null() {
        GTIFFree(cg_bad_init);
    }
    let mut cm = TiffMethod {
        get: Some(custom_get),
        set: Some(custom_set),
        tag_type: Some(custom_type),
    };
    let cg = GTIFNewWithMethodsEx(
        (&raw mut fake_tif).cast(),
        &raw mut cm,
        init_cb,
        (&raw mut cookie).cast(),
    );
    assert!(!cg.is_null());
    // SAFETY: Sets an ASCII key and flushes via `custom_set`.
    unsafe {
        assert_eq!(
            key_set(cg, 1026, TagType::Ascii as u32, 0, c"Hello".as_ptr()),
            1
        );
    }
    assert_eq!(GTIFWriteKeys(cg), 1);
    assert_eq!(ASCII_SET_COUNT.load(Ordering::Relaxed), 0);
    GTIFFree(cg);

    // 5. `ClientCallbackIo` rejects callback `read` / `write` returning `n > rem`.
    let mut dummy_h = 0_u8;
    assert!(
        XTIFFClientOpen(
            c"overread.tif".as_ptr(),
            c"r".as_ptr(),
            (&raw mut dummy_h).cast(),
            Some(bad_overrw),
            None,
            Some(seek_zero),
            None,
            Some(size_64),
            None,
            None,
        )
        .is_null()
    );
    let cw = XTIFFClientOpen(
        c"overwrite.tif".as_ptr(),
        c"w".as_ptr(),
        (&raw mut dummy_h).cast(),
        Some(bad_overrw),
        Some(bad_overrw),
        Some(seek_zero),
        None,
        Some(size_64),
        None,
        None,
    );
    if !cw.is_null() {
        let gw = GTIFNew(cw.cast());
        // SAFETY: Valid key write whose `GTIFWriteKeys` flush triggers `bad_overrw` (`n > rem`).
        unsafe {
            let _ = key_set(gw, 1025, TagType::Short as u32, 1, 1);
        }
        assert_eq!(GTIFWriteKeys(gw), 0);
        GTIFFree(gw);
        XTIFFClose(cw);
    }

    // 6. `HotKeySlot` scalar write-back cache: hit, dirty overwrite, collision eviction, slow-read flush, and bulk flush/invalidate.
    let hot_st = ST_Create();
    assert!(!hot_st.is_null());
    let gh = GTIFNewSimpleTags(hot_st.cast());
    assert!(!gh.is_null());
    // Keys 1024 and 2051 collide on `(k ^ (k >> 10)) & 15 == 1`.
    // SAFETY: Valid scalar short/double/removal calls on `gh`.
    unsafe {
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 1), 1);
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 2), 1);
        let mut s_val = 0_u16;
        assert_eq!(GTIFKeyGetSHORT(gh, 1024, &raw mut s_val, 0, 1), 1);
        assert_eq!(s_val, 2);
        // Dirty key 1024 evicted by colliding key 2051.
        assert_eq!(key_set(gh, 2051, TagType::Short as u32, 1, 3), 1);
        assert_eq!(key_set(gh, 2051, TagType::Short as u32, 1, 4), 1);
        // Slow `count == 2` read flushes dirty key 2051 before reading `inner`.
        let mut s_pair = [0_u16; 2];
        assert_eq!(GTIFKeyGetSHORT(gh, 2051, s_pair.as_mut_ptr(), 0, 2), 1);
        assert_eq!(s_pair[0], 4);
        // Dirty key 1024 flushed when `count == 2` read targets colliding key 2051.
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 1), 1);
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 2), 1);
        assert_eq!(GTIFKeyGetSHORT(gh, 2051, s_pair.as_mut_ptr(), 0, 2), 1);
        assert_eq!(GTIFKeyGetSHORT(gh, 1024, &raw mut s_val, 0, 1), 1);
        assert_eq!(s_val, 2);
        // Dirty scalar double cache hit, update, `GTIFGetDefn` flush, and type change / removal.
        assert_eq!(key_set(gh, 3076, TagType::Double as u32, 1, 1.25_f64), 1);
        assert_eq!(key_set(gh, 3076, TagType::Double as u32, 1, 2.5_f64), 1);
        let mut d_val = 0.0_f64;
        assert_eq!(GTIFKeyGetDOUBLE(gh, 3076, &raw mut d_val, 0, 1), 1);
        assert!((d_val - 2.5).abs() < 1e-12);
        let defn = GTIFAllocDefn();
        assert!(!defn.is_null());
        assert_eq!(GTIFGetDefn(gh, defn), 1);
        GTIFFreeDefn(defn);
        assert_eq!(key_set(gh, 3076, TagType::Double as u32, 1, 3.5_f64), 1);
        assert_eq!(key_set(gh, 3076, TagType::Unknown as u32, 0, 0), 0);
        // Removing key 3076 also clears cached slot, and `GTIFSetFromProj4` invalidates dirty slots.
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 88), 1);
        assert_eq!(key_set(gh, 1024, TagType::Short as u32, 1, 99), 1);
        let mut s_dirty = 0_u16;
        assert_eq!(
            GTIFSetFromProj4(gh, c"+proj=utm +zone=10 +datum=WGS84".as_ptr()),
            1
        );
        assert_eq!(GTIFKeyGetSHORT(gh, 1024, &raw mut s_dirty, 0, 1), 1);
        assert_eq!(s_dirty, 1);
        // Dirty scalar double flush on colliding `GTIFKeyGetDOUBLE` + error/bounds arms.
        assert_eq!(key_set(gh, 3076, TagType::Double as u32, 1, 4.25_f64), 1);
        assert_eq!(key_set(gh, 3076, TagType::Double as u32, 1, 5.5_f64), 1);
        let mut d_pair = [0.0_f64; 2];
        assert_eq!(GTIFKeyGetDOUBLE(gh, 3092, d_pair.as_mut_ptr(), 0, 2), 1);
        assert!((d_pair[0] - 0.9996).abs() < 1e-12);
        assert_eq!(GTIFKeyGetDOUBLE(gh, 3076, d_pair.as_mut_ptr(), 0, 1), 1);
        assert!((d_pair[0] - 5.5).abs() < 1e-12);
        assert_eq!(GTIFKeyGetDOUBLE(gh, u32::MAX, d_pair.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFKeyGetDOUBLE(gh, 3076, d_pair.as_mut_ptr(), 5, 0), 0);
        assert_eq!(GTIFKeyGetDOUBLE(gh, 1024, d_pair.as_mut_ptr(), 0, 1), 0);
        assert_eq!(GTIFWriteKeys(gh), 1);
    }
    GTIFFree(gh);
    ST_Destroy(hot_st);

    // 6b. `HotKeySlot` cache invalidation on partial failure in `GTIFImport` and `GTIFSetFromProj4` (`SAFE-S2T11-R2-003`).
    assert!(GTIFGetUserData(core::ptr::null_mut()).is_null());
    {
        let st_imp = ST_Create();
        let g_imp = GTIFNewSimpleTags(st_imp.cast());
        assert!(!g_imp.is_null());
        // SAFETY: Populates 100 keys (`MAX_KEYS`), warms `HotKeySlot` for 1024 to `5`, then triggers partial `GTIFImport` failure.
        unsafe {
            assert_eq!(key_set(g_imp, 1024, TagType::Short as u32, 1, 1), 1);
            for off in 0_u32..99 {
                assert_eq!(key_set(g_imp, 11000 + off, TagType::Short as u32, 1, 1), 1);
            }
            assert_eq!(key_set(g_imp, 1024, TagType::Short as u32, 1, 5), 1);
            let mut v = 0_u16;
            assert_eq!(GTIFKeyGetSHORT(g_imp, 1024, &raw mut v, 0, 1), 1);
            assert_eq!(v, 5);
        }
        let partial_imp = concat!(
            "Geotiff_Information:\n",
            "   Version: 1\n",
            "   Key_Revision: 1.0\n",
            "   Tagged_Information:\n",
            "      End_Of_Tags.\n",
            "   Keyed_Information:\n",
            "      GTModelTypeGeoKey (Short,1): ModelTypeGeographic\n",
            "      Unknown-11200 (Short,1): Unknown-9\n",
            "      End_Of_Keys.\n",
            "   End_Of_Geotiff.\n",
        );
        let mut imp_feed = (partial_imp.as_bytes(), 0_usize);
        assert_eq!(
            GTIFImport(g_imp, Some(feed_import), (&raw mut imp_feed).cast()),
            0
        );
        let mut after_imp = 0_u16;
        assert_eq!(GTIFKeyGetSHORT(g_imp, 1024, &raw mut after_imp, 0, 1), 1);
        assert_eq!(after_imp, 2);
        GTIFFree(g_imp);
        ST_Destroy(st_imp);

        let st_p4 = ST_Create();
        let g_p4 = GTIFNewSimpleTags(st_p4.cast());
        assert!(!g_p4.is_null());
        // SAFETY: Populates 99 keys with `1024 = 2` cached in `HotKeySlot`; `GTIFSetFromProj4` mutates `1024 -> 1` before hitting `MAX_KEYS`.
        unsafe {
            assert_eq!(key_set(g_p4, 1024, TagType::Short as u32, 1, 2), 1);
            for off in 0_u32..98 {
                assert_eq!(key_set(g_p4, 11000 + off, TagType::Short as u32, 1, 1), 1);
            }
            let mut v = 0_u16;
            assert_eq!(GTIFKeyGetSHORT(g_p4, 1024, &raw mut v, 0, 1), 1);
            assert_eq!(v, 2);
        }
        assert_eq!(
            GTIFSetFromProj4(g_p4, c"+proj=utm +zone=10 +datum=WGS84".as_ptr()),
            0
        );
        let mut after_p4 = 0_u16;
        assert_eq!(GTIFKeyGetSHORT(g_p4, 1024, &raw mut after_p4, 0, 1), 1);
        assert_eq!(after_p4, 1);
        GTIFFree(g_p4);
        ST_Destroy(st_p4);

        // SimpleTags zero-alloc `GTIFImageToPCS` / `GTIFPCSToImage` scale+tiepoint, matrix4x4, and wrong-type handling.
        let st_tr = ST_Create();
        let mut scale = [10.0_f64, 10.0, 0.0];
        let mut tie = [0.0_f64, 0.0, 0.0, 500_000.0, 4_000_000.0, 0.0];
        assert_eq!(
            ST_SetKey(st_tr, 33550, 3, STT_DOUBLE, scale.as_mut_ptr().cast()),
            1
        );
        assert_eq!(
            ST_SetKey(st_tr, 33922, 6, STT_DOUBLE, tie.as_mut_ptr().cast()),
            1
        );
        let g_tr = GTIFNewSimpleTags(st_tr.cast());
        let (mut tx, mut ty) = (2.0_f64, 3.0_f64);
        assert_eq!(GTIFImageToPCS(g_tr, &raw mut tx, &raw mut ty), 1);
        assert!((tx - 500_020.0).abs() < 1e-9 && (ty - 3_999_970.0).abs() < 1e-9);
        assert_eq!(GTIFPCSToImage(g_tr, &raw mut tx, &raw mut ty), 1);
        assert!((tx - 2.0).abs() < 1e-9 && (ty - 3.0).abs() < 1e-9);
        let mut bad_short = 1_u16;
        assert_eq!(
            ST_SetKey(st_tr, 34264, 1, STT_SHORT, (&raw mut bad_short).cast()),
            1
        );
        assert_eq!(GTIFImageToPCS(g_tr, &raw mut tx, &raw mut ty), 0);
        let mut bad_ascii = *b"bad\0";
        assert_eq!(
            ST_SetKey(
                st_tr,
                33550,
                0,
                geotiff::abi_types::STT_ASCII,
                bad_ascii.as_mut_ptr().cast()
            ),
            1
        );
        assert_eq!(GTIFImageToPCS(g_tr, &raw mut tx, &raw mut ty), 0);
        GTIFFree(g_tr);
        ST_Destroy(st_tr);

        // `CMethodsHost::get_double_tag_into` integration coverage for `XtiffHandle`, null-get, and custom callbacks.
        {
            // SAFETY: Allocates C buffers owned by `CMethodsHost` (`FreeOnDrop`) to exercise custom callback `get_double_tag_into`.
            unsafe extern "C" fn custom_tr_get(
                _tif: *mut geotiff::abi_types::Tiff,
                tag: geotiff::abi_types::PinfoT,
                count: *mut core::ffi::c_int,
                val: *mut core::ffi::c_void,
            ) -> core::ffi::c_int {
                let vals: &[f64] = match tag {
                    33550 => &[10.0, 10.0, 0.0],
                    33922 => &[0.0, 0.0, 0.0, 500_000.0, 4_000_000.0, 0.0],
                    34264 => &[1.0, 0.0],
                    _ => return 0,
                };
                let bytes = core::mem::size_of_val(vals);
                let ptr = geotiff::_GTIFcalloc(isize::try_from(bytes).unwrap_or(0));
                if ptr.is_null() {
                    return 0;
                }
                // SAFETY: `ptr` is writable for `bytes` bytes and `count`/`val` are valid out pointers.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        vals.as_ptr().cast::<u8>(),
                        ptr.cast::<u8>(),
                        bytes,
                    );
                    count.write(core::ffi::c_int::try_from(vals.len()).unwrap_or(0));
                    val.cast::<*mut core::ffi::c_void>().write(ptr);
                }
                1
            }
            // SAFETY: Maps `33550`/`33922` to Double, `34264` to Short, else Unknown.
            unsafe extern "C" fn custom_tr_type(
                _tif: *mut geotiff::abi_types::Tiff,
                tag: geotiff::abi_types::PinfoT,
            ) -> geotiff::abi_types::TagTypeRaw {
                let tt = match tag {
                    33550 | 33922 => TagType::Double,
                    34264 => TagType::Short,
                    _ => TagType::Unknown,
                };
                geotiff::abi_types::TagTypeRaw::from_type(tt)
            }
            // SAFETY: Maps `33550`/`33922` to Double and skips `34264` as Unknown.
            unsafe extern "C" fn custom_tr_type_ok(
                _tif: *mut geotiff::abi_types::Tiff,
                tag: geotiff::abi_types::PinfoT,
            ) -> geotiff::abi_types::TagTypeRaw {
                let tt = match tag {
                    33550 | 33922 => TagType::Double,
                    _ => TagType::Unknown,
                };
                geotiff::abi_types::TagTypeRaw::from_type(tt)
            }

            let xtr_path =
                std::env::temp_dir().join(format!("geotiff_w3c_xtr_{}.tif", std::process::id()));
            let c_xtr = std::ffi::CString::new(xtr_path.to_str().expect("utf8")).expect("cstr");
            let xt_tr = XTIFFOpen(c_xtr.as_ptr(), c"w".as_ptr());
            assert!(!xt_tr.is_null());
            let g_xt_tr = GTIFNew(xt_tr.cast());
            assert!(!g_xt_tr.is_null());
            assert_eq!(GTIFImageToPCS(g_xt_tr, &raw mut tx, &raw mut ty), 0);
            let mut dm = core::mem::MaybeUninit::<geotiff::abi_types::TiffMethod>::uninit();
            geotiff::_GTIFSetDefaultTIFF(dm.as_mut_ptr());
            // SAFETY: `_GTIFSetDefaultTIFF` initialized all function pointers in `dm`.
            let dm_init = unsafe { dm.assume_init() };
            let set_fn = dm_init.set.expect("default set");
            // SAFETY: `xt_tr` is a live writable `XTIFF` handle and `scale`/`tie` hold 3 and 6 doubles.
            unsafe {
                assert_eq!(set_fn(xt_tr.cast(), 33550, 3, scale.as_mut_ptr().cast()), 1);
                assert_eq!(set_fn(xt_tr.cast(), 33922, 6, tie.as_mut_ptr().cast()), 1);
            }
            tx = 2.0;
            ty = 3.0;
            assert_eq!(GTIFImageToPCS(g_xt_tr, &raw mut tx, &raw mut ty), 1);
            assert!((tx - 500_020.0).abs() < 1e-9 && (ty - 3_999_970.0).abs() < 1e-9);
            // Empty `33550` doubles array cleanly disables scale/tie transform.
            // SAFETY: Zero count stores an empty `Doubles` vector cleanly.
            assert_eq!(
                unsafe { set_fn(xt_tr.cast(), 33550, 0, scale.as_mut_ptr().cast()) },
                1
            );
            assert_eq!(GTIFImageToPCS(g_xt_tr, &raw mut tx, &raw mut ty), 0);
            GTIFFree(g_xt_tr);

            let mut no_get_methods = geotiff::abi_types::TiffMethod {
                get: None,
                set: None,
                tag_type: None,
            };
            let g_no_get = GTIFNewWithMethods(xt_tr.cast(), &raw mut no_get_methods);
            assert!(!g_no_get.is_null());
            assert_eq!(GTIFImageToPCS(g_no_get, &raw mut tx, &raw mut ty), 0);
            GTIFFree(g_no_get);

            let mut custom_methods = geotiff::abi_types::TiffMethod {
                get: Some(custom_tr_get),
                set: None,
                tag_type: Some(custom_tr_type),
            };
            let g_custom = GTIFNewWithMethods(xt_tr.cast(), &raw mut custom_methods);
            assert!(!g_custom.is_null());
            assert_eq!(GTIFImageToPCS(g_custom, &raw mut tx, &raw mut ty), 0);
            GTIFFree(g_custom);

            let mut custom_ok_methods = geotiff::abi_types::TiffMethod {
                get: Some(custom_tr_get),
                set: None,
                tag_type: Some(custom_tr_type_ok),
            };
            let g_custom_ok = GTIFNewWithMethods(xt_tr.cast(), &raw mut custom_ok_methods);
            assert!(!g_custom_ok.is_null());
            tx = 2.0;
            ty = 3.0;
            assert_eq!(GTIFImageToPCS(g_custom_ok, &raw mut tx, &raw mut ty), 1);
            assert!((tx - 500_020.0).abs() < 1e-9 && (ty - 3_999_970.0).abs() < 1e-9);
            GTIFFree(g_custom_ok);

            XTIFFClose(xt_tr);
            let _ = std::fs::remove_file(&xtr_path);
        }
    }

    // 7. Blank writable `XTIFFOpen("w")` triggers `ensure_writable_image_defaults` on `XTIFFClose`,
    // and filling 100 keys covers `MAX_KEYS` error paths on `GTIFKeySet` scalar/array arms.
    let blank_path =
        std::env::temp_dir().join(format!("geotiff_w3c_blank_{}.tif", std::process::id()));
    let c_blank = std::ffi::CString::new(blank_path.to_str().unwrap()).unwrap();
    let xt = XTIFFOpen(c_blank.as_ptr(), c"w".as_ptr());
    assert!(!xt.is_null());
    let g_xt = GTIFNew(xt.cast());
    assert!(!g_xt.is_null());
    // SAFETY: Populates keys up to `MAX_KEYS` (`100`) and tests overflow rejection on key #101.
    unsafe {
        assert_eq!(key_set(g_xt, 1024, TagType::Short as u32, 1, 2), 1);
        for off in 0_u32..99 {
            assert_eq!(key_set(g_xt, 11000 + off, TagType::Short as u32, 1, 1), 1);
        }
        assert_eq!(key_set(g_xt, 11200, TagType::Double as u32, 1, 1.0_f64), 0);
        assert_eq!(
            key_set(g_xt, 11201, TagType::Ascii as u32, 0, c"overflow".as_ptr()),
            0
        );
    }
    assert_eq!(GTIFWriteKeys(g_xt), 1);
    GTIFFree(g_xt);
    XTIFFClose(xt);
    // Re-opening the populated file with `"r+"` and closing exercises false branches of `ensure_writable_image_defaults`.
    let xt_rp = XTIFFOpen(c_blank.as_ptr(), c"r+".as_ptr());
    assert!(!xt_rp.is_null());
    XTIFFClose(xt_rp);
    let _ = std::fs::remove_file(&blank_path);
}
