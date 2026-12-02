// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit and edge-case tests covering every `libtiff-cabi` C ABI export.

#![allow(unsafe_code, clippy::too_many_lines, clippy::cast_possible_truncation)]

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use tiff::abi_types::{
    CFile, TdirT, ThandleT, Tiff, TiffCieLabToRgb, TiffDataTypeRaw, TiffDisplay, TiffFieldArray,
    TiffFieldInfo, TiffRgbaImage, TiffVaList, TiffYCbCrToRgb, TmsizeT, ToffT,
};
use tiff::*;

type SetFieldFn = unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int;
type GetFieldFn = unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int;
type ErrFn = unsafe extern "C" fn(*const c_char, *const c_char, ...);
type ErrExtFn = unsafe extern "C" fn(ThandleT, *const c_char, *const c_char, ...);
type ErrExtRFn = unsafe extern "C" fn(*mut Tiff, *const c_char, *const c_char, ...);

fn set_field_fn() -> SetFieldFn {
    // SAFETY: `TIFFSetField` is a `#[unsafe(naked)]` C variadic trampoline matching `(TIFF*, uint32_t, ...) -> int`.
    unsafe { std::mem::transmute::<unsafe extern "C" fn() -> c_int, SetFieldFn>(TIFFSetField) }
}

fn get_field_fn() -> GetFieldFn {
    // SAFETY: `TIFFGetField` is a `#[unsafe(naked)]` C variadic trampoline matching `(TIFF*, uint32_t, ...) -> int`.
    unsafe { std::mem::transmute::<unsafe extern "C" fn() -> c_int, GetFieldFn>(TIFFGetField) }
}

fn get_field_def_fn() -> GetFieldFn {
    // SAFETY: `TIFFGetFieldDefaulted` is a `#[unsafe(naked)]` C variadic trampoline matching `(TIFF*, uint32_t, ...) -> int`.
    unsafe {
        std::mem::transmute::<unsafe extern "C" fn() -> c_int, GetFieldFn>(TIFFGetFieldDefaulted)
    }
}

fn err_fn() -> ErrFn {
    // SAFETY: `TIFFError` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrFn>(TIFFError) }
}

fn err_ext_fn() -> ErrExtFn {
    // SAFETY: `TIFFErrorExt` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrExtFn>(TIFFErrorExt) }
}

fn err_ext_r_fn() -> ErrExtRFn {
    // SAFETY: `TIFFErrorExtR` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrExtRFn>(TIFFErrorExtR) }
}

fn warn_fn() -> ErrFn {
    // SAFETY: `TIFFWarning` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrFn>(TIFFWarning) }
}

fn warn_ext_fn() -> ErrExtFn {
    // SAFETY: `TIFFWarningExt` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrExtFn>(TIFFWarningExt) }
}

fn warn_ext_r_fn() -> ErrExtRFn {
    // SAFETY: `TIFFWarningExtR` is a `#[unsafe(naked)]` C variadic trampoline.
    unsafe { std::mem::transmute::<unsafe extern "C" fn(), ErrExtRFn>(TIFFWarningExtR) }
}

fn temp_tif(name: &str) -> (PathBuf, CString) {
    let dir = std::env::temp_dir().join("libtiff_cabi_unit_tests");
    let _ = std::fs::create_dir_all(&dir);
    let p = dir.join(format!(
        "{}_{}_{}.tif",
        std::process::id(),
        name,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&p);
    let c = CString::new(p.to_str().unwrap()).unwrap();
    (p, c)
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_HOOK_LOCK: Mutex<()> = Mutex::new(());

fn lock_hooks() -> MutexGuard<'static, ()> {
    GLOBAL_HOOK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

static ERR_HITS: AtomicUsize = AtomicUsize::new(0);
static WARN_HITS: AtomicUsize = AtomicUsize::new(0);
static ERR_EXT_HITS: AtomicUsize = AtomicUsize::new(0);
static WARN_EXT_HITS: AtomicUsize = AtomicUsize::new(0);
static ERR_R_RETURN: AtomicUsize = AtomicUsize::new(1);
static EXTENDER_HITS: AtomicUsize = AtomicUsize::new(0);
static PRINT_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);
static VSET_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);
static VGET_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);
static CODEC_INIT_HITS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Registered C error handler callback for tests; handles optional null strings safely.
unsafe extern "C" fn test_err_cb(_module: *const c_char, _fmt: *const c_char, _ap: TiffVaList) {
    ERR_HITS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: Registered C extended error handler callback for tests.
unsafe extern "C" fn test_err_ext_cb(
    _fd: ThandleT,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) {
    ERR_EXT_HITS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: Registered C warning handler callback for tests.
unsafe extern "C" fn test_warn_cb(_module: *const c_char, _fmt: *const c_char, _ap: TiffVaList) {
    WARN_HITS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: Registered C extended warning handler callback for tests.
unsafe extern "C" fn test_warn_ext_cb(
    _fd: ThandleT,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) {
    WARN_EXT_HITS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: Registered re-entrant `TIFFErrorExtR` callback for tests.
unsafe extern "C" fn test_err_r_cb(
    _tif: *mut Tiff,
    _user: *mut c_void,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) -> c_int {
    ERR_HITS.fetch_add(1, Ordering::Relaxed);
    c_int::try_from(ERR_R_RETURN.load(Ordering::Relaxed)).unwrap_or(1)
}

// SAFETY: Registered re-entrant warning callback for tests.
unsafe extern "C" fn test_warn_r_cb(
    _tif: *mut Tiff,
    _user: *mut c_void,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) -> c_int {
    WARN_HITS.fetch_add(1, Ordering::Relaxed);
    1
}

#[test]
fn alloc_math_and_clamping_edge_cases() {
    let _guard = lock_hooks();
    let prev_e = TIFFSetErrorHandler(Some(test_err_cb));
    // SAFETY: Null/zero allocator calls and valid allocation lifecycles.
    unsafe {
        assert!(_TIFFmalloc(0).is_null());
        assert!(_TIFFmalloc(-4).is_null());
        let p = _TIFFmalloc(32);
        assert!(!p.is_null());
        _TIFFmemset(p, 0xAB, 32);
        _TIFFmemset(ptr::null_mut(), 0, 10);
        _TIFFmemset(p, 0, 0);

        let c = _TIFFcalloc(4, 8);
        assert!(!c.is_null());
        assert!(_TIFFcalloc(0, 8).is_null());
        assert!(_TIFFcalloc(8, -1).is_null());
        let zeros = [0u8; 32];
        assert_eq!(_TIFFmemcmp(c, zeros.as_ptr().cast(), 32), 0);
        assert_eq!(_TIFFmemcmp(ptr::null(), c, 4), 0);
        assert_eq!(_TIFFmemcmp(c, ptr::null(), 4), 0);
        assert_eq!(_TIFFmemcmp(c, p, 0), 0);
        _TIFFmemcpy(c, p, 16);
        assert_ne!(_TIFFmemcmp(c, zeros.as_ptr().cast(), 32), 0);
        _TIFFmemcpy(ptr::null_mut(), p, 4);
        _TIFFmemcpy(c, ptr::null(), 4);
        _TIFFmemcpy(c, p, 0);

        let r = _TIFFrealloc(c, 64);
        assert!(!r.is_null());
        assert!(_TIFFrealloc(r, 0).is_null());
        assert!(_TIFFrealloc(ptr::null_mut(), -1).is_null());
        _TIFFfree(p);
        _TIFFfree(ptr::null_mut());
    }

    assert_eq!(_TIFFMultiply32(ptr::null_mut(), 6, 7, c"m".as_ptr()), 42);
    assert_eq!(
        _TIFFMultiply32(ptr::null_mut(), u32::MAX, 2, ptr::null()),
        0
    );
    assert_eq!(_TIFFMultiply64(ptr::null_mut(), 10, 20, c"m".as_ptr()), 200);
    assert_eq!(
        _TIFFMultiply64(ptr::null_mut(), u64::MAX, 2, c"m".as_ptr()),
        0
    );
    assert_eq!(_TIFFAdd64(ptr::null_mut(), 10, 20, c"m".as_ptr()), 30);
    assert_eq!(_TIFFAdd64(ptr::null_mut(), u64::MAX, 1, c"m".as_ptr()), 0);
    assert_eq!(_TIFFMultiplySSize(ptr::null_mut(), 0, 5, c"m".as_ptr()), 0);
    assert_eq!(_TIFFMultiplySSize(ptr::null_mut(), -1, 5, c"m".as_ptr()), 0);
    assert_eq!(_TIFFMultiplySSize(ptr::null_mut(), 3, 9, c"m".as_ptr()), 27);
    assert_eq!(
        _TIFFMultiplySSize(ptr::null_mut(), TmsizeT::MAX, 2, c"m".as_ptr()),
        0
    );
    assert_eq!(_TIFFAddSSize(ptr::null_mut(), -1, 2, c"m".as_ptr()), 0);
    assert_eq!(_TIFFAddSSize(ptr::null_mut(), 3, 4, c"m".as_ptr()), 7);
    assert_eq!(
        _TIFFAddSSize(ptr::null_mut(), TmsizeT::MAX, 1, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFCastUInt64ToSSize(ptr::null_mut(), 123, c"m".as_ptr()),
        123
    );
    assert_eq!(
        _TIFFCastUInt64ToSSize(ptr::null_mut(), u64::MAX, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFCastUInt64ToUInt32(ptr::null_mut(), 456, c"m".as_ptr()),
        456
    );
    assert_eq!(
        _TIFFCastUInt64ToUInt32(ptr::null_mut(), 1u64 << 40, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFComputeRowOffset(ptr::null_mut(), -5, 2, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFComputeRowOffset(ptr::null_mut(), 10, 0, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFComputeRowOffset(ptr::null_mut(), TmsizeT::MAX, 2, c"m".as_ptr()),
        0
    );
    assert_eq!(
        _TIFFComputeRowOffset(ptr::null_mut(), 10, 3, c"m".as_ptr()),
        30
    );
    assert_eq!(
        _TIFFComputeBitOffset(ptr::null_mut(), 10, 3, 8, c"m".as_ptr()),
        240
    );
    assert_eq!(
        _TIFFComputeRowSize64(ptr::null_mut(), 10, 1, 1, c"m".as_ptr()),
        2
    );

    assert_eq!(_TIFFClampDoubleToUInt32(-3.5), 0);
    assert_eq!(_TIFFClampDoubleToUInt32(42.9), 42);
    assert_eq!(_TIFFClampDoubleToUInt32(1e20), u32::MAX);
    assert_eq!(_TIFFClampDoubleToUInt32(f64::NAN), u32::MAX);

    // CheckMalloc / CheckRealloc + memory limits
    let opts = TIFFOpenOptionsAlloc();
    // SAFETY: Valid `opts` from `TIFFOpenOptionsAlloc`.
    unsafe {
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 64);
        TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts, 128);
        TIFFOpenOptionsSetMaxSingleMemAlloc(ptr::null_mut(), 10);
        TIFFOpenOptionsSetMaxCumulatedMemAlloc(ptr::null_mut(), 10);
        TIFFOpenOptionsSetWarnAboutUnknownTags(ptr::null_mut(), 1);
        TIFFOpenOptionsSetErrorHandlerExtR(ptr::null_mut(), None, ptr::null_mut());
        TIFFOpenOptionsSetWarningHandlerExtR(ptr::null_mut(), None, ptr::null_mut());
        TIFFOpenOptionsFree(ptr::null_mut());
    }
    let (path, cpath) = temp_tif("memlimit");
    // SAFETY: Opens temporary file with valid `opts`.
    unsafe {
        let tif = TIFFOpenExt(cpath.as_ptr(), c"w".as_ptr(), opts);
        assert!(!tif.is_null());
        assert!(_TIFFCheckMalloc(tif, 0, 8, c"zero".as_ptr()).is_null());
        assert!(_TIFFCheckMalloc(tif, -1, 8, c"neg".as_ptr()).is_null());
        assert!(_TIFFCheckMalloc(tif, 100, 1, c"over_limit".as_ptr()).is_null());
        let buf = _TIFFCheckMalloc(tif, 16, 2, c"ok".as_ptr());
        assert!(!buf.is_null());
        assert!(_TIFFCheckRealloc(tif, buf, 100, 1, c"over_limit_re".as_ptr()).is_null());
        assert!(_TIFFCheckRealloc(tif, buf, -1, 1, c"neg_re".as_ptr()).is_null());
        let buf2 = _TIFFCheckRealloc(tif, buf, 32, 1, c"ok_re".as_ptr());
        assert!(!buf2.is_null());
        assert!(_TIFFCheckRealloc(tif, buf2, 0, 1, c"free_re".as_ptr()).is_null());
        TIFFClose(tif);
        TIFFOpenOptionsFree(opts);
    }
    let _ = std::fs::remove_file(path);
    TIFFSetErrorHandler(prev_e);
}

#[test]
fn diagnostics_swab_and_logluv_coverage() {
    let _guard = lock_hooks();
    let prev_e = TIFFSetErrorHandler(Some(test_err_cb));
    let prev_ee = TIFFSetErrorHandlerExt(Some(test_err_ext_cb));
    let prev_w = TIFFSetWarningHandler(Some(test_warn_cb));
    let prev_we = TIFFSetWarningHandlerExt(Some(test_warn_ext_cb));

    ERR_HITS.store(0, Ordering::Relaxed);
    WARN_HITS.store(0, Ordering::Relaxed);
    ERR_EXT_HITS.store(0, Ordering::Relaxed);
    WARN_EXT_HITS.store(0, Ordering::Relaxed);

    // SAFETY: Valid C format strings matching argument counts.
    unsafe {
        (err_fn())(
            c"Mod".as_ptr(),
            c"hello %s %d".as_ptr(),
            c"world".as_ptr(),
            7i32,
        );
        (err_ext_fn())(ptr::null_mut(), c"Mod".as_ptr(), c"ext %u".as_ptr(), 9u32);
        (err_ext_r_fn())(
            ptr::null_mut(),
            c"Mod".as_ptr(),
            c"extr %.3s".as_ptr(),
            c"abcdef".as_ptr(),
        );
        (warn_fn())(c"Mod".as_ptr(), c"warn %f".as_ptr(), 1.5f64);
        (warn_ext_fn())(ptr::null_mut(), ptr::null(), c"plain".as_ptr());
        (warn_ext_r_fn())(ptr::null_mut(), c"Mod".as_ptr(), ptr::null());
    }
    assert_eq!(ERR_HITS.load(Ordering::Relaxed), 3);
    assert_eq!(ERR_EXT_HITS.load(Ordering::Relaxed), 3);
    assert_eq!(WARN_HITS.load(Ordering::Relaxed), 3);
    assert_eq!(WARN_EXT_HITS.load(Ordering::Relaxed), 3);

    // Exercise default stderr error & warning handlers + ExtR fallback (`0` vs `1`)
    let opts = TIFFOpenOptionsAlloc();
    let (path, cpath) = temp_tif("diag_r");
    // SAFETY: Tests valid options, default handlers, and ExtR suppression/fallthrough.
    unsafe {
        TIFFOpenOptionsSetErrorHandlerExtR(opts, Some(test_err_r_cb), ptr::null_mut());
        TIFFOpenOptionsSetWarningHandlerExtR(opts, Some(test_warn_r_cb), ptr::null_mut());
        let tif = TIFFOpenExt(cpath.as_ptr(), c"w".as_ptr(), opts);
        assert!(!tif.is_null());

        ERR_R_RETURN.store(1, Ordering::Relaxed);
        let before_ext = ERR_EXT_HITS.load(Ordering::Relaxed);
        (err_ext_r_fn())(tif, c"R".as_ptr(), c"stop=%d".as_ptr(), 1i32);
        assert_eq!(ERR_EXT_HITS.load(Ordering::Relaxed), before_ext);

        ERR_R_RETURN.store(0, Ordering::Relaxed);
        (err_ext_r_fn())(tif, c"R".as_ptr(), c"fallthrough=%d".as_ptr(), 2i32);
        assert_eq!(ERR_EXT_HITS.load(Ordering::Relaxed), before_ext + 1);

        let before_warn = WARN_EXT_HITS.load(Ordering::Relaxed);
        (warn_ext_r_fn())(tif, c"W".as_ptr(), c"warn_stop".as_ptr());
        assert_eq!(WARN_EXT_HITS.load(Ordering::Relaxed), before_warn);

        TIFFClose(tif);
        TIFFOpenOptionsFree(opts);
    }
    // Exercise default handlers briefly
    TIFFSetErrorHandler(prev_e);
    TIFFSetErrorHandlerExt(None);
    TIFFSetWarningHandler(prev_w);
    TIFFSetWarningHandlerExt(None);
    // SAFETY: Triggers built-in `_unixErrorHandler` / `_unixWarningHandler`.
    unsafe {
        (err_fn())(
            c"DefaultErr".as_ptr(),
            c"fmt %s %d".as_ptr(),
            c"ok".as_ptr(),
            0i32,
        );
        (warn_fn())(ptr::null(), c"warn %.2s".as_ptr(), c"abcd".as_ptr());
    }
    TIFFSetErrorHandlerExt(prev_ee);
    TIFFSetWarningHandlerExt(prev_we);
    let _ = std::fs::remove_file(path);

    // Swab & BitRev (aligned, large, unaligned, null, zero)
    // SAFETY: Valid slice pointers for swab/bitrev testing.
    unsafe {
        let id = std::slice::from_raw_parts(TIFFGetBitRevTable(0), 256);
        let rv = std::slice::from_raw_parts(TIFFGetBitRevTable(1), 256);
        assert_eq!(id[0x01], 0x01);
        assert_eq!(rv[0x01], 0x80);

        let mut bits = [0x80u8, 0x01u8];
        TIFFReverseBits(bits.as_mut_ptr(), 2);
        assert_eq!(bits, [0x01, 0x80]);
        TIFFReverseBits(ptr::null_mut(), 4);
        TIFFReverseBits(bits.as_mut_ptr(), 0);

        let mut s = 0x1234u16;
        let mut l = 0x1234_5678u32;
        let mut l8 = 0x0102_0304_0506_0708u64;
        let mut f = 1.5f32;
        let mut d = 2.5f64;
        TIFFSwabShort(&raw mut s);
        TIFFSwabLong(&raw mut l);
        TIFFSwabLong8(&raw mut l8);
        TIFFSwabFloat(&raw mut f);
        TIFFSwabDouble(&raw mut d);
        assert_eq!(s, 0x3412);
        assert_eq!(l, 0x7856_3412);
        assert_eq!(l8, 0x0807_0605_0403_0201);
        TIFFSwabFloat(&raw mut f);
        TIFFSwabDouble(&raw mut d);
        assert!((f - 1.5).abs() < 1e-6);
        assert!((d - 2.5).abs() < 1e-12);

        TIFFSwabShort(ptr::null_mut());
        TIFFSwabLong(ptr::null_mut());
        TIFFSwabLong8(ptr::null_mut());
        TIFFSwabFloat(ptr::null_mut());
        TIFFSwabDouble(ptr::null_mut());

        // Unaligned & multi-chunk arrays
        let mut unaligned = [0u8; 4096];
        for (i, b) in unaligned.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        #[allow(clippy::cast_ptr_alignment)]
        {
            TIFFSwabArrayOfShort(unaligned[1..].as_mut_ptr().cast::<u16>(), 1500);
            TIFFSwabArrayOfShort(unaligned[1..].as_mut_ptr().cast::<u16>(), 1500);
            assert_eq!(unaligned[1], 1);
            TIFFSwabArrayOfLong(unaligned[1..].as_mut_ptr().cast::<u32>(), 700);
            TIFFSwabArrayOfLong(unaligned[1..].as_mut_ptr().cast::<u32>(), 700);
            assert_eq!(unaligned[1], 1);
            TIFFSwabArrayOfLong8(unaligned[1..].as_mut_ptr().cast::<u64>(), 350);
            TIFFSwabArrayOfLong8(unaligned[1..].as_mut_ptr().cast::<u64>(), 350);
            assert_eq!(unaligned[1], 1);
            TIFFSwabArrayOfFloat(unaligned[1..].as_mut_ptr().cast::<f32>(), 4);
            TIFFSwabArrayOfDouble(unaligned[1..].as_mut_ptr().cast::<f64>(), 4);
        }
        let mut trips = [1u8, 2, 3, 4, 5, 6];
        TIFFSwabArrayOfTriples(trips.as_mut_ptr(), 2);
        assert_eq!(trips, [3, 2, 1, 6, 5, 4]);
        TIFFSwabArrayOfShort(ptr::null_mut(), 2);
        TIFFSwabArrayOfTriples(ptr::null_mut(), 2);
        TIFFSwabArrayOfLong(ptr::null_mut(), 2);
        TIFFSwabArrayOfLong8(ptr::null_mut(), 2);
        TIFFSwabArrayOfFloat(ptr::null_mut(), 2);
        TIFFSwabArrayOfDouble(ptr::null_mut(), 2);
    }

    // LogLuv & colorimetry coverage
    assert_eq!(LogL16toY(0).to_bits(), 0.0f64.to_bits());
    assert!(LogL16toY(1000) > 0.0);
    assert!(LogL16toY(0x8000 | 0x03e8) < 0.0);
    assert_eq!(LogL16fromY(0.0, 0), 0);
    assert_eq!(LogL16fromY(f64::NAN, 0), 0);
    assert_eq!(LogL16fromY(f64::INFINITY, 0), 0x7FFF);
    assert_eq!(LogL16fromY(f64::NEG_INFINITY, 0), 0xFFFF);
    assert!(LogL16fromY(-0.5, 1) != 0);
    assert_eq!(LogL16fromY(1e-30, 0), 0);
    assert_eq!(LogL16fromY(1e30, 0), 0x7FFF);

    assert_eq!(LogL10toY(0).to_bits(), 0.0f64.to_bits());
    assert!(LogL10toY(200) > 0.0);
    assert_eq!(LogL10fromY(-1.0, 0), 0);
    assert_eq!(LogL10fromY(f64::INFINITY, 0), 1023);
    assert_eq!(LogL10fromY(1e-12, 0), 0);
    assert_eq!(LogL10fromY(1e12, 0), 1023);
    assert!(LogL10fromY(1.0, 1) > 0);

    let (mut u_coord, mut v_coord) = (0.0f64, 0.0f64);
    // SAFETY: Local stack pointers valid for writes.
    unsafe {
        assert_eq!(uv_decode(ptr::null_mut(), &raw mut v_coord, 0), -1);
        assert_eq!(uv_decode(&raw mut u_coord, &raw mut v_coord, -1), -1);
        assert_eq!(uv_decode(&raw mut u_coord, &raw mut v_coord, 0), 0);
        assert_eq!(LogL16fromY(-0.5, 0), -16640);
        assert_eq!(LogL16fromY(0.5, 0), 16128);
        assert_eq!(uv_encode(f64::NAN, 0.5, 0), 12266);
        assert_eq!(uv_encode(0.2, -1.0, 0), 260);
        assert_eq!(uv_encode(0.99, 0.45, 0), 11872);
        assert!(uv_encode(u_coord, v_coord, 0) >= 0);

        let xyz_in = [0.2f32, 0.3f32, 0.1f32];
        let p24 = LogLuv24fromXYZ(xyz_in.as_ptr(), 1);
        let p32 = LogLuv32fromXYZ(xyz_in.as_ptr(), 1);
        let mut xyz_out = [0.0f32; 3];
        LogLuv24toXYZ(p24, xyz_out.as_mut_ptr());
        LogLuv24toXYZ(0, xyz_out.as_mut_ptr());
        LogLuv32toXYZ(p32, xyz_out.as_mut_ptr());
        LogLuv32toXYZ(0, xyz_out.as_mut_ptr());
        let mut rgb = [0u8; 3];
        XYZtoRGB24(xyz_in.as_ptr(), rgb.as_mut_ptr());
        XYZtoRGB24([2.0f32, 0.0, 0.0].as_ptr(), rgb.as_mut_ptr());
        assert_eq!(rgb[0], 255);
        XYZtoRGB24(ptr::null(), rgb.as_mut_ptr());
        LogLuv24toXYZ(0, ptr::null_mut());
        LogLuv32toXYZ(0, ptr::null_mut());
        assert_eq!(LogLuv24fromXYZ(ptr::null(), 0), 0);
        assert_eq!(LogLuv32fromXYZ(ptr::null(), 0), 0);
    }

    // YCbCr & CIELab null/default/boundary paths
    // SAFETY: Exercises null and valid initialized color states.
    unsafe {
        assert_eq!(
            TIFFYCbCrToRGBInit(ptr::null_mut(), ptr::null(), ptr::null()),
            -1
        );
        let sz = TiffYCbCrToRgb::required_single_buffer_bytes();
        let raw = _TIFFmalloc(TmsizeT::try_from(sz).unwrap());
        assert_eq!(TIFFYCbCrToRGBInit(raw.cast(), ptr::null(), ptr::null()), 0);
        let (mut red, mut green, mut blue) = (0u32, 0u32, 0u32);
        TIFFYCbCrtoRGB(
            raw.cast(),
            128,
            128,
            128,
            &raw mut red,
            &raw mut green,
            &raw mut blue,
        );
        assert_eq!((red, green, blue), (128, 128, 128));
        TIFFYCbCrtoRGB(
            ptr::null_mut(),
            0,
            0,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        let mut zero_ycbcr = TiffYCbCrToRgb::new_null();
        TIFFYCbCrtoRGB(
            &raw mut zero_ycbcr,
            0,
            0,
            0,
            &raw mut red,
            &raw mut green,
            &raw mut blue,
        );
        _TIFFfree(raw);

        let disp = TiffDisplay {
            d_mat: [
                [3.241, -1.5374, -0.4986],
                [-0.9692, 1.876, 0.0416],
                [0.0556, -0.204, 1.057],
            ],
            d_ycr: 100.0,
            d_ycg: 100.0,
            d_ycb: 100.0,
            d_vrwr: 255,
            d_vrwg: 255,
            d_vrwb: 255,
            d_y0r: 1.0,
            d_y0g: 1.0,
            d_y0b: 1.0,
            d_gamma_r: 2.4,
            d_gamma_g: 2.4,
            d_gamma_b: 2.4,
        };
        let mut rw = [96.4250f32, 100.0, 82.4680];
        let mut lab = std::mem::MaybeUninit::<TiffCieLabToRgb>::zeroed();
        assert_eq!(
            TIFFCIELabToRGBInit(ptr::null_mut(), &raw const disp, rw.as_mut_ptr()),
            -1
        );
        let mut bad_disp = disp;
        bad_disp.d_gamma_r = 0.0;
        assert_eq!(
            TIFFCIELabToRGBInit(lab.as_mut_ptr(), &raw const bad_disp, rw.as_mut_ptr()),
            -1
        );
        assert_eq!(
            TIFFCIELabToRGBInit(lab.as_mut_ptr(), &raw const disp, rw.as_mut_ptr()),
            0
        );
        let (mut x_val, mut y_val, mut z_val) = (0.0f32, 0.0f32, 0.0f32);
        TIFFCIELabToXYZ(
            lab.as_mut_ptr(),
            10,
            -200,
            200,
            &raw mut x_val,
            &raw mut y_val,
            &raw mut z_val,
        );
        TIFFCIELabToXYZ(
            lab.as_mut_ptr(),
            200,
            30,
            -30,
            &raw mut x_val,
            &raw mut y_val,
            &raw mut z_val,
        );
        TIFFXYZToRGB(
            lab.as_mut_ptr(),
            x_val,
            y_val,
            z_val,
            &raw mut red,
            &raw mut green,
            &raw mut blue,
        );
        TIFFXYZToRGB(
            lab.as_mut_ptr(),
            f32::NAN,
            -10.0,
            500.0,
            &raw mut red,
            &raw mut green,
            &raw mut blue,
        );
        TIFFCIELabToXYZ(
            ptr::null_mut(),
            0,
            0,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        TIFFXYZToRGB(
            ptr::null_mut(),
            0.0,
            0.0,
            0.0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
    }
}

// SAFETY: Registered `TIFFExtendProc` merging custom fields for tests.
unsafe extern "C" fn test_extender(tif: *mut Tiff) {
    EXTENDER_HITS.fetch_add(1, Ordering::Relaxed);
    let custom = [TiffFieldInfo {
        field_tag: 65200,
        field_readcount: 1,
        field_writecount: 1,
        field_type: TiffDataTypeRaw(12),
        field_bit: 65,
        field_oktochange: 1,
        field_passcount: 0,
        field_name: c"UnitCustomDouble".as_ptr(),
    }];
    // SAFETY: `tif` is valid and `custom` has 1 initialized entry.
    unsafe {
        let _ = TIFFMergeFieldInfo(tif, custom.as_ptr(), 1);
    }
}

// SAFETY: Custom `vsetfield` tag hook chaining to `default_vset` via `TIFFAccessTagMethods`.
unsafe extern "C" fn test_vset_hook(_tif: *mut Tiff, _tag: u32, _ap: TiffVaList) -> c_int {
    VSET_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
    0
}

// SAFETY: Custom `vgetfield` tag hook for testing hook dispatch.
unsafe extern "C" fn test_vget_hook(_tif: *mut Tiff, _tag: u32, _ap: TiffVaList) -> c_int {
    VGET_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
    0
}

// SAFETY: Custom `printdir` hook for `TIFFPrintDirectory`.
unsafe extern "C" fn test_print_hook(_tif: *mut Tiff, _fd: *mut CFile, _flags: c_long) {
    PRINT_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
}

// SAFETY: Custom `TIFFInitMethod` for codec registration testing.
unsafe extern "C" fn test_codec_init(_tif: *mut Tiff, _scheme: c_int) -> c_int {
    CODEC_INIT_HITS.fetch_add(1, Ordering::Relaxed);
    1
}

// SAFETY: Standard C stdio helpers linked from libc for testing `TIFFPrintDirectory(tif, FILE*, ...)`.
unsafe extern "C" {
    fn tmpfile() -> *mut CFile;
    fn fclose(stream: *mut CFile) -> c_int;
    fn rewind(stream: *mut CFile);
    fn fread(ptr: *mut c_void, size: usize, nmemb: usize, stream: *mut CFile) -> usize;
}

#[test]
fn open_fields_directories_print_and_codecs() {
    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    // SAFETY: `TIFFGetVersion` returns a static NUL-terminated ASCII version string.
    let ver = unsafe { CStr::from_ptr(TIFFGetVersion()) };
    assert!(ver.to_str().unwrap().contains("4.7.2"));
    assert_eq!(TIFFDataWidth(TiffDataTypeRaw(0)), 1);
    assert_eq!(TIFFDataWidth(TiffDataTypeRaw(3)), 2);
    assert_eq!(TIFFDataWidth(TiffDataTypeRaw(14)), 0);
    assert_eq!(TIFFDataWidth(TiffDataTypeRaw(99)), 0);

    // SAFETY: Null handle guards across open/dir/field/stream queries.
    unsafe {
        assert_eq!(TIFFGetMaxCompressionRatio(ptr::null_mut()), 0);
        assert!(TIFFOpen(ptr::null(), c"r".as_ptr()).is_null());
        assert!(TIFFOpen(c"/nonexistent/path/to/missing.tif".as_ptr(), c"r".as_ptr()).is_null());
        assert!(TIFFFdOpen(-1, c"bad".as_ptr(), c"r".as_ptr()).is_null());
        assert!(TIFFFdOpen(0, c"bad".as_ptr(), ptr::null()).is_null());
        assert!(
            TIFFClientOpen(
                c"c".as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_null()
        );
        assert!(
            TIFFClientOpen(
                c"c".as_ptr(),
                c"r".as_ptr(),
                ptr::null_mut(),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_null()
        );
        TIFFClose(ptr::null_mut());
        TIFFCleanup(ptr::null_mut());
        assert_eq!(TIFFFlush(ptr::null_mut()), 0);
        assert_eq!(TIFFFlushData(ptr::null_mut()), 0);
        assert!(TIFFFileName(ptr::null()).is_null());
        assert!(TIFFSetFileName(ptr::null_mut(), c"x".as_ptr()).is_null());
        assert_eq!(TIFFFileno(ptr::null()), -1);
        assert_eq!(TIFFSetFileno(ptr::null_mut(), 3), -1);
        assert_eq!(TIFFGetMode(ptr::null()), 0);
        assert_eq!(TIFFSetMode(ptr::null_mut(), 2), 0);
        assert!(TIFFClientdata(ptr::null()).is_null());
        assert!(TIFFSetClientdata(ptr::null_mut(), ptr::null_mut()).is_null());
        assert!(TIFFGetReadProc(ptr::null_mut()).is_none());
        assert!(TIFFGetWriteProc(ptr::null_mut()).is_none());
        assert!(TIFFGetSeekProc(ptr::null_mut()).is_none());
        assert!(TIFFGetCloseProc(ptr::null_mut()).is_none());
        assert!(TIFFGetSizeProc(ptr::null_mut()).is_none());
        assert!(TIFFGetMapFileProc(ptr::null_mut()).is_none());
        assert!(TIFFGetUnmapFileProc(ptr::null_mut()).is_none());
        assert!(TIFFGetClientInfo(ptr::null_mut(), c"k".as_ptr()).is_null());
        TIFFSetClientInfo(ptr::null_mut(), ptr::null_mut(), ptr::null());
        assert_eq!(TIFFCurrentDirectory(ptr::null()), TdirT::MAX);
        assert_eq!(TIFFCurrentDirOffset(ptr::null()), 0);
        assert_eq!(TIFFNumberOfDirectories(ptr::null_mut()), 0);
        assert_eq!(TIFFLastDirectory(ptr::null()), 0);
        assert_eq!(TIFFUnlinkDirectory(ptr::null_mut(), 1), 0);
        assert_eq!(TIFFReadDirectory(ptr::null_mut()), 0);
        assert_eq!(TIFFWriteDirectory(ptr::null_mut()), 0);
        assert_eq!(TIFFRewriteDirectory(ptr::null_mut()), 0);
        assert_eq!(TIFFCheckpointDirectory(ptr::null_mut()), 0);
        assert_eq!(TIFFCreateDirectory(ptr::null_mut()), -1);
        assert_eq!(TIFFCreateEXIFDirectory(ptr::null_mut()), -1);
        assert_eq!(TIFFCreateGPSDirectory(ptr::null_mut()), -1);
        assert_eq!(TIFFCreateCustomDirectory(ptr::null_mut(), ptr::null()), -1);
        TIFFFreeDirectory(ptr::null_mut());
        assert_eq!(TIFFSetDirectory(ptr::null_mut(), 0), 0);
        assert_eq!(TIFFSetSubDirectory(ptr::null_mut(), 8), 0);
        assert_eq!(TIFFReadEXIFDirectory(ptr::null_mut(), 0), 0);
        assert_eq!(TIFFReadGPSDirectory(ptr::null_mut(), 0), 0);
        assert_eq!(TIFFReadCustomDirectory(ptr::null_mut(), 0, ptr::null()), 0);
        assert_eq!(
            TIFFWriteCustomDirectory(ptr::null_mut(), ptr::null_mut()),
            0
        );
        assert_eq!(TIFFSetupStrips(ptr::null_mut()), 0);
        assert_eq!(TIFFWriteCheck(ptr::null_mut(), 0, ptr::null()), 0);
        assert_eq!(TIFFDeferStrileArrayWriting(ptr::null_mut()), 0);
        assert_eq!(TIFFForceStrileArrayWriting(ptr::null_mut()), 0);
        TIFFSetWriteOffset(ptr::null_mut(), 0);
        assert_eq!(TIFFIsByteSwapped(ptr::null()), 0);
        assert_eq!(TIFFIsTiled(ptr::null()), 0);
        assert_eq!(TIFFIsUpSampled(ptr::null()), 0);
        assert_eq!(TIFFIsMSB2LSB(ptr::null()), 0);
        assert_eq!(TIFFIsBigEndian(ptr::null()), 0);
        assert_eq!(TIFFIsBigTIFF(ptr::null()), 0);
        assert!(TIFFFindField(ptr::null(), 256, TiffDataTypeRaw(0)).is_null());
        assert!(TIFFFieldWithTag(ptr::null(), 256).is_null());
        assert!(TIFFFieldWithName(ptr::null(), c"ImageWidth".as_ptr()).is_null());
        assert_eq!(TIFFFieldTag(ptr::null()), 0);
        assert!(TIFFFieldName(ptr::null()).is_null());
        assert_eq!(TIFFFieldDataType(ptr::null()).0, 0);
        assert_eq!(TIFFFieldReadCount(ptr::null()), 0);
        assert_eq!(TIFFFieldWriteCount(ptr::null()), 0);
        assert_eq!(TIFFFieldPassCount(ptr::null()), 0);
        assert_eq!(TIFFFieldIsAnonymous(ptr::null()), 0);
        assert_eq!(TIFFFieldSetGetSize(ptr::null()), 0);
        assert_eq!(TIFFFieldSetGetCountSize(ptr::null()), 0);
        assert_eq!(TIFFGetTagListCount(ptr::null()), 0);
        assert_eq!(TIFFGetTagListEntry(ptr::null(), -1), u32::MAX);
        assert_eq!(TIFFMergeFieldInfo(ptr::null_mut(), ptr::null(), 0), -1);
        assert!(TIFFAccessTagMethods(ptr::null_mut()).is_null());
        assert_eq!(TIFFUnsetField(ptr::null_mut(), 256), 0);
        TIFFPrintDirectory(ptr::null_mut(), ptr::null_mut(), 0);
    }

    // Codecs registration / lookup / configured list
    // SAFETY: Valid C codec descriptor name and init pointer.
    unsafe {
        assert_eq!(TIFFIsCODECConfigured(1), 1);
        assert_eq!(TIFFIsCODECConfigured(65432), 0);
        let c_ptr = TIFFRegisterCODEC(65432, c"UnitCustomCodec".as_ptr(), Some(test_codec_init));
        assert!(!c_ptr.is_null());
        assert_eq!(TIFFIsCODECConfigured(65432), 1);
        let found = TIFFFindCODEC(65432);
        assert_eq!(found, c_ptr);
        assert!(!TIFFFindCODEC(5).is_null());
        let all = TIFFGetConfiguredCODECs();
        assert!(!all.is_null());
        let mut count = 0usize;
        while !(*all.add(count)).name.is_null() {
            count += 1;
        }
        assert!(count >= 5);
        _TIFFfree(all.cast());
        TIFFUnRegisterCODEC(c_ptr);
        TIFFUnRegisterCODEC(ptr::null_mut());
        assert_eq!(TIFFIsCODECConfigured(65432), 0);
    }

    // Exercise tag extender, all field types, custom directory (EXIF/GPS), deferred striles, print
    let prev_ext = TIFFSetTagExtender(Some(test_extender));
    let (path, cpath) = temp_tif("full_fields");
    // SAFETY: Drives real TIFF file write/read/directory/field lifecycle.
    unsafe {
        let tif = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());
        assert!(EXTENDER_HITS.load(Ordering::Relaxed) >= 1);
        assert_eq!(TIFFGetMaxCompressionRatio(tif), 1);

        // Stream metadata setters/getters
        assert_eq!(TIFFGetMode(tif), 2);
        assert_eq!(TIFFSetMode(tif, 0), 2);
        assert_eq!(TIFFSetMode(tif, 2), 0);
        let old_fd = TIFFFileno(tif);
        assert!(old_fd >= 0);
        assert_eq!(TIFFSetFileno(tif, old_fd), old_fd);
        let old_cd = TIFFClientdata(tif);
        assert_eq!(TIFFSetClientdata(tif, old_cd), old_cd);
        assert!(TIFFGetReadProc(tif).is_some());
        assert!(TIFFGetWriteProc(tif).is_some());
        assert!(TIFFGetSeekProc(tif).is_some());
        assert!(TIFFGetCloseProc(tif).is_some());
        assert!(TIFFGetSizeProc(tif).is_some());
        assert!(TIFFGetMapFileProc(tif).is_some());
        assert!(TIFFGetUnmapFileProc(tif).is_some());
        let old_name = TIFFSetFileName(tif, c"renamed.tif".as_ptr());
        assert!(!old_name.is_null());
        assert_eq!(
            CStr::from_ptr(TIFFFileName(tif)).to_str().unwrap(),
            "renamed.tif"
        );

        let mut ci_val = 42i32;
        TIFFSetClientInfo(tif, (&raw mut ci_val).cast(), c"mykey".as_ptr());
        TIFFSetClientInfo(tif, (&raw mut ci_val).cast(), c"mykey".as_ptr());
        assert_eq!(
            TIFFGetClientInfo(tif, c"mykey".as_ptr()),
            (&raw mut ci_val).cast()
        );

        // Custom field merging across types + lookup
        let extra_fields = [
            TiffFieldInfo {
                field_tag: 65201,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(1),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CByte".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65202,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(6),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CSByte".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65203,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(8),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CSShort".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65204,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(9),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CSLong".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65205,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(16),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CLong8".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65206,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(17),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CSLong8".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65207,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(11),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"CFloatArr".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65208,
                field_readcount: -3,
                field_writecount: -3,
                field_type: TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"CDoubleArr".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(tif, ptr::null(), 0), 0);
        assert_eq!(TIFFMergeFieldInfo(tif, ptr::null(), 1), -1);
        assert_eq!(TIFFMergeFieldInfo(tif, extra_fields.as_ptr(), 8), 0);
        assert_eq!(TIFFGetTagListCount(tif), 0);
        assert_eq!(TIFFGetTagListEntry(tif, 0), u32::MAX);

        let f_w = TIFFFieldWithTag(tif, 256);
        assert!(!f_w.is_null());
        assert_eq!(TIFFFieldTag(f_w), 256);
        assert_eq!(
            CStr::from_ptr(TIFFFieldName(f_w)).to_str().unwrap(),
            "ImageWidth"
        );
        assert_eq!(TIFFFieldDataType(f_w).0, 4);
        assert_eq!(TIFFFieldReadCount(f_w), 1);
        assert_eq!(TIFFFieldWriteCount(f_w), 1);
        assert_eq!(TIFFFieldPassCount(f_w), 0);
        assert_eq!(TIFFFieldIsAnonymous(f_w), 0);
        assert_eq!(TIFFFieldSetGetSize(f_w), 4);
        assert_eq!(TIFFFieldSetGetCountSize(f_w), 0);
        assert!(!TIFFFieldWithName(tif, c"ImageWidth".as_ptr()).is_null());
        assert!(TIFFFieldWithTag(tif, 59999).is_null());
        assert!(TIFFFieldWithName(tif, c"DoesNotExist".as_ptr()).is_null());

        let setf = set_field_fn();
        let getf = get_field_fn();
        let getdf = get_field_def_fn();
        assert_eq!(setf(tif, 256, 4u32), 1);
        assert_eq!(setf(tif, 257, 4u32), 1);
        assert_eq!(setf(tif, 258, 8u32), 1);
        assert_eq!(setf(tif, 277, 1u32), 1);
        assert_eq!(setf(tif, 262, 1u32), 1);
        assert_eq!(setf(tif, 278, 2u32), 1);
        assert_eq!(setf(tif, 297, 1u32, 3u32), 1); // PageNumber Uint16Pair
        let ink = b"Cyan\0Magenta\0";
        assert_eq!(
            setf(tif, 333, c_int::try_from(ink.len()).unwrap(), ink.as_ptr()),
            1
        ); // InkNames
        let cmap: Vec<u16> = (0u16..256).map(|i| i * 257).collect();
        assert_eq!(
            setf(tif, 320, cmap.as_ptr(), cmap.as_ptr(), cmap.as_ptr()),
            1
        ); // ColorMap
        assert_eq!(setf(tif, 301, cmap.as_ptr()), 1); // TransferFunction (1 table)
        assert_eq!(setf(tif, 340, -1.5f64), 1); // SMinSampleValue
        assert_eq!(setf(tif, 339, 1u32), 1); // SampleFormat
        assert_eq!(setf(tif, 282, 96.0f64), 1); // XResolution
        let wp = [0.3127f32, 0.3290f32];
        assert_eq!(setf(tif, 318, wp.as_ptr()), 1); // WhitePoint (C0Float)
        assert_eq!(setf(tif, 65200, 3.5f64), 1);
        assert_eq!(setf(tif, 65201, 200u32), 1);
        assert_eq!(setf(tif, 65202, -5i32), 1);
        assert_eq!(setf(tif, 65203, -300i32), 1);
        assert_eq!(setf(tif, 65204, -70000i32), 1);
        assert_eq!(setf(tif, 65205, 1_000_000_000_000u64), 1);
        assert_eq!(setf(tif, 65206, -1_000_000_000_000i64), 1);
        let flts = [1.0f32, 2.5f32];
        let dbls = [4.0f64, 5.5f64];
        assert_eq!(setf(tif, 65207, 2u32, flts.as_ptr()), 1);
        assert_eq!(setf(tif, 65208, 2u32, dbls.as_ptr()), 1);
        assert_eq!(setf(tif, 65540, ptr::null::<c_void>()), 1); // FAXFILLFUNC
        assert!(TIFFGetTagListCount(tif) >= 8);
        assert_ne!(TIFFGetTagListEntry(tif, 0), u32::MAX);
        assert_eq!(setf(tif, 99999, 1u32), 0); // unknown

        // UnsetField & readback of 64-bit custom tags before Classic directory serialization
        let mut l8 = 0u64;
        let mut sl8 = 0i64;
        assert_eq!(getf(tif, 65205, &raw mut l8), 1);
        assert_eq!(l8, 1_000_000_000_000u64);
        assert_eq!(getf(tif, 65206, &raw mut sl8), 1);
        assert_eq!(sl8, -1_000_000_000_000i64);
        assert_eq!(TIFFUnsetField(tif, 65205), 1);
        assert_eq!(TIFFUnsetField(tif, 65206), 1);
        assert_eq!(setf(tif, 315, c"Author".as_ptr()), 1);
        assert_eq!(TIFFUnsetField(tif, 315), 1);
        assert_eq!(TIFFUnsetField(tif, 315), 1);
        assert_eq!(TIFFUnsetField(tif, 99999), 0);

        // Getters & Defaulted
        let mut smin = 0.0f64;
        assert_eq!(getf(tif, 340, &raw mut smin), 1);
        assert!((smin + 1.5).abs() < 1e-6);
        let mut p0 = 0u16;
        let mut p1 = 0u16;
        assert_eq!(getf(tif, 297, &raw mut p0, &raw mut p1), 1);
        assert_eq!((p0, p1), (1, 3));
        let mut ink_out: *const c_char = ptr::null();
        assert_eq!(getf(tif, 333, &raw mut ink_out), 1);
        assert!(!ink_out.is_null());
        let mut orient_def = 0u16;
        assert_eq!(getdf(tif, 274, &raw mut orient_def), 1);
        assert_eq!(orient_def, 1);

        // Codec scheme + Predictor helpers + setup strips + deferred striles
        assert_eq!(TIFFSetCompressionScheme(tif, -1), 0);
        assert_eq!(TIFFSetCompressionScheme(tif, 1), 1);
        assert_eq!(TIFFSetCompressionScheme(tif, 65000), 0);
        assert_eq!(TIFFPredictorInit(tif), 1);
        assert_eq!(TIFFPredictorCleanup(tif), 1);
        assert_eq!(TIFFDeferStrileArrayWriting(tif), 1);
        assert_eq!(TIFFForceStrileArrayWriting(tif), 0); // not yet checkpointed
        assert_eq!(TIFFCheckpointDirectory(tif), 1);
        let mut row = [10u8, 20, 30, 40];
        assert_eq!(TIFFWriteScanline(tif, row.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(tif, row.as_mut_ptr().cast(), 1, 0), 1);
        assert_eq!(TIFFWriteScanline(tif, row.as_mut_ptr().cast(), 2, 0), 1);
        assert_eq!(TIFFWriteScanline(tif, row.as_mut_ptr().cast(), 3, 0), 1);
        assert_eq!(TIFFForceStrileArrayWriting(tif), 1);

        // Hook TIFFAccessTagMethods + PrintDirectory
        let tm = TIFFAccessTagMethods(tif);
        assert!(!tm.is_null());
        let orig_print = (*tm).printdir;
        (*tm).printdir = Some(test_print_hook);
        let fp = tmpfile();
        assert!(!fp.is_null());
        TIFFPrintDirectory(tif, fp, 0x020F);
        assert_eq!(PRINT_HOOK_HITS.load(Ordering::Relaxed), 1);
        rewind(fp);
        let mut pbuf = [0u8; 4096];
        let nread = fread(pbuf.as_mut_ptr().cast(), 1, pbuf.len() - 1, fp);
        fclose(fp);
        assert!(nread > 20);
        (*tm).printdir = orig_print;

        // Write main dir 0 and second main dir 1
        assert_eq!(TIFFWriteDirectory(tif), 1);
        assert_eq!(tiffset_field_helper(tif, 4, 2), 1);
        let row2 = [1u8, 2, 3, 4];
        assert_eq!(
            TIFFWriteScanline(tif, row2.as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        assert_eq!(
            TIFFWriteScanline(tif, row2.as_ptr().cast_mut().cast(), 1, 0),
            1
        );
        assert_eq!(TIFFCheckpointDirectory(tif), 1);
        assert_eq!(TIFFRewriteDirectory(tif), 1);
        assert_eq!(TIFFFlush(tif), 1);

        // Custom EXIF & GPS directories
        let exif_arr = _TIFFGetExifFields();
        let gps_arr = _TIFFGetGpsFields();
        assert!(!exif_arr.is_null() && !gps_arr.is_null());
        assert_eq!(TIFFCreateEXIFDirectory(tif), 0);
        assert_eq!(setf(tif, 36864, b"0232".as_ptr()), 1); // ExifVersion Undefined(4), C0Uint8 (no passcount)
        let mut exif_off = 0u64;
        assert_eq!(TIFFWriteCustomDirectory(tif, &raw mut exif_off), 1);
        assert!(exif_off > 0);
        assert_eq!(TIFFCreateGPSDirectory(tif), 0);
        let mut gps_off = 0u64;
        assert_eq!(TIFFWriteCustomDirectory(tif, &raw mut gps_off), 0);
        assert_eq!(setf(tif, 1, c"N".as_ptr()), 1);
        assert_eq!(TIFFWriteCustomDirectory(tif, &raw mut gps_off), 1);
        assert_eq!(TIFFCreateCustomDirectory(tif, exif_arr), 0);
        TIFFFreeDirectory(tif);
        assert_eq!(TIFFCreateDirectory(tif), 0);
        TIFFClose(tif);

        // Reopen and navigate directories, custom dirs, rewrite field, unlink
        let rt = TIFFOpen(cpath.as_ptr(), c"r+".as_ptr());
        assert!(!rt.is_null());
        assert_eq!(TIFFNumberOfDirectories(rt), 2);
        assert_eq!(TIFFCurrentDirectory(rt), 0);
        assert_eq!(TIFFLastDirectory(rt), 0);
        assert!(TIFFCurrentDirOffset(rt) > 0);
        assert_eq!(TIFFReadDirectory(rt), 1);
        assert_eq!(TIFFCurrentDirectory(rt), 1);
        assert_eq!(TIFFLastDirectory(rt), 1);
        assert_eq!(TIFFSetDirectory(rt, 0), 1);
        assert_eq!(TIFFReadEXIFDirectory(rt, exif_off), 1);
        assert!(!TIFFFindField(rt, 36864, TiffDataTypeRaw(0)).is_null());
        assert_eq!(TIFFReadGPSDirectory(rt, gps_off), 1);
        assert_eq!(TIFFReadCustomDirectory(rt, exif_off, exif_arr), 1);
        assert_eq!(TIFFSetDirectory(rt, 0), 1);
        let mut new_w = 4u32;
        assert_eq!(
            _TIFFRewriteField(rt, 256, TiffDataTypeRaw(4), 1, (&raw mut new_w).cast()),
            1
        );
        assert_eq!(TIFFUnlinkDirectory(rt, 2), 1);
        assert_eq!(TIFFNumberOfDirectories(rt), 1);

        // Hook vsetfield/vgetfield briefly via TIFFAccessTagMethods
        let rtm = TIFFAccessTagMethods(rt);
        let orig_vs = (*rtm).vsetfield;
        let orig_vg = (*rtm).vgetfield;
        (*rtm).vsetfield = Some(test_vset_hook);
        (*rtm).vgetfield = Some(test_vget_hook);
        let mut tmp_v = 0u32;
        assert_eq!(getf(rt, 256, &raw mut tmp_v), 0);
        assert_eq!(setf(rt, 256, 4u32), 0);
        assert_eq!(VGET_HOOK_HITS.load(Ordering::Relaxed), 1);
        assert_eq!(VSET_HOOK_HITS.load(Ordering::Relaxed), 1);
        (*rtm).vsetfield = orig_vs;
        (*rtm).vgetfield = orig_vg;

        TIFFCleanup(rt);
    }

    TIFFSetTagExtender(prev_ext);
    TIFFSetErrorHandler(prev_err);
    let _ = std::fs::remove_file(path);
}

// SAFETY: Helper writes basic monochrome image dimensions via `TIFFSetField`.
unsafe fn tiffset_field_helper(tif: *mut Tiff, w: u32, h: u32) -> c_int {
    let setf = set_field_fn();
    // SAFETY: Caller passes valid writable `TIFF*`.
    unsafe {
        if setf(tif, 256, w) == 0 || setf(tif, 257, h) == 0 || setf(tif, 258, 8u32) == 0 {
            return 0;
        }
        if setf(tif, 277, 1u32) == 0 || setf(tif, 262, 1u32) == 0 {
            return 0;
        }
    }
    1
}

#[test]
fn raster_strile_tile_geometry_and_rgba_coverage() {
    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    // Null guards
    // SAFETY: Null pointer checks across raster & RGBA entrypoints.
    unsafe {
        assert_eq!(TIFFReadScanline(ptr::null_mut(), ptr::null_mut(), 0, 0), -1);
        assert_eq!(
            TIFFWriteScanline(ptr::null_mut(), ptr::null_mut(), 0, 0),
            -1
        );
        assert_eq!(
            TIFFReadEncodedStrip(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(
            TIFFReadRawStrip(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(
            TIFFWriteEncodedStrip(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            TIFFWriteRawStrip(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            TIFFReadEncodedTile(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(TIFFReadRawTile(ptr::null_mut(), 0, ptr::null_mut(), -1), -1);
        assert_eq!(
            TIFFWriteEncodedTile(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(TIFFWriteRawTile(ptr::null_mut(), 0, ptr::null_mut(), 0), -1);
        assert_eq!(
            TIFFReadTile(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
            -1
        );
        assert_eq!(
            TIFFWriteTile(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
            -1
        );
        assert_eq!(
            TIFFReadFromUserBuffer(ptr::null_mut(), 0, ptr::null_mut(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(TIFFReadBufferSetup(ptr::null_mut(), ptr::null_mut(), -1), 0);
        assert_eq!(
            TIFFWriteBufferSetup(ptr::null_mut(), ptr::null_mut(), -1),
            0
        );
        assert_eq!(TIFFScanlineSize(ptr::null_mut()), 0);
        assert_eq!(TIFFScanlineSize64(ptr::null_mut()), 0);
        assert_eq!(TIFFRasterScanlineSize(ptr::null_mut()), 0);
        assert_eq!(TIFFRasterScanlineSize64(ptr::null_mut()), 0);
        assert_eq!(TIFFStripSize(ptr::null_mut()), 0);
        assert_eq!(TIFFStripSize64(ptr::null_mut()), 0);
        assert_eq!(TIFFVStripSize(ptr::null_mut(), 1), 0);
        assert_eq!(TIFFVStripSize64(ptr::null_mut(), 1), 0);
        assert_eq!(TIFFRawStripSize(ptr::null_mut(), 0), -1);
        assert_eq!(TIFFRawStripSize64(ptr::null_mut(), 0), u64::MAX);
        assert_eq!(TIFFDefaultStripSize(ptr::null_mut(), 0), 0);
        assert_eq!(TIFFTileRowSize(ptr::null_mut()), 0);
        assert_eq!(TIFFTileRowSize64(ptr::null_mut()), 0);
        assert_eq!(TIFFTileSize(ptr::null_mut()), 0);
        assert_eq!(TIFFTileSize64(ptr::null_mut()), 0);
        assert_eq!(TIFFVTileSize(ptr::null_mut(), 1), 0);
        assert_eq!(TIFFVTileSize64(ptr::null_mut(), 1), 0);
        let (mut tw, mut tl) = (0u32, 0u32);
        TIFFDefaultTileSize(ptr::null_mut(), &raw mut tw, &raw mut tl);
        assert_eq!((tw, tl), (256, 256));
        assert_eq!(TIFFNumberOfStrips(ptr::null_mut()), 0);
        assert_eq!(TIFFNumberOfTiles(ptr::null_mut()), 0);
        assert_eq!(TIFFComputeStrip(ptr::null_mut(), 0, 0), 0);
        assert_eq!(TIFFComputeTile(ptr::null_mut(), 0, 0, 0, 0), 0);
        assert_eq!(TIFFCheckTile(ptr::null_mut(), 0, 0, 0, 0), 0);
        assert_eq!(TIFFCurrentRow(ptr::null()), u32::MAX);
        assert_eq!(TIFFCurrentStrip(ptr::null()), u32::MAX);
        assert_eq!(TIFFCurrentTile(ptr::null()), u32::MAX);
        assert_eq!(TIFFGetStrileOffset(ptr::null_mut(), 0), 0);
        assert_eq!(TIFFGetStrileByteCount(ptr::null_mut(), 0), 0);
        let mut pb = 0i32;
        assert_eq!(
            TIFFGetStrileOffsetWithErr(ptr::null_mut(), 0, &raw mut pb),
            0
        );
        assert_eq!(pb, 1);
        pb = 0;
        assert_eq!(
            TIFFGetStrileByteCountWithErr(ptr::null_mut(), 0, &raw mut pb),
            0
        );
        assert_eq!(pb, 1);
        let mut emsg = [0 as c_char; 1024];
        assert_eq!(TIFFRGBAImageOK(ptr::null_mut(), emsg.as_mut_ptr()), 0);
        assert_eq!(
            TIFFRGBAImageBegin(ptr::null_mut(), ptr::null_mut(), 0, emsg.as_mut_ptr()),
            0
        );
        assert_eq!(TIFFRGBAImageGet(ptr::null_mut(), ptr::null_mut(), 0, 0), 0);
        TIFFRGBAImageEnd(ptr::null_mut());
        assert_eq!(
            TIFFReadRGBAImage(ptr::null_mut(), 1, 1, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            TIFFReadRGBAImageOriented(ptr::null_mut(), 1, 1, ptr::null_mut(), 99, 0),
            0
        );
        assert_eq!(TIFFReadRGBAStrip(ptr::null_mut(), 0, ptr::null_mut()), 0);
        assert_eq!(TIFFReadRGBATile(ptr::null_mut(), 0, 0, ptr::null_mut()), 0);
    }

    // Striped RGB + RawStrip + UserBuffer + RGBAStrip
    let (spath, scpath) = temp_tif("striped_rgb");
    let setf = set_field_fn();
    // SAFETY: Exercises striped raster I/O, geometry queries, and RGBA strip/image decoding.
    unsafe {
        let tif = TIFFOpen(scpath.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());
        setf(tif, 256, 6u32);
        setf(tif, 257, 5u32);
        setf(tif, 258, 8u32);
        setf(tif, 277, 3u32);
        setf(tif, 262, 2u32);
        setf(tif, 284, 1u32);
        setf(tif, 278, 3u32);
        assert_eq!(TIFFIsTiled(tif), 0);
        assert_eq!(TIFFIsMSB2LSB(tif), 1);
        assert_eq!(TIFFIsBigEndian(tif), 0);
        assert_eq!(TIFFIsByteSwapped(tif), 0);
        assert_eq!(TIFFIsUpSampled(tif), 0);
        assert_eq!(TIFFScanlineSize(tif), 18);
        assert_eq!(TIFFScanlineSize64(tif), 18);
        assert_eq!(TIFFRasterScanlineSize(tif), 18);
        assert_eq!(TIFFRasterScanlineSize64(tif), 18);
        assert_eq!(TIFFStripSize(tif), 54);
        assert_eq!(TIFFStripSize64(tif), 54);
        assert_eq!(TIFFVStripSize(tif, 2), 36);
        assert_eq!(TIFFVStripSize64(tif, 2), 36);
        assert_eq!(TIFFDefaultStripSize(tif, 0), 455);
        assert_eq!(TIFFNumberOfStrips(tif), 2);
        assert_eq!(TIFFComputeStrip(tif, 4, 0), 1);
        assert_eq!(TIFFWriteCheck(tif, 0, c"test".as_ptr()), 1);
        assert_eq!(TIFFWriteCheck(tif, 1, c"test".as_ptr()), 0);
        assert_eq!(TIFFSetupStrips(tif), 1);
        assert_eq!(TIFFWriteBufferSetup(tif, ptr::null_mut(), 1024), 1);

        let strip0 = [0x20u8; 54];
        let strip1 = [0x80u8; 36];
        assert_eq!(
            TIFFWriteEncodedStrip(tif, 0, strip0.as_ptr().cast_mut().cast(), 54),
            54
        );
        assert_eq!(
            TIFFWriteRawStrip(tif, 1, strip1.as_ptr().cast_mut().cast(), 36),
            36
        );
        TIFFSetWriteOffset(tif, 1024);
        assert_eq!(TIFFFlushData(tif), 1);
        TIFFClose(tif);

        let rt = TIFFOpen(scpath.as_ptr(), c"r".as_ptr());
        assert!(!rt.is_null());
        assert_eq!(TIFFReadBufferSetup(rt, ptr::null_mut(), -1), 1);
        let mut pb = 1i32;
        assert!(TIFFGetStrileOffset(rt, 0) > 0);
        assert_eq!(TIFFGetStrileByteCount(rt, 0), 54);
        assert!(TIFFGetStrileOffsetWithErr(rt, 0, &raw mut pb) > 0 && pb == 0);
        assert_eq!(TIFFGetStrileByteCountWithErr(rt, 1, &raw mut pb), 36);
        assert_eq!(pb, 0);
        assert_eq!(TIFFRawStripSize(rt, 0), 54);
        assert_eq!(TIFFRawStripSize64(rt, 1), 36);

        let mut raw_buf = [0u8; 54];
        assert_eq!(TIFFReadRawStrip(rt, 0, raw_buf.as_mut_ptr().cast(), -1), 54);
        let mut dec_buf = [0u8; 54];
        assert_eq!(
            TIFFReadFromUserBuffer(
                rt,
                0,
                raw_buf.as_ptr().cast_mut().cast(),
                54,
                dec_buf.as_mut_ptr().cast(),
                54
            ),
            1
        );
        assert_eq!(dec_buf, strip0.as_slice());

        let mut emsg = [0 as c_char; 1024];
        assert_eq!(TIFFRGBAImageOK(rt, emsg.as_mut_ptr()), 1);
        let mut rgba_strip = vec![0u32; 6 * 3];
        assert_eq!(TIFFReadRGBAStrip(rt, 0, rgba_strip.as_mut_ptr()), 1);
        assert_eq!(TIFFReadRGBAStrip(rt, 1, rgba_strip.as_mut_ptr()), 0); // non-first row error
        let mut full_rgba = vec![0u32; 6 * 5];
        assert_eq!(TIFFReadRGBAImage(rt, 6, 5, full_rgba.as_mut_ptr(), 1), 1);
        let mut img = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), rt, 1, emsg.as_mut_ptr()),
            1
        );
        let im = img.assume_init_mut();
        im.row_offset = 1;
        im.col_offset = 1;
        assert_eq!(TIFFRGBAImageGet(im, full_rgba.as_mut_ptr(), 4, 4), 1);
        TIFFRGBAImageEnd(im);
        TIFFClose(rt);
    }
    let _ = std::fs::remove_file(spath);

    // Tiled image + Tile geometry + edge tile RGBA
    let (tpath, tcpath) = temp_tif("tiled_rgba");
    // SAFETY: Exercises tiled write/read, tile geometry, and `TIFFReadRGBATileExt`.
    unsafe {
        let tif = TIFFOpen(tcpath.as_ptr(), c"w8b".as_ptr());
        assert!(!tif.is_null());
        setf(tif, 256, 20u32);
        setf(tif, 257, 20u32);
        setf(tif, 258, 8u32);
        setf(tif, 277, 1u32);
        setf(tif, 262, 1u32);
        setf(tif, 322, 16u32);
        setf(tif, 323, 16u32);
        assert_eq!(TIFFIsTiled(tif), 1);
        assert_eq!(TIFFIsBigTIFF(tif), 1);
        assert_eq!(TIFFIsBigEndian(tif), 1);
        assert_eq!(TIFFTileRowSize(tif), 16);
        assert_eq!(TIFFTileRowSize64(tif), 16);
        assert_eq!(TIFFTileSize(tif), 256);
        assert_eq!(TIFFTileSize64(tif), 256);
        assert_eq!(TIFFVTileSize(tif, 4), 64);
        assert_eq!(TIFFVTileSize64(tif, 4), 64);
        assert_eq!(TIFFNumberOfTiles(tif), 4);
        assert_eq!(TIFFComputeTile(tif, 17, 17, 0, 0), 3);
        assert_eq!(TIFFCheckTile(tif, 19, 19, 0, 0), 1);
        assert_eq!(TIFFCheckTile(tif, 25, 0, 0, 0), 0);
        let (mut dtw, mut dtl) = (17u32, 31u32);
        TIFFDefaultTileSize(tif, &raw mut dtw, &raw mut dtl);
        assert_eq!((dtw, dtl), (32, 32));

        let tbuf = vec![0x77u8; 256];
        for tid in 0..3u32 {
            assert_eq!(
                TIFFWriteEncodedTile(tif, tid, tbuf.as_ptr().cast_mut().cast(), 256),
                256
            );
        }
        assert_eq!(
            TIFFWriteRawTile(tif, 3, tbuf.as_ptr().cast_mut().cast(), 256),
            256
        );
        assert_eq!(TIFFCurrentTile(tif), 3);
        TIFFClose(tif);

        let rt = TIFFOpen(tcpath.as_ptr(), c"r".as_ptr());
        assert!(!rt.is_null());
        let mut rbuf = [0u8; 256];
        assert_eq!(
            TIFFReadEncodedTile(rt, 0, rbuf.as_mut_ptr().cast(), -1),
            256
        );
        assert_eq!(TIFFReadRawTile(rt, 1, rbuf.as_mut_ptr().cast(), -1), 256);
        assert_eq!(
            TIFFReadTile(rt, rbuf.as_mut_ptr().cast(), 16, 16, 0, 0),
            256
        );
        let mut rgba_tile = [0u32; 256];
        assert_eq!(TIFFReadRGBATile(rt, 16, 16, rgba_tile.as_mut_ptr()), 1);
        assert_eq!(TIFFReadRGBATileExt(rt, 1, 0, rgba_tile.as_mut_ptr(), 1), 0); // non-corner error
        TIFFClose(rt);
    }
    let _ = std::fs::remove_file(tpath);
    TIFFSetErrorHandler(prev_err);
}

#[repr(C)]
struct TestFieldArray {
    ty: c_int,
    allocated_size: u32,
    count: u32,
    fields: *const TiffFieldInfo,
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct MemStreamState {
    buf: Vec<u8>,
    pos: usize,
    fail_read: bool,
    fail_write: bool,
    fail_seek: bool,
    hide_size: bool,
    mapped: bool,
    unmapped: bool,
    closed: bool,
}

// SAFETY: Test stream callback reads from `MemStreamState` pointer passed as `clientdata`.
unsafe extern "C" fn mem_read_cb(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    // SAFETY: `fd` points to valid `MemStreamState` owned by test stack frame.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    if st.fail_read {
        return -1;
    }
    let want = usize::try_from(size.max(0)).unwrap_or(0);
    let avail = st.buf.len().saturating_sub(st.pos);
    let take = want.min(avail);
    if take > 0 && !buf.is_null() {
        // SAFETY: Test passes valid buffer of `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(st.buf[st.pos..].as_ptr(), buf.cast(), take) };
        st.pos += take;
    }
    TmsizeT::try_from(take).unwrap_or(TmsizeT::MAX)
}

// SAFETY: Test stream callback writes into `MemStreamState`.
unsafe extern "C" fn mem_write_cb(fd: ThandleT, buf: *mut c_void, size: TmsizeT) -> TmsizeT {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    if st.fail_write {
        return 0;
    }
    let want = usize::try_from(size.max(0)).unwrap_or(0);
    if st.pos + want > st.buf.len() {
        st.buf.resize(st.pos + want, 0);
    }
    if want > 0 && !buf.is_null() {
        // SAFETY: Test passes valid readable buffer of `want` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.cast::<u8>(), st.buf[st.pos..].as_mut_ptr(), want);
        }
        st.pos += want;
    }
    TmsizeT::try_from(want).unwrap_or(TmsizeT::MAX)
}

// SAFETY: Test stream callback updates cursor position in `MemStreamState`.
unsafe extern "C" fn mem_seek_cb(fd: ThandleT, off: ToffT, whence: c_int) -> ToffT {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    if st.fail_seek {
        return u64::MAX;
    }
    let base = match whence {
        1 => st.pos as u64,
        2 => st.buf.len() as u64,
        _ => 0,
    };
    let next = base.wrapping_add(off);
    st.pos = usize::try_from(next).unwrap_or(st.buf.len());
    st.pos as u64
}

// SAFETY: Test close callback flips `closed` flag.
unsafe extern "C" fn mem_close_cb(fd: ThandleT) -> c_int {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    st.closed = true;
    0
}

// SAFETY: Test size callback returns buffer length or `u64::MAX`.
unsafe extern "C" fn mem_size_cb(fd: ThandleT) -> ToffT {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    if st.hide_size {
        u64::MAX
    } else {
        st.buf.len() as ToffT
    }
}

// SAFETY: Test map callback returns pointer to `MemStreamState::buf`.
unsafe extern "C" fn mem_map_cb(fd: ThandleT, base: *mut *mut c_void, size: *mut ToffT) -> c_int {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    st.mapped = true;
    // SAFETY: `base` and `size` are non-null writable pointers from `CabiIo`.
    unsafe {
        *base = st.buf.as_mut_ptr().cast();
        *size = st.buf.len() as ToffT;
    }
    1
}

// SAFETY: Test unmap callback records unmap invocation.
unsafe extern "C" fn mem_unmap_cb(fd: ThandleT, _base: *mut c_void, _size: ToffT) {
    // SAFETY: `fd` points to valid `MemStreamState`.
    let st = unsafe { &mut *fd.cast::<MemStreamState>() };
    st.unmapped = true;
}

// SAFETY: Failing C codec init hook for `TIFFSetCompressionScheme` error testing.
unsafe extern "C" fn failing_codec_init(_tif: *mut Tiff, _scheme: c_int) -> c_int {
    0
}

// SAFETY: Custom hook returning `1` when explicitly verifying `TIFFVGetField` hook short-circuit.
unsafe extern "C" fn test_vget_one(_tif: *mut Tiff, _tag: u32, _ap: TiffVaList) -> c_int {
    1
}

#[test]
fn extra_edge_and_branch_coverage() {
    let _guard = lock_hooks();
    let prev_e = TIFFSetErrorHandler(Some(test_err_cb));
    let prev_ee = TIFFSetErrorHandlerExt(Some(test_err_ext_cb));
    let prev_w = TIFFSetWarningHandler(Some(test_warn_cb));
    let prev_we = TIFFSetWarningHandlerExt(Some(test_warn_ext_cb));

    // 1) Options, Alloc/Math OOM & RowOffset overflow, Swab huge triple, LogLuv & Color null outputs
    // SAFETY: Exercises edge parameters, null pointers, and overflow checks safely.
    unsafe {
        let opts = TIFFOpenOptionsAlloc();
        assert!(!opts.is_null());
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 0);
        TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts, 0);
        TIFFOpenOptionsSetWarnAboutUnknownTags(ptr::null_mut(), 0);
        TIFFOpenOptionsSetWarnAboutUnknownTags(opts, 0);

        // ErrorHandlerExtR open-failure stop vs fallthrough
        TIFFOpenOptionsSetErrorHandlerExtR(opts, Some(test_err_r_cb), ptr::null_mut());
        ERR_R_RETURN.store(1, Ordering::Relaxed);
        assert!(
            TIFFOpenExt(
                c"/nonexistent_tiff_file_xyz.tif".as_ptr(),
                c"r".as_ptr(),
                opts
            )
            .is_null()
        );
        ERR_R_RETURN.store(0, Ordering::Relaxed);
        assert!(
            TIFFOpenExt(
                c"/nonexistent_tiff_file_xyz.tif".as_ptr(),
                c"r".as_ptr(),
                opts
            )
            .is_null()
        );

        // Single alloc limit + OOM paths
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 16);
        let (epath, ecpath) = temp_tif("alloc_lim");
        let ltif = TIFFOpenExt(ecpath.as_ptr(), c"w".as_ptr(), opts);
        assert!(!ltif.is_null());
        assert!(_TIFFCheckMalloc(ltif, 64, 1, c"over".as_ptr()).is_null());
        assert!(_TIFFCheckMalloc(ptr::null_mut(), TmsizeT::MAX, 1, c"oom".as_ptr()).is_null());
        let okp = _TIFFCheckMalloc(ptr::null_mut(), 8, 1, c"small".as_ptr());
        assert!(!okp.is_null());
        assert!(
            _TIFFCheckRealloc(ptr::null_mut(), okp, TmsizeT::MAX, 1, c"oom_re".as_ptr()).is_null()
        );
        _TIFFfree(okp);
        assert_eq!(
            _TIFFComputeRowOffset(ltif, TmsizeT::MAX / 2, 4, ptr::null()),
            0
        );
        TIFFClose(ltif);
        let _ = std::fs::remove_file(epath);

        // Corrupt file open failure (finalize_open Err path)
        let (bpath, bcpath) = temp_tif("bad_hdr");
        std::fs::write(&bpath, b"NOT_A_TIFF").unwrap();
        assert!(TIFFOpenExt(bcpath.as_ptr(), c"r".as_ptr(), opts).is_null());
        let _ = std::fs::remove_file(bpath);
        TIFFOpenOptionsFree(opts);

        // Zero-length C runtime memory ops
        let mut dummy = [1u8, 2, 3, 4];
        _TIFFmemset(ptr::null_mut(), 0, 0);
        _TIFFmemcpy(dummy.as_mut_ptr().cast(), dummy.as_ptr().cast(), 0);
        assert_eq!(
            _TIFFmemcmp(dummy.as_ptr().cast(), dummy.as_ptr().cast(), 0),
            0
        );
        TIFFSwabArrayOfTriples(dummy.as_mut_ptr(), TmsizeT::MAX);

        // LogLuv degenerate / out-of-gamut inputs
        let _ = LogLuv24fromXYZ([-1.0f32, 0.0, 0.0].as_ptr(), 0);
        let _ = LogLuv24fromXYZ([10.0f32, 0.001, 0.0].as_ptr(), 0);

        // YCbCr & CIELab null output pointers + zero range step
        let ysz = TiffYCbCrToRgb::required_single_buffer_bytes();
        let yraw = _TIFFmalloc(TmsizeT::try_from(ysz).unwrap());
        assert_eq!(TIFFYCbCrToRGBInit(yraw.cast(), ptr::null(), ptr::null()), 0);
        TIFFYCbCrtoRGB(
            yraw.cast(),
            128,
            128,
            128,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        _TIFFfree(yraw);

        let zero_step_disp = TiffDisplay {
            d_mat: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            d_ycr: 100.0,
            d_ycg: 100.0,
            d_ycb: 100.0,
            d_vrwr: 255,
            d_vrwg: 255,
            d_vrwb: 255,
            d_y0r: 1.0,
            d_y0g: 1.0,
            d_y0b: 1.0,
            d_gamma_r: 2.2,
            d_gamma_g: 2.2,
            d_gamma_b: 2.2,
        };
        let mut rw = [100.0f32, 100.0, 100.0];
        let mut lab = std::mem::MaybeUninit::<TiffCieLabToRgb>::zeroed();
        assert_eq!(
            TIFFCIELabToRGBInit(lab.as_mut_ptr(), &raw const zero_step_disp, rw.as_mut_ptr()),
            0
        );
        TIFFCIELabToXYZ(
            lab.as_mut_ptr(),
            100,
            0,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        TIFFXYZToRGB(
            lab.as_mut_ptr(),
            0.5,
            0.5,
            0.5,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        let mut zero_lab = lab.assume_init();
        zero_lab.rstep = 0.0;
        let (mut r_out, mut g_out, mut b_out) = (0u32, 0u32, 0u32);
        TIFFXYZToRGB(
            &raw mut zero_lab,
            1.0,
            1.0,
            1.0,
            &raw mut r_out,
            &raw mut g_out,
            &raw mut b_out,
        );

        // Diagnostics with null main handler & null %s string arg
        TIFFSetErrorHandler(None);
        TIFFSetWarningHandler(None);
        (err_fn())(c"OnlyExt".as_ptr(), c"%s".as_ptr(), ptr::null::<c_char>());
        (warn_fn())(c"OnlyExtW".as_ptr(), c"%s".as_ptr(), ptr::null::<c_char>());
        TIFFSetErrorHandler(Some(test_err_cb));
        TIFFSetWarningHandler(Some(test_warn_cb));
    }

    // 2) ClientOpen mmap, SEEK_END fallback, error paths, fd open guards, ClientInfo
    // SAFETY: Drives `TIFFClientOpen` and `TIFFFdOpen` error/mmap/size paths.
    unsafe {
        assert!(TIFFFdOpen(-1, c"bad".as_ptr(), c"r".as_ptr()).is_null());
        assert!(TIFFFdOpen(0, ptr::null(), ptr::null()).is_null());
        assert!(
            TIFFClientOpen(
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                None,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_null()
        );
        assert!(
            TIFFClientOpen(
                c"no_procs".as_ptr(),
                c"r".as_ptr(),
                ptr::null_mut(),
                None,
                None,
                Some(mem_seek_cb),
                None,
                None,
                None,
                None
            )
            .is_null()
        );

        let mut st = MemStreamState::default();
        let st_ptr = (&raw mut st).cast::<c_void>();
        let wt = TIFFClientOpen(
            c"mem_w".as_ptr(),
            c"w".as_ptr(),
            st_ptr,
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!wt.is_null());
        let setf = set_field_fn();
        setf(wt, 256, 2u32);
        setf(wt, 257, 2u32);
        setf(wt, 258, 8u32);
        setf(wt, 277, 1u32);
        setf(wt, 262, 1u32);
        let row = [9u8, 8];
        assert_eq!(
            TIFFWriteScanline(wt, row.as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        assert_eq!(
            TIFFWriteScanline(wt, row.as_ptr().cast_mut().cast(), 1, 0),
            1
        );
        TIFFClose(wt);
        assert!(st.closed);

        // Reopen via mapped "r" mode + verify ClientInfo + read-only failures
        st.closed = false;
        st.pos = 0;
        let rt = TIFFClientOpen(
            c"mem_r".as_ptr(),
            c"r".as_ptr(),
            st_ptr,
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            Some(mem_map_cb),
            Some(mem_unmap_cb),
        );
        assert!(!rt.is_null());
        assert!(st.mapped);
        let mut rbuf = [0u8; 2];
        assert_eq!(TIFFReadScanline(rt, rbuf.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(rbuf, [9, 8]);
        assert!(TIFFGetClientInfo(rt, ptr::null()).is_null());
        TIFFSetClientInfo(rt, ptr::null_mut(), ptr::null());
        let mut cinfo_a = 1u8;
        let mut cinfo_b = 2u8;
        TIFFSetClientInfo(rt, (&raw mut cinfo_a).cast(), c"k".as_ptr());
        TIFFSetClientInfo(rt, (&raw mut cinfo_b).cast(), c"k".as_ptr());
        assert_eq!(
            TIFFGetClientInfo(rt, c"k".as_ptr()),
            (&raw mut cinfo_b).cast()
        );
        assert!(TIFFGetClientInfo(rt, c"missing".as_ptr()).is_null());

        // Read-only directory & I/O failures
        assert_eq!(TIFFFlush(rt), 1);
        assert_eq!(TIFFFlushData(rt), 1);
        assert_eq!(TIFFWriteDirectory(rt), 0);
        assert_eq!(TIFFRewriteDirectory(rt), 0);
        assert_eq!(TIFFCheckpointDirectory(rt), 0);
        assert_eq!(TIFFCreateDirectory(rt), -1);
        assert_eq!(TIFFCreateEXIFDirectory(rt), -1);
        assert_eq!(TIFFCreateGPSDirectory(rt), -1);
        assert_eq!(TIFFCreateCustomDirectory(rt, ptr::null()), -1);
        assert_eq!(TIFFWriteCustomDirectory(rt, ptr::null_mut()), 0);
        assert_eq!(TIFFSetupStrips(rt), 0);
        assert_eq!(TIFFUnlinkDirectory(rt, 1), 0);
        assert_eq!(TIFFReadDirectory(rt), 0);
        assert_eq!(TIFFSetDirectory(rt, 5), 0);
        assert_eq!(TIFFSetSubDirectory(rt, 99999), 0);
        assert_eq!(TIFFReadEXIFDirectory(rt, 0), 0);
        assert_eq!(TIFFReadGPSDirectory(rt, 0), 0);
        assert_eq!(TIFFReadCustomDirectory(rt, 0, ptr::null()), 0);
        assert_eq!(TIFFReadCustomDirectory(rt, 99999, ptr::null()), 0);
        assert_eq!(TIFFWriteCheck(rt, 0, ptr::null()), 0);
        assert_eq!(TIFFDeferStrileArrayWriting(rt), 0);
        assert_eq!(TIFFForceStrileArrayWriting(rt), 0);
        TIFFClose(rt);
        assert!(st.unmapped && st.closed);

        // Open with hide_size=true (SEEK_END fallback) and then trigger read/seek failures
        st.hide_size = true;
        st.closed = false;
        let rt2 = TIFFClientOpen(
            c"mem_sz".as_ptr(),
            c"rm".as_ptr(),
            st_ptr,
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!rt2.is_null());
        st.fail_read = true;
        let mut r2 = [0u8; 2];
        assert_eq!(TIFFReadRawStrip(rt2, 0, r2.as_mut_ptr().cast(), -1), -1);
        st.fail_read = false;
        st.fail_seek = true;
        assert_eq!(TIFFReadRawStrip(rt2, 0, r2.as_mut_ptr().cast(), -1), -1);
        st.fail_seek = false;
        TIFFClose(rt2);

        // Failing write_proc & seek_proc on append/write
        let mut st_bad = MemStreamState {
            buf: st.buf.clone(),
            ..Default::default()
        };
        let wb = TIFFClientOpen(
            c"mem_badw".as_ptr(),
            c"a".as_ptr(),
            (&raw mut st_bad).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!wb.is_null());
        st_bad.fail_write = true;
        setf(wb, 256, 2u32);
        setf(wb, 257, 2u32);
        setf(wb, 258, 8u32);
        setf(wb, 277, 1u32);
        setf(wb, 262, 1u32);
        assert_eq!(
            TIFFWriteRawStrip(wb, 0, row.as_ptr().cast_mut().cast(), 2),
            -1
        );
        let _ = TIFFWriteScanline(wb, row.as_ptr().cast_mut().cast(), 0, 0);
        assert_eq!(TIFFFlushData(wb), 0);
        assert_eq!(TIFFFlush(wb), 0);
        TIFFCleanup(wb);
    }

    // 3) Exhaustive FieldDataTypes (scalar, C0, passcount=0 & >0, anonymous upgrade, codec failures)
    let (fpath, fcpath) = temp_tif("all_tag_types");
    // SAFETY: Tests all field type marshaling variants, ColorMap/TransferFunction errors, and codecs.
    unsafe {
        let tif = TIFFOpen(fcpath.as_ptr(), c"w8".as_ptr());
        assert!(!tif.is_null());
        let setf = set_field_fn();
        let getf = get_field_fn();
        let getdf = get_field_def_fn();

        // Call built-in noop codec init directly + test failing user codec registration
        let c1 = TIFFFindCODEC(1);
        assert!(!c1.is_null());
        assert_eq!(((*c1).init.unwrap())(tif, 1), 1);
        assert_eq!(TIFFSetCompressionScheme(ptr::null_mut(), 1), 0);
        let bad_c = TIFFRegisterCODEC(65444, ptr::null(), Some(failing_codec_init));
        assert!(!bad_c.is_null());
        assert_eq!(TIFFSetCompressionScheme(tif, 65444), 0);
        TIFFUnRegisterCODEC(bad_c);

        // Check calling GetMapFileProc/GetUnmapFileProc on fd-backed TIFF
        assert_eq!(
            TIFFGetMapFileProc(tif).unwrap()(TIFFClientdata(tif), ptr::null_mut(), ptr::null_mut()),
            0
        );
        TIFFGetUnmapFileProc(tif).unwrap()(TIFFClientdata(tif), ptr::null_mut(), 0);

        // FieldCache hit on non-zero dt + repeated TIFFFieldWithName
        let f_w4 = TIFFFindField(tif, 256, TiffDataTypeRaw(4));
        assert!(!f_w4.is_null());
        assert_eq!(TIFFFindField(tif, 256, TiffDataTypeRaw(4)), f_w4);
        assert_eq!(
            TIFFFieldWithName(tif, c"ImageWidth".as_ptr()),
            TIFFFieldWithName(tif, c"ImageWidth".as_ptr())
        );

        // Register custom fields covering EVERY TIFFDataType for scalar, C0, C16/C32 arrays
        let mut custom_defs: Vec<TiffFieldInfo> = Vec::new();
        // Type codes: 1=Byte,2=Ascii,3=Short,4=Long,5=Rational,6=SByte,7=Undef,8=SShort,9=SLong,10=SRational,11=Float,12=Double,13=Ifd,16=Long8,17=SLong8,18=Ifd8
        let mut tag_id = 65350u32;
        for &dt in &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18] {
            // passcount with rc=-3 (sgcs=4)
            custom_defs.push(TiffFieldInfo {
                field_tag: tag_id,
                field_readcount: -3,
                field_writecount: -3,
                field_type: TiffDataTypeRaw(dt),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"CustomPC".as_ptr(),
            });
            tag_id += 1;
            // C0 fixed-count 3 array (for non-Ascii)
            if dt != 2 {
                custom_defs.push(TiffFieldInfo {
                    field_tag: tag_id,
                    field_readcount: 3,
                    field_writecount: 3,
                    field_type: TiffDataTypeRaw(dt),
                    field_bit: 65,
                    field_oktochange: 1,
                    field_passcount: 0,
                    field_name: c"CustomC0".as_ptr(),
                });
                tag_id += 1;
            }
            // Scalar (rc=-1 for variable-length C string Ascii, rc=1 for numeric)
            let sc_cnt = if dt == 2 { -1 } else { 1 };
            custom_defs.push(TiffFieldInfo {
                field_tag: tag_id,
                field_readcount: sc_cnt,
                field_writecount: sc_cnt,
                field_type: TiffDataTypeRaw(dt),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CustomSc".as_ptr(),
            });
            tag_id += 1;
        }
        // C16 passcount u16 (rc=-1) + Double Rational (NoType template fallback rc=99)
        custom_defs.push(TiffFieldInfo {
            field_tag: 65490,
            field_readcount: -1,
            field_writecount: -1,
            field_type: TiffDataTypeRaw(3),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 1,
            field_name: c"CustomC16Short".as_ptr(),
        });
        custom_defs.push(TiffFieldInfo {
            field_tag: 65491,
            field_readcount: 99,
            field_writecount: 99,
            field_type: TiffDataTypeRaw(18),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: c"TemplateFallback".as_ptr(),
        });
        assert_eq!(
            TIFFMergeFieldInfo(
                tif,
                custom_defs.as_ptr(),
                u32::try_from(custom_defs.len()).unwrap()
            ),
            0
        );

        // Set & Get passcount=0, passcount>0, C0, and scalar across all 16 types
        let mut t = 65350u32;
        for &dt in &[1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18] {
            let pc_tag = t;
            t += 1;
            let mut cnt32 = 0u32;
            let mut out_ptr: *const c_void = ptr::null();
            match dt {
                1 | 7 => {
                    let a = [1u8, 2];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<u8>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                    assert_eq!(cnt32, 2);
                }
                2 => {
                    let s = b"ab\0";
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<c_char>()), 1);
                    assert_eq!(setf(tif, pc_tag, 3u32, s.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                3 => {
                    let a = [10u16, 20];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<u16>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                4 | 13 => {
                    let a = [10u32, 20];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<u32>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                5 => {
                    let a = [1.5f64, 0.5];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<f64>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                10 => {
                    let a = [1.5f64, -0.5];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<f64>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                6 => {
                    let a = [-1i8, 2];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<i8>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                8 => {
                    let a = [-10i16, 20];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<i16>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                9 => {
                    let a = [-100i32, 200];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<i32>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                11 => {
                    let a = [1.0f32, 2.0];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<f32>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                12 => {
                    let a = [1.0f64, 2.0];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<f64>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                16 | 18 => {
                    let a = [10u64, 20];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<u64>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                17 => {
                    let a = [-10i64, 20];
                    assert_eq!(setf(tif, pc_tag, 0u32, ptr::null::<i64>()), 1);
                    assert_eq!(setf(tif, pc_tag, 2u32, a.as_ptr()), 1);
                    assert_eq!(getf(tif, pc_tag, &raw mut cnt32, &raw mut out_ptr), 1);
                }
                _ => {}
            }
            if dt != 2 {
                let c0_tag = t;
                t += 1;
                let mut c0_out: *const c_void = ptr::null();
                assert_eq!(setf(tif, c0_tag, ptr::null::<c_void>()), 0);
                match dt {
                    1 | 7 => assert_eq!(setf(tif, c0_tag, [1u8, 2, 3].as_ptr()), 1),
                    6 => assert_eq!(setf(tif, c0_tag, [-1i8, 2, 3].as_ptr()), 1),
                    3 => assert_eq!(setf(tif, c0_tag, [1u16, 2, 3].as_ptr()), 1),
                    8 => assert_eq!(setf(tif, c0_tag, [-1i16, 2, 3].as_ptr()), 1),
                    4 | 13 => assert_eq!(setf(tif, c0_tag, [1u32, 2, 3].as_ptr()), 1),
                    9 => assert_eq!(setf(tif, c0_tag, [-1i32, 2, 3].as_ptr()), 1),
                    11 => assert_eq!(setf(tif, c0_tag, [1.0f32, 2.0, 3.0].as_ptr()), 1),
                    12 | 5 | 10 => assert_eq!(setf(tif, c0_tag, [1.5f64, 2.5, 3.5].as_ptr()), 1),
                    16 | 18 => assert_eq!(setf(tif, c0_tag, [1u64, 2, 3].as_ptr()), 1),
                    17 => assert_eq!(setf(tif, c0_tag, [-1i64, 2, 3].as_ptr()), 1),
                    _ => {}
                }
                assert_eq!(getf(tif, c0_tag, &raw mut c0_out), 1);
            }
            let sc_tag = t;
            t += 1;
            let mut sc_buf = [0u64; 2];
            match dt {
                1 | 7 => {
                    assert_eq!(setf(tif, sc_tag, 5u32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                6 => {
                    assert_eq!(setf(tif, sc_tag, -5i32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                2 => {
                    assert_eq!(setf(tif, sc_tag, c"hi".as_ptr()), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                3 => {
                    assert_eq!(setf(tif, sc_tag, 12u32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                8 => {
                    assert_eq!(setf(tif, sc_tag, -12i32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                4 | 13 => {
                    assert_eq!(setf(tif, sc_tag, 100u32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                9 => {
                    assert_eq!(setf(tif, sc_tag, -100i32), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                11 => {
                    assert_eq!(setf(tif, sc_tag, 2.5f64), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                12 | 5 | 10 => {
                    assert_eq!(setf(tif, sc_tag, 3.5f64), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                16 | 18 => {
                    assert_eq!(setf(tif, sc_tag, 123u64), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                17 => {
                    assert_eq!(setf(tif, sc_tag, -123i64), 1);
                    assert_eq!(getf(tif, sc_tag, sc_buf.as_mut_ptr()), 1);
                }
                _ => {}
            }
            assert_eq!(getf(tif, sc_tag, ptr::null_mut::<c_void>()), 1);
        }

        // C16 passcount u16 + InkNames/ColorMap/TransferFunction error paths + _TIFFRewriteField guards
        let s16 = [7u16, 8];
        let mut cnt16 = 0u16;
        let mut s16_out: *const u16 = ptr::null();
        assert_eq!(setf(tif, 65490, 2u32, s16.as_ptr()), 1);
        assert_eq!(getf(tif, 65490, &raw mut cnt16, &raw mut s16_out), 1);
        assert_eq!(cnt16, 2);

        assert_eq!(setf(tif, 333, 0i32, ptr::null::<c_char>()), 0);
        assert_eq!(
            setf(
                tif,
                320,
                ptr::null::<u16>(),
                ptr::null::<u16>(),
                ptr::null::<u16>()
            ),
            0
        );
        assert_eq!(
            _TIFFRewriteField(tif, 256, TiffDataTypeRaw(4), -1, ptr::null_mut()),
            0
        );
        assert_eq!(
            _TIFFRewriteField(
                tif,
                256,
                TiffDataTypeRaw(2),
                2,
                c"x".as_ptr().cast_mut().cast()
            ),
            0
        );
        assert_eq!(getf(tif, 99999, &raw mut t), 0);
        assert_eq!(getdf(tif, 99999, &raw mut t), 0);
        TIFFPrintDirectory(tif, ptr::null_mut(), 0);
        TIFFPrintDirectory(ptr::null_mut(), ptr::null_mut(), 0);

        // Interop TestFieldArray domain=3
        let interop_arr = TestFieldArray {
            ty: 3,
            allocated_size: 0,
            count: 0,
            fields: ptr::null(),
        };
        assert_eq!(
            TIFFCreateCustomDirectory(tif, (&raw const interop_arr).cast::<TiffFieldArray>()),
            0
        );
        TIFFFreeDirectory(tif);
        assert_eq!(TIFFCreateDirectory(tif), 0);

        // Hook vgetfield short-circuit in TIFFVGetFieldDefaulted + None hooks
        let tm = TIFFAccessTagMethods(tif);
        let orig_vg = (*tm).vgetfield;
        (*tm).vgetfield = Some(test_vget_one);
        let mut out_v = 0u32;
        assert_eq!(getdf(tif, 274, &raw mut out_v), 1);
        (*tm).vgetfield = None;
        (*tm).vsetfield = None;
        assert_eq!(setf(tif, 256, 4u32), 0);
        assert_eq!(getf(tif, 256, &raw mut out_v), 0);
        (*tm).vgetfield = orig_vg;
        TIFFCleanup(tif);
    }
    let _ = std::fs::remove_file(fpath);

    // 4) RGBA OK / Begin / Strip / Tile / YCbCr / Palette / ExtraSamples / Corrupt error paths
    let (ypath, ycpath) = temp_tif("rgba_edge_cases");
    // SAFETY: Drives RGBA validation, Palette, ExtraSamples, YCbCr, and corrupt strile branches.
    unsafe {
        let tif = TIFFOpen(ycpath.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());
        let setf = set_field_fn();
        let mut emsg = [0 as c_char; 1024];
        assert_eq!(TIFFRGBAImageOK(tif, ptr::null_mut()), 0); // missing ImageWidth
        assert_eq!(TIFFRGBAImageOK(tif, emsg.as_mut_ptr()), 0);
        let mut img = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), tif, 0, emsg.as_mut_ptr()),
            0
        );

        // Unsupported bps=7 -> rgba_image_ok error
        setf(tif, 256, 2u32);
        setf(tif, 257, 2u32);
        setf(tif, 258, 7u32);
        setf(tif, 277, 1u32);
        setf(tif, 262, 1u32);
        assert_eq!(TIFFRGBAImageOK(tif, emsg.as_mut_ptr()), 0);
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), tif, 0, emsg.as_mut_ptr()),
            0
        );

        // Associated & Unassociated Alpha
        setf(tif, 258, 8u32);
        setf(tif, 277, 4u32);
        setf(tif, 262, 2u32);
        let es_assoc = [1u16];
        setf(tif, 338, 1u32, es_assoc.as_ptr());
        assert_eq!(TIFFRGBAImageOK(tif, emsg.as_mut_ptr()), 1);
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), tif, 0, emsg.as_mut_ptr()),
            1
        );
        TIFFRGBAImageEnd(img.as_mut_ptr());
        let es_unassoc = [2u16];
        setf(tif, 338, 1u32, es_unassoc.as_ptr());
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), tif, 0, emsg.as_mut_ptr()),
            1
        );
        TIFFRGBAImageEnd(img.as_mut_ptr());

        // Palette + YCbCr metadata paths on TIFFRGBAImageOK
        let cmap: Vec<u16> = (0u16..256).map(|i| i * 257).collect();
        TIFFUnsetField(tif, 338);
        setf(tif, 277, 1u32);
        setf(tif, 262, 3u32);
        setf(tif, 320, cmap.as_ptr(), cmap.as_ptr(), cmap.as_ptr());
        assert_eq!(TIFFRGBAImageOK(tif, emsg.as_mut_ptr()), 1);
        TIFFClose(tif);

        let ycbcr_tif = TIFFOpen(ycpath.as_ptr(), c"w".as_ptr());
        setf(ycbcr_tif, 256, 4u32);
        setf(ycbcr_tif, 257, 4u32);
        setf(ycbcr_tif, 258, 8u32);
        setf(ycbcr_tif, 277, 3u32);
        setf(ycbcr_tif, 262, 6u32);
        let wp = [0.3127f32, 0.3290];
        let luma = [0.299f32, 0.587, 0.114];
        let rbw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
        setf(ycbcr_tif, 318, wp.as_ptr());
        setf(ycbcr_tif, 529, luma.as_ptr());
        setf(ycbcr_tif, 532, rbw.as_ptr());
        setf(ycbcr_tif, 530, 2u32, 2u32);
        setf(ycbcr_tif, 531, 1u32);
        assert_eq!(TIFFRGBAImageOK(ycbcr_tif, emsg.as_mut_ptr()), 1);

        // Write corrupt LZW strip (truncated invalid bytes) to trigger read_errors + stop=0/1
        setf(ycbcr_tif, 262, 1u32);
        setf(ycbcr_tif, 277, 1u32);
        setf(ycbcr_tif, 259, 5u32);
        setf(ycbcr_tif, 278, 4u32);
        let bad_lzw = [0xFFu8, 0xFF];
        assert_eq!(
            TIFFWriteRawStrip(ycbcr_tif, 0, bad_lzw.as_ptr().cast_mut().cast(), 2),
            2
        );
        TIFFClose(ycbcr_tif);

        let rt = TIFFOpen(ycpath.as_ptr(), c"r".as_ptr());
        assert!(!rt.is_null());
        let mut rgba = [0u32; 16];
        assert_eq!(
            TIFFReadRGBAImageOriented(rt, 4, 4, rgba.as_mut_ptr(), -1, 0),
            1
        );
        assert_eq!(
            TIFFReadRGBAImageOriented(rt, 4, 4, rgba.as_mut_ptr(), -1, 1),
            0
        );
        assert_eq!(
            TIFFReadRGBAImage(rt, u32::MAX, u32::MAX, rgba.as_mut_ptr(), 1),
            0
        );
        assert_eq!(TIFFReadRGBAStripExt(rt, 0, rgba.as_mut_ptr(), 1), 0);
        assert_eq!(TIFFReadRGBATileExt(rt, 0, 0, rgba.as_mut_ptr(), 0), 0);
        assert_eq!(TIFFReadScanline(rt, rgba.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(
            TIFFReadEncodedStrip(rt, 0, rgba.as_mut_ptr().cast(), -1),
            -1
        );
        assert_eq!(
            TIFFReadFromUserBuffer(
                rt,
                0,
                bad_lzw.as_ptr().cast_mut().cast(),
                2,
                rgba.as_mut_ptr().cast(),
                16
            ),
            0
        );
        assert_eq!(TIFFWriteScanline(rt, rgba.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(
            TIFFWriteEncodedStrip(rt, 0, rgba.as_mut_ptr().cast(), 4),
            -1
        );
        assert_eq!(TIFFWriteEncodedTile(rt, 0, rgba.as_mut_ptr().cast(), 4), -1);
        assert_eq!(TIFFWriteRawTile(rt, 0, rgba.as_mut_ptr().cast(), 4), -1);
        assert_eq!(TIFFWriteTile(rt, rgba.as_mut_ptr().cast(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFReadTile(rt, rgba.as_mut_ptr().cast(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFReadEncodedTile(rt, 0, rgba.as_mut_ptr().cast(), -1), -1);
        assert_eq!(TIFFReadRawTile(rt, 0, rgba.as_mut_ptr().cast(), -1), -1);
        assert_eq!(TIFFComputeStrip(rt, 999, 0), 0);
        let mut pb = 0i32;
        assert_eq!(TIFFGetStrileOffsetWithErr(rt, 999, &raw mut pb), 0);
        assert_eq!(pb, 1);
        assert_eq!(TIFFGetStrileByteCountWithErr(rt, 999, &raw mut pb), 0);
        assert_eq!(pb, 1);
        TIFFDefaultTileSize(rt, ptr::null_mut(), ptr::null_mut());
        TIFFClose(rt);
    }
    let _ = std::fs::remove_file(ypath);

    TIFFSetErrorHandler(prev_e);
    TIFFSetErrorHandlerExt(prev_ee);
    TIFFSetWarningHandler(prev_w);
    TIFFSetWarningHandlerExt(prev_we);
}

static WARN_R_RETURN: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

// SAFETY: Test `TIFFWarningHandlerExtR` callback returns the test-configured stop flag.
unsafe extern "C" fn local_warn_r_cb(
    _tif: *mut Tiff,
    _user: *mut c_void,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) -> c_int {
    WARN_R_RETURN.load(Ordering::Relaxed)
}

// SAFETY: Minimal codec init hook returning success (`1`).
unsafe extern "C" fn local_codec_ok(_tif: *mut Tiff, _scheme: c_int) -> c_int {
    1
}

// SAFETY: Minimal codec init hook returning failure (`0`) to test rollback.
unsafe extern "C" fn local_codec_fail(_tif: *mut Tiff, _scheme: c_int) -> c_int {
    0
}

// SAFETY: Codec init hook that closes `tif` and returns `0` to exercise handle-gone rollback branch.
unsafe extern "C" fn local_codec_close_and_fail(tif: *mut Tiff, _scheme: c_int) -> c_int {
    // SAFETY: `tif` is an owned live `*mut Tiff` handed in during test.
    unsafe { TIFFClose(tif) };
    0
}

// SAFETY: Re-entrant error callback returning `0` so global handlers still execute.
unsafe extern "C" fn local_err_r_continue(
    _tif: *mut Tiff,
    _user: *mut c_void,
    _module: *const c_char,
    _fmt: *const c_char,
    _ap: TiffVaList,
) -> c_int {
    0
}

#[test]
#[allow(clippy::too_many_lines)]
fn edge_coverage_part2() {
    use std::os::unix::io::IntoRawFd;

    let _guard = lock_hooks();
    let prev_e = TIFFSetErrorHandler(Some(test_err_cb));
    let prev_ee = TIFFSetErrorHandlerExt(Some(test_err_ext_cb));
    let prev_w = TIFFSetWarningHandler(Some(test_warn_cb));
    let prev_we = TIFFSetWarningHandlerExt(Some(test_warn_ext_cb));

    // SAFETY: Exercises C ABI codecs, swabbing, POSIX fd I/O, custom fields, RGBA tiles/strips, raster guards, and IFD errors.
    unsafe {
        let setf = set_field_fn();
        let getf = get_field_fn();
        let warn_r = warn_ext_r_fn();

        // 1) Codecs, Swab/BitRev zero-len & null, ClientInfo null, WarningHandlerExtR stop=1/0
        let codec_list = TIFFGetConfiguredCODECs();
        assert!(!codec_list.is_null());
        _TIFFfree(codec_list.cast());
        assert!(TIFFFindCODEC(65001).is_null());
        assert_eq!(TIFFSetCompressionScheme(ptr::null_mut(), 1), 0);
        let r1 = TIFFRegisterCODEC(65010, c"TestA".as_ptr(), Some(local_codec_ok));
        assert!(!r1.is_null());
        let r2 = TIFFRegisterCODEC(65010, c"TestB".as_ptr(), Some(local_codec_ok));
        assert!(!r2.is_null());
        TIFFUnRegisterCODEC(r2);
        let mut dummy_codec = tiff::abi_types::TiffCodec {
            name: c"Unreg".as_ptr(),
            scheme: 65011,
            init: Some(local_codec_ok),
        };
        TIFFUnRegisterCODEC(&raw mut dummy_codec);

        let mut swab_buf = [0x0102u16, 0x0304];
        TIFFSwabArrayOfShort(swab_buf.as_mut_ptr(), 0);
        TIFFSwabArrayOfLong(swab_buf.as_mut_ptr().cast(), 0);
        TIFFSwabArrayOfLong8(swab_buf.as_mut_ptr().cast(), 0);
        TIFFSwabArrayOfFloat(swab_buf.as_mut_ptr().cast(), 0);
        TIFFSwabArrayOfDouble(swab_buf.as_mut_ptr().cast(), 0);
        TIFFSwabArrayOfTriples(swab_buf.as_mut_ptr().cast(), 0);
        TIFFReverseBits(ptr::null_mut(), 4);
        TIFFReverseBits(swab_buf.as_mut_ptr().cast(), 0);

        TIFFSetClientInfo(ptr::null_mut(), ptr::null_mut(), c"x".as_ptr());
        assert!(TIFFGetClientInfo(ptr::null_mut(), c"x".as_ptr()).is_null());

        // 2) POSIX fd I/O via TIFFFdOpen / TIFFFdOpenExt + WarningHandlerExtR
        let (fd_path, fd_cpath) = temp_tif("fd_io");
        let w_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&fd_path)
            .unwrap();
        let w_fd = w_file.into_raw_fd();
        assert!(TIFFFdOpen(w_fd, fd_cpath.as_ptr(), ptr::null()).is_null());

        let wopts = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetWarningHandlerExtR(wopts, Some(local_warn_r_cb), ptr::null_mut());
        let fdtif = TIFFFdOpenExt(w_fd, fd_cpath.as_ptr(), c"w+".as_ptr(), wopts);
        assert!(!fdtif.is_null());
        WARN_R_RETURN.store(1, Ordering::Relaxed);
        warn_r(fdtif, c"Mod".as_ptr(), c"warn %d".as_ptr(), 1);
        WARN_R_RETURN.store(0, Ordering::Relaxed);
        warn_r(fdtif, c"Mod".as_ptr(), c"warn %d".as_ptr(), 2);

        setf(fdtif, 256, 2u32);
        setf(fdtif, 257, 2u32);
        setf(fdtif, 258, 8u32);
        setf(fdtif, 277, 1u32);
        setf(fdtif, 262, 1u32);
        setf(fdtif, 278, 2u32);
        let mut row2 = [10u8, 20u8];
        assert_eq!(TIFFWriteScanline(fdtif, row2.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(fdtif, row2.as_mut_ptr().cast(), 1, 0), 1);
        assert_eq!(TIFFCurrentRow(fdtif), 2);
        let _ = TIFFCurrentStrip(fdtif);
        TIFFClose(fdtif);
        TIFFOpenOptionsFree(wopts);

        let r_file = std::fs::File::open(&fd_path).unwrap();
        let r_fd = r_file.into_raw_fd();
        let r_fdtif = TIFFFdOpen(r_fd, fd_cpath.as_ptr(), c"r".as_ptr());
        assert!(!r_fdtif.is_null());
        let mut in2 = [0u8; 2];
        assert_eq!(TIFFReadScanline(r_fdtif, in2.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(in2, [10u8, 20u8]);
        assert_eq!(TIFFWriteBufferSetup(r_fdtif, ptr::null_mut(), -1), 0);
        let _ = TIFFReadBufferSetup(r_fdtif, ptr::null_mut(), -2);
        let _ = TIFFReadBufferSetup(r_fdtif, ptr::null_mut(), 0);
        TIFFClose(r_fdtif);
        let _ = std::fs::remove_file(fd_path);

        // 3) Custom directories, field info edges, TransferFunction/ColorMap GetField, Rational & PassCount
        let (fpath, fcpath) = temp_tif("fields_edge");
        let ctif = TIFFOpen(fcpath.as_ptr(), c"w".as_ptr());
        assert!(!ctif.is_null());
        let gps_arr = TestFieldArray {
            ty: 2,
            allocated_size: 0,
            count: 0,
            fields: ptr::null(),
        };
        let _ = TIFFCreateCustomDirectory(ctif, (&raw const gps_arr).cast());
        let main_arr = TestFieldArray {
            ty: 99,
            allocated_size: 0,
            count: 0,
            fields: ptr::null(),
        };
        let _ = TIFFCreateCustomDirectory(ctif, (&raw const main_arr).cast());
        TIFFCleanup(ctif);

        let ftif = TIFFOpen(fcpath.as_ptr(), c"w".as_ptr());
        assert!(!ftif.is_null());
        assert_eq!(TIFFMergeFieldInfo(ftif, ptr::null(), 0), 0);
        assert_eq!(TIFFMergeFieldInfo(ftif, ptr::null(), 1), -1);
        assert_eq!(TIFFMergeFieldInfo(ptr::null_mut(), ptr::null(), 1), -1);
        let custom_fields = [
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65020,
                field_readcount: 1,
                field_writecount: 1,
                field_type: tiff::abi_types::TiffDataTypeRaw(3),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65021,
                field_readcount: -2,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(3),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"VarScalarTag".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65022,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(3),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"SppArrayTag".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65023,
                field_readcount: 2,
                field_writecount: 2,
                field_type: tiff::abi_types::TiffDataTypeRaw(3),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"ShortPairTag".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(ftif, custom_fields.as_ptr(), 4), 0);
        setf(ftif, 277, 2u32);
        setf(ftif, 65021, 77u32);
        let spp_vals = [11u16, 22u16];
        setf(ftif, 65022, spp_vals.as_ptr());
        let pair_vals = [33u16, 44u16];
        setf(ftif, 65023, pair_vals.as_ptr());

        assert!(TIFFFieldWithTag(ptr::null_mut(), 256).is_null());
        assert!(TIFFFindField(ptr::null_mut(), 256, tiff::abi_types::TiffDataTypeRaw(0)).is_null());
        assert!(!TIFFFindField(ftif, 256, tiff::abi_types::TiffDataTypeRaw(4)).is_null());
        assert!(TIFFFieldWithName(ptr::null_mut(), c"ImageWidth".as_ptr()).is_null());
        assert!(!TIFFFieldWithName(ftif, c"ImageWidth".as_ptr()).is_null());
        assert_eq!(TIFFFieldTag(ptr::null()), 0);
        assert!(TIFFFieldName(ptr::null()).is_null());
        assert_eq!(TIFFFieldDataType(ptr::null()).0, 0);
        assert_eq!(TIFFFieldReadCount(ptr::null()), 0);
        assert_eq!(TIFFFieldWriteCount(ptr::null()), 0);
        assert_eq!(TIFFFieldPassCount(ptr::null()), 0);
        assert_eq!(TIFFFieldIsAnonymous(ptr::null()), 0);
        assert_eq!(TIFFFieldSetGetSize(ptr::null()), 0);
        assert_eq!(TIFFFieldSetGetCountSize(ptr::null()), 0);

        // TransferFunction & ColorMap GetField + nulls + short length errors
        setf(ftif, 256, 2u32);
        setf(ftif, 257, 2u32);
        setf(ftif, 258, 4u32);
        setf(ftif, 277, 1u32);
        setf(ftif, 262, 1u32);
        let tf16 = [123u16; 16];
        assert_eq!(setf(ftif, 301, tf16.as_ptr()), 1);
        let mut out_tf: *const u16 = ptr::null();
        assert_eq!(getf(ftif, 301, &raw mut out_tf), 1);
        assert!(!out_tf.is_null());
        setf(ftif, 258, 8u32);
        assert_eq!(getf(ftif, 301, &raw mut out_tf), 0);

        setf(ftif, 258, 4u32);
        setf(ftif, 262, 3u32);
        let cm16 = [5u16; 16];
        assert_eq!(
            setf(ftif, 320, cm16.as_ptr(), cm16.as_ptr(), cm16.as_ptr()),
            1
        );
        let (mut r_cm, mut g_cm, mut b_cm): (*const u16, *const u16, *const u16) =
            (ptr::null(), ptr::null(), ptr::null());
        assert_eq!(
            getf(ftif, 320, &raw mut r_cm, &raw mut g_cm, &raw mut b_cm),
            1
        );
        assert_eq!(
            getf(
                ftif,
                320,
                ptr::null_mut::<*const u16>(),
                ptr::null_mut::<*const u16>(),
                ptr::null_mut::<*const u16>()
            ),
            1
        );
        setf(ftif, 258, 8u32);
        assert_eq!(
            getf(ftif, 320, &raw mut r_cm, &raw mut g_cm, &raw mut b_cm),
            0
        );

        // WhitePoint (C0Float Rational), XResolution (scalar Rational), PageNumber null ptrs, ExtraSamples PassCount u16
        let wp2 = [0.3127f32, 0.3290f32];
        setf(ftif, 318, wp2.as_ptr());
        let mut out_wp: *const f32 = ptr::null();
        assert_eq!(getf(ftif, 318, &raw mut out_wp), 1);
        setf(ftif, 282, 72.0f64);
        let mut out_xres = 0.0f32;
        assert_eq!(getf(ftif, 282, &raw mut out_xres), 1);
        setf(ftif, 297, 1u32, 5u32);
        assert_eq!(
            getf(ftif, 297, ptr::null_mut::<u16>(), ptr::null_mut::<u16>()),
            1
        );
        let es1 = [1u16];
        setf(ftif, 277, 2u32);
        setf(ftif, 338, 1u32, es1.as_ptr());
        let mut es_cnt = 0u16;
        let mut es_ptr: *const u16 = ptr::null();
        assert_eq!(getf(ftif, 338, &raw mut es_cnt, &raw mut es_ptr), 1);
        assert_eq!(
            getf(
                ftif,
                338,
                ptr::null_mut::<u16>(),
                ptr::null_mut::<*const u16>()
            ),
            1
        );

        assert_eq!(
            _TIFFRewriteField(
                ptr::null_mut(),
                256,
                tiff::abi_types::TiffDataTypeRaw(4),
                1,
                ptr::null_mut()
            ),
            0
        );
        assert_eq!(
            _TIFFRewriteField(
                ftif,
                256,
                tiff::abi_types::TiffDataTypeRaw(4),
                1,
                ptr::null_mut()
            ),
            0
        );
        TIFFCleanup(ftif);

        let rwtif = TIFFOpen(fcpath.as_ptr(), c"w".as_ptr());
        setf(rwtif, 256, 2u32);
        setf(rwtif, 257, 2u32);
        setf(rwtif, 258, 8u32);
        setf(rwtif, 277, 1u32);
        setf(rwtif, 262, 1u32);
        setf(rwtif, 278, 2u32);
        let strip_data = [1u8, 2, 3, 4];
        TIFFWriteEncodedStrip(rwtif, 0, strip_data.as_ptr().cast_mut().cast(), 4);
        TIFFClose(rwtif);
        let ro_tif = TIFFOpen(fcpath.as_ptr(), c"r".as_ptr());
        let mut rw_val = 2u32;
        assert_eq!(
            _TIFFRewriteField(
                ro_tif,
                256,
                tiff::abi_types::TiffDataTypeRaw(4),
                1,
                (&raw mut rw_val).cast()
            ),
            0
        );
        // Raster read_strile_into_c_buf & null pb_err guards
        assert_eq!(TIFFReadEncodedStrip(ro_tif, 0, ptr::null_mut(), 4), -1);
        let mut partial2 = [0u8; 2];
        assert_eq!(
            TIFFReadEncodedStrip(ro_tif, 0, partial2.as_mut_ptr().cast(), 2),
            2
        );
        assert_eq!(
            TIFFReadEncodedStrip(ro_tif, 999, partial2.as_mut_ptr().cast(), -1),
            -1
        );
        assert_eq!(
            TIFFReadRawStrip(ro_tif, 999, partial2.as_mut_ptr().cast(), -1),
            -1
        );
        assert_eq!(TIFFGetStrileOffsetWithErr(ro_tif, 999, ptr::null_mut()), 0);
        assert_eq!(
            TIFFGetStrileByteCountWithErr(ro_tif, 999, ptr::null_mut()),
            0
        );
        TIFFClose(ro_tif);
        let _ = std::fs::remove_file(fpath);

        // 4) RGBA header validation error branches & YCbCr decoding & TIFFRGBAImageGet edge offsets
        let (hpath, hcpath) = temp_tif("rgba_hdr_errs");
        let htif = TIFFOpen(hcpath.as_ptr(), c"w".as_ptr());
        let mut emsg = [0 as c_char; 1024];
        // No-width raster guards on live handle
        assert_eq!(TIFFReadScanline(htif, ptr::null_mut(), 0, 0), -1);
        assert_eq!(TIFFWriteScanline(htif, ptr::null_mut(), 0, 0), -1);
        assert_eq!(TIFFReadEncodedStrip(htif, 0, ptr::null_mut(), -1), -1);
        assert_eq!(TIFFReadRawStrip(htif, 0, ptr::null_mut(), -1), -1);
        assert_eq!(TIFFReadEncodedTile(htif, 0, ptr::null_mut(), -1), -1);
        assert_eq!(TIFFReadRawTile(htif, 0, ptr::null_mut(), -1), -1);
        assert_eq!(TIFFReadTile(htif, ptr::null_mut(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFWriteTile(htif, ptr::null_mut(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFReadRGBAStripExt(htif, 0, ptr::null_mut(), 1), 0);
        assert_eq!(TIFFReadRGBATileExt(htif, 0, 0, ptr::null_mut(), 1), 0);

        setf(htif, 256, 4u32);
        assert_eq!(TIFFRGBAImageOK(htif, emsg.as_mut_ptr()), 0); // missing ImageLength
        setf(htif, 257, 4u32);
        assert_eq!(TIFFRGBAImageOK(htif, emsg.as_mut_ptr()), 0); // missing Photometric
        setf(htif, 262, 999u32);
        assert_eq!(TIFFRGBAImageOK(htif, emsg.as_mut_ptr()), 0); // invalid Photometric
        setf(htif, 262, 1u32);
        let _ = setf(htif, 284, 9u32);
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        setf(htif, 284, 1u32);
        let _ = setf(htif, 339, 9u32);
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        setf(htif, 339, 1u32);
        let _ = setf(htif, 266, 9u32);
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        setf(htif, 266, 1u32);
        setf(htif, 277, 4u32);
        setf(htif, 262, 2u32);
        let bad_es = [99u16];
        let _ = setf(htif, 338, 1u32, bad_es.as_ptr());
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        TIFFUnsetField(htif, 338);
        setf(htif, 277, 1u32);
        setf(htif, 262, 3u32);
        setf(htif, 258, 4u32);
        let cm_short = [0u16; 16];
        setf(
            htif,
            320,
            cm_short.as_ptr(),
            cm_short.as_ptr(),
            cm_short.as_ptr(),
        );
        setf(htif, 258, 8u32);
        assert_eq!(TIFFRGBAImageOK(htif, emsg.as_mut_ptr()), 0); // ColorMap wrong length for bps=8
        TIFFUnsetField(htif, 320);

        setf(htif, 277, 3u32);
        setf(htif, 262, 6u32);
        let _ = setf(htif, 530, 3u32, 3u32);
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        setf(htif, 530, 2u32, 2u32);
        let _ = setf(htif, 531, 9u32);
        let _ = TIFFRGBAImageOK(htif, emsg.as_mut_ptr());
        setf(htif, 531, 1u32);
        let ycbcr_bytes = [128u8; 24];
        assert_eq!(
            TIFFWriteEncodedStrip(htif, 0, ycbcr_bytes.as_ptr().cast_mut().cast(), 24),
            24
        );
        TIFFClose(htif);

        let yrt = TIFFOpen(hcpath.as_ptr(), c"r".as_ptr());
        assert!(!yrt.is_null());
        let mut rgba64 = [0u32; 64];
        assert_eq!(TIFFReadRGBAImage(yrt, 4, 4, rgba64.as_mut_ptr(), 1), 1);
        assert_eq!(TIFFReadRGBAStripExt(yrt, 0, rgba64.as_mut_ptr(), 1), 1);

        // TIFFRGBAImageGet null/overflow/offset/unset-width guards
        let mut img = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
        assert_eq!(
            TIFFRGBAImageGet(ptr::null_mut(), rgba64.as_mut_ptr(), 4, 4),
            0
        );
        assert_eq!(
            TIFFRGBAImageGet(img.as_mut_ptr(), rgba64.as_mut_ptr(), 4, 4),
            0
        );
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), yrt, 0, emsg.as_mut_ptr()),
            1
        );
        assert_eq!(
            TIFFRGBAImageGet(img.as_mut_ptr(), rgba64.as_mut_ptr(), u32::MAX, u32::MAX),
            0
        );
        assert_eq!(
            TIFFRGBAImageGet(
                img.as_mut_ptr(),
                rgba64.as_mut_ptr(),
                u32::MAX,
                1_000_000_000
            ),
            0
        );
        (*img.as_mut_ptr()).row_offset = -1;
        (*img.as_mut_ptr()).col_offset = -1;
        assert_eq!(
            TIFFRGBAImageGet(img.as_mut_ptr(), rgba64.as_mut_ptr(), 8, 8),
            0
        );
        TIFFRGBAImageEnd(img.as_mut_ptr());
        TIFFClose(yrt);

        // Unset ImageWidth on a writable handle after TIFFRGBAImageBegin to trigger header error in Get
        let u_tif = TIFFOpen(hcpath.as_ptr(), c"w".as_ptr());
        setf(u_tif, 256, 4u32);
        setf(u_tif, 257, 4u32);
        setf(u_tif, 258, 8u32);
        setf(u_tif, 277, 1u32);
        setf(u_tif, 262, 1u32);
        assert_eq!(
            TIFFRGBAImageBegin(img.as_mut_ptr(), u_tif, 0, emsg.as_mut_ptr()),
            1
        );
        TIFFUnsetField(u_tif, 256);
        assert_eq!(
            TIFFRGBAImageGet(img.as_mut_ptr(), rgba64.as_mut_ptr(), 4, 4),
            0
        );
        TIFFRGBAImageEnd(img.as_mut_ptr());
        TIFFCleanup(u_tif);
        let _ = std::fs::remove_file(hpath);

        // Null pointer guards for TIFFReadRGBAStripExt / TIFFReadRGBATileExt & corrupt stop=0
        assert_eq!(
            TIFFReadRGBAStripExt(ptr::null_mut(), 0, rgba64.as_mut_ptr(), 1),
            0
        );
        assert_eq!(
            TIFFReadRGBATileExt(ptr::null_mut(), 0, 0, rgba64.as_mut_ptr(), 1),
            0
        );

        let (clpath, clcpath) = temp_tif("corrupt_lzw_stop0");
        let clt = TIFFOpen(clcpath.as_ptr(), c"w".as_ptr());
        setf(clt, 256, 4u32);
        setf(clt, 257, 4u32);
        setf(clt, 258, 8u32);
        setf(clt, 277, 1u32);
        setf(clt, 262, 1u32);
        setf(clt, 259, 5u32);
        let bad_lzw = [0xFFu8, 0xFF];
        TIFFWriteRawStrip(clt, 0, bad_lzw.as_ptr().cast_mut().cast(), 2);
        TIFFClose(clt);
        let clrt = TIFFOpen(clcpath.as_ptr(), c"r".as_ptr());
        let mut cimg = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
        assert_eq!(
            TIFFRGBAImageBegin(cimg.as_mut_ptr(), clrt, 0, emsg.as_mut_ptr()),
            1
        );
        let mut rgba16 = [0u32; 16];
        assert_eq!(
            TIFFRGBAImageGet(cimg.as_mut_ptr(), rgba16.as_mut_ptr(), 4, 4),
            1
        );
        TIFFRGBAImageEnd(cimg.as_mut_ptr());
        assert_eq!(TIFFReadRGBAStripExt(clrt, 0, rgba16.as_mut_ptr(), 0), 1);
        TIFFClose(clrt);
        let _ = std::fs::remove_file(clpath);

        // 5) Tiled TIFF: full 16x16, partial 20x20 edge, TIFFReadRGBATileExt, TIFFDefaultTileSize, corrupt tiled LZW
        let (t1path, t1cpath) = temp_tif("tile_full_and_partial");
        let mut dtw = 17u32;
        let mut dth = 19u32;
        TIFFDefaultTileSize(ptr::null_mut(), &raw mut dtw, &raw mut dth);
        assert_eq!(dtw, 32);
        assert_eq!(dth, 32);

        let wt1 = TIFFOpen(t1cpath.as_ptr(), c"w".as_ptr());
        setf(wt1, 256, 20u32);
        setf(wt1, 257, 20u32);
        setf(wt1, 258, 8u32);
        setf(wt1, 277, 1u32);
        setf(wt1, 262, 1u32);
        setf(wt1, 322, 16u32);
        setf(wt1, 323, 16u32);
        let tile_in = [0x77u8; 256];
        for (tx, ty) in [(0u32, 0u32), (16, 0), (0, 16), (16, 16)] {
            assert_eq!(
                TIFFWriteTile(wt1, tile_in.as_ptr().cast_mut().cast(), tx, ty, 0, 0),
                256
            );
        }
        TIFFClose(wt1);

        let rt1 = TIFFOpen(t1cpath.as_ptr(), c"r".as_ptr());
        let mut tile_out = [0u8; 256];
        assert_eq!(
            TIFFReadTile(rt1, tile_out.as_mut_ptr().cast(), 0, 0, 0, 0),
            256
        );
        assert_eq!(
            TIFFReadEncodedTile(rt1, 0, tile_out.as_mut_ptr().cast(), -1),
            256
        );
        assert_eq!(
            TIFFReadRawTile(rt1, 0, tile_out.as_mut_ptr().cast(), -1),
            256
        );
        let _ = TIFFCurrentTile(rt1);
        let mut trgb = [0u32; 256];
        assert_eq!(TIFFReadRGBATileExt(rt1, 0, 0, trgb.as_mut_ptr(), 1), 1);
        assert_eq!(TIFFReadRGBATileExt(rt1, 16, 16, trgb.as_mut_ptr(), 1), 1);
        assert_eq!(TIFFReadRGBAStripExt(rt1, 0, trgb.as_mut_ptr(), 1), 0);
        TIFFClose(rt1);
        let _ = std::fs::remove_file(t1path);

        let (ctpath, ctcpath) = temp_tif("corrupt_tile_lzw");
        let wct = TIFFOpen(ctcpath.as_ptr(), c"w".as_ptr());
        setf(wct, 256, 16u32);
        setf(wct, 257, 16u32);
        setf(wct, 258, 8u32);
        setf(wct, 277, 1u32);
        setf(wct, 262, 1u32);
        setf(wct, 322, 16u32);
        setf(wct, 323, 16u32);
        setf(wct, 259, 5u32);
        TIFFWriteRawTile(wct, 0, bad_lzw.as_ptr().cast_mut().cast(), 2);
        TIFFClose(wct);
        let rct = TIFFOpen(ctcpath.as_ptr(), c"r".as_ptr());
        assert_eq!(TIFFReadRGBATileExt(rct, 0, 0, trgb.as_mut_ptr(), 0), 1);
        assert_eq!(TIFFReadRGBATileExt(rct, 0, 0, trgb.as_mut_ptr(), 1), 0);
        TIFFClose(rct);
        let _ = std::fs::remove_file(ctpath);

        // Null & no-width raster calls
        assert_eq!(TIFFReadScanline(ptr::null_mut(), ptr::null_mut(), 0, 0), -1);
        assert_eq!(
            TIFFWriteScanline(ptr::null_mut(), ptr::null_mut(), 0, 0),
            -1
        );
        assert_eq!(
            TIFFReadEncodedStrip(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(
            TIFFReadRawStrip(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(
            TIFFWriteEncodedStrip(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            TIFFWriteRawStrip(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            TIFFReadEncodedTile(ptr::null_mut(), 0, ptr::null_mut(), -1),
            -1
        );
        assert_eq!(TIFFReadRawTile(ptr::null_mut(), 0, ptr::null_mut(), -1), -1);
        assert_eq!(
            TIFFWriteEncodedTile(ptr::null_mut(), 0, ptr::null_mut(), 0),
            -1
        );
        assert_eq!(TIFFWriteRawTile(ptr::null_mut(), 0, ptr::null_mut(), 0), -1);
        assert_eq!(
            TIFFReadTile(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
            -1
        );
        assert_eq!(
            TIFFWriteTile(ptr::null_mut(), ptr::null_mut(), 0, 0, 0, 0),
            -1
        );
        assert_eq!(
            TIFFReadFromUserBuffer(ptr::null_mut(), 0, ptr::null_mut(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(TIFFReadBufferSetup(ptr::null_mut(), ptr::null_mut(), 0), 0);
        assert_eq!(TIFFWriteBufferSetup(ptr::null_mut(), ptr::null_mut(), 0), 0);
        assert_eq!(TIFFCurrentRow(ptr::null_mut()), u32::MAX);
        assert_eq!(TIFFCurrentStrip(ptr::null_mut()), u32::MAX);
        assert_eq!(TIFFCurrentTile(ptr::null_mut()), u32::MAX);
        let mut pb = 0i32;
        assert_eq!(
            TIFFGetStrileOffsetWithErr(ptr::null_mut(), 0, ptr::null_mut()),
            0
        );
        assert_eq!(
            TIFFGetStrileOffsetWithErr(ptr::null_mut(), 0, &raw mut pb),
            0
        );
        assert_eq!(pb, 1);
        assert_eq!(
            TIFFGetStrileByteCountWithErr(ptr::null_mut(), 0, ptr::null_mut()),
            0
        );
        assert_eq!(
            TIFFGetStrileByteCountWithErr(ptr::null_mut(), 0, &raw mut pb),
            0
        );
        assert_eq!(pb, 1);

        // 6) Directory EXIF IFD matches_parent, SetSubDirectory, FreeDirectory, corrupt IFD chain
        let (epath, ecpath) = temp_tif("exif_and_corrupt_ifd");
        let dtif = TIFFOpen(ecpath.as_ptr(), c"w".as_ptr());
        assert_eq!(TIFFCreateEXIFDirectory(dtif), 0);
        setf(dtif, 36867, c"2026:11:24 00:00:00".as_ptr());
        let mut exif_off = 0u64;
        assert_eq!(TIFFWriteCustomDirectory(dtif, &raw mut exif_off), 1);
        assert!(exif_off > 0);
        assert_eq!(TIFFCreateDirectory(dtif), 0);
        setf(dtif, 256, 2u32);
        setf(dtif, 257, 2u32);
        setf(dtif, 258, 8u32);
        setf(dtif, 277, 1u32);
        setf(dtif, 262, 1u32);
        setf(dtif, 278, 2u32);
        setf(dtif, 34665, exif_off);
        let s4 = [1u8, 2, 3, 4];
        TIFFWriteEncodedStrip(dtif, 0, s4.as_ptr().cast_mut().cast(), 4);
        assert_eq!(TIFFWriteDirectory(dtif), 1);
        // Write 2nd directory so we can later truncate it and trigger IFD chain errors
        setf(dtif, 256, 2u32);
        setf(dtif, 257, 2u32);
        setf(dtif, 258, 8u32);
        setf(dtif, 277, 1u32);
        setf(dtif, 262, 1u32);
        setf(dtif, 278, 2u32);
        TIFFWriteEncodedStrip(dtif, 0, s4.as_ptr().cast_mut().cast(), 4);
        assert_eq!(TIFFWriteDirectory(dtif), 1);
        TIFFFreeDirectory(dtif);
        TIFFClose(dtif);

        let drt = TIFFOpen(ecpath.as_ptr(), c"r".as_ptr());
        assert!(!drt.is_null());
        let dir0_off = TIFFCurrentDirOffset(drt);
        assert!(dir0_off > 0);
        assert_eq!(TIFFReadEXIFDirectory(drt, exif_off), 1);
        assert_eq!(TIFFSetSubDirectory(drt, dir0_off), 1);
        assert_eq!(TIFFSetSubDirectory(drt, exif_off), 0);
        assert_eq!(TIFFReadEXIFDirectory(drt, 999_999), 0);
        TIFFClose(drt);

        let mut bytes = std::fs::read(&epath).unwrap();
        let mut mem = MemStreamState {
            buf: bytes.clone(),
            ..MemStreamState::default()
        };
        let mtif = TIFFClientOpen(
            c"mem_dir_err".as_ptr(),
            c"r".as_ptr(),
            (&raw mut mem).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!mtif.is_null());
        mem.fail_read = true;
        mem.fail_seek = true;
        let _ = TIFFReadDirectory(mtif);
        let _ = TIFFSetDirectory(mtif, 1);
        let _ = TIFFNumberOfDirectories(mtif);
        TIFFClose(mtif);

        bytes.truncate(bytes.len().saturating_sub(24));
        std::fs::write(&epath, &bytes).unwrap();
        let corrupt_dir = TIFFOpen(ecpath.as_ptr(), c"r".as_ptr());
        assert!(!corrupt_dir.is_null());
        assert_eq!(TIFFReadDirectory(corrupt_dir), 0);
        TIFFClose(corrupt_dir);
        bytes.truncate(14);
        std::fs::write(&epath, &bytes).unwrap();
        let corrupt_dir0 = TIFFOpen(ecpath.as_ptr(), c"r".as_ptr());
        assert!(corrupt_dir0.is_null());
        let _ = std::fs::remove_file(epath);

        // 7) Remaining high-yield branch sweep: codec override lookup, GPS/Custom IFDs, null-buf raster, field edges
        let ov_codec = TIFFRegisterCODEC(1, c"OverrideNone".as_ptr(), Some(local_codec_ok));
        assert!(!ov_codec.is_null());
        let ov_list = TIFFGetConfiguredCODECs();
        assert!(!ov_list.is_null());
        _TIFFfree(ov_list.cast());
        TIFFUnRegisterCODEC(ov_codec);

        let (gpath, gcpath) = temp_tif("gps_custom_raster_fields");
        let gtif = TIFFOpen(gcpath.as_ptr(), c"w".as_ptr());
        assert!(!gtif.is_null());
        assert_eq!(TIFFCreateGPSDirectory(gtif), 0);
        setf(gtif, 1, c"N".as_ptr());
        let mut gps_off = 0u64;
        assert_eq!(TIFFWriteCustomDirectory(gtif, &raw mut gps_off), 1);
        assert_eq!(TIFFCreateDirectory(gtif), 0);

        let extra_custom = [
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65024,
                field_readcount: 1,
                field_writecount: 1,
                field_type: tiff::abi_types::TiffDataTypeRaw(4),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: ptr::null(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65025,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(11),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"FloatArrC0".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65026,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(2),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"AsciiC0".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65027,
                field_readcount: 1,
                field_writecount: 1,
                field_type: tiff::abi_types::TiffDataTypeRaw(2),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"AsciiScalar".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(gtif, extra_custom.as_ptr(), 4), 0);
        setf(gtif, 256, 4u32);
        setf(gtif, 257, 4u32);
        setf(gtif, 258, 4u32);
        setf(gtif, 277, 4u32);
        setf(gtif, 262, 2u32);
        let es1 = [1u16];
        setf(gtif, 338, 1u32, es1.as_ptr());
        let tf16 = [7u16; 16];
        let _ = setf(gtif, 301, tf16.as_ptr(), tf16.as_ptr(), tf16.as_ptr());
        setf(gtif, 65024, 123u32);
        let f_arr = [1.5f32, 2.5, 3.5, 4.5];
        let _ = setf(gtif, 65025, f_arr.as_ptr());
        let _ = setf(gtif, 65026, c"abc".as_ptr());
        let _ = setf(gtif, 65027, c"def".as_ptr());
        let mut out_f_ptr: *const f32 = ptr::null();
        let _ = getf(gtif, 65025, &raw mut out_f_ptr);
        let mut out_s1: *const c_char = ptr::null();
        let _ = getf(gtif, 65026, &raw mut out_s1);
        let _ = getf(gtif, 65027, &raw mut out_s1);

        // Null-va & null-tif & error-path field API calls
        assert_eq!(setf(ptr::null_mut(), 256, 4u32), 0);
        assert_eq!(TIFFVGetField(ptr::null_mut(), 256, ptr::null_mut()), 0);
        assert_eq!(TIFFVSetField(ptr::null_mut(), 256, ptr::null_mut()), 0);
        assert_eq!(TIFFVGetField(gtif, 256, ptr::null_mut()), 0);
        assert_eq!(TIFFVGetFieldDefaulted(gtif, 256, ptr::null_mut()), 0);
        assert_eq!(TIFFVSetField(gtif, 256, ptr::null_mut()), 0);
        assert_eq!(
            TIFFMergeFieldInfo(ptr::null_mut(), extra_custom.as_ptr(), 1),
            -1
        );
        assert_eq!(setf(gtif, 99999, 1u32), 0);
        assert_eq!(setf(gtif, 258, 0u32), 0);
        assert_eq!(setf(gtif, 278, 0u32), 0);
        assert_eq!(setf(gtif, 338, 1u32, ptr::null::<u16>()), 0);
        assert!(TIFFFindField(ptr::null_mut(), 256, tiff::abi_types::TiffDataTypeRaw(4)).is_null());
        let mut dummy_out = 0u32;
        assert_eq!(getf(gtif, 99999, &raw mut dummy_out), 0);
        TIFFPrintDirectory(ptr::null_mut(), ptr::null_mut(), 0);
        let mut rw_bad = 1u32;
        assert_eq!(
            _TIFFRewriteField(
                gtif,
                256,
                tiff::abi_types::TiffDataTypeRaw(0),
                1,
                (&raw mut rw_bad).cast()
            ),
            0
        );
        assert_eq!(
            _TIFFRewriteField(
                ptr::null_mut(),
                256,
                tiff::abi_types::TiffDataTypeRaw(4),
                1,
                (&raw mut rw_bad).cast()
            ),
            0
        );

        let more_custom = [
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65028,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"DblSppTag".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65029,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(3),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"ShortPassCnt2".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65030,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(11),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"FloatPassCnt".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(gtif, more_custom.as_ptr(), 3), 0);
        setf(gtif, 65028, 2.25f64);
        let sp2 = [5u16, 6u16];
        setf(gtif, 65029, 2u32, sp2.as_ptr());
        let mut cnt16 = 0u16;
        let mut out_sp2: *const u16 = ptr::null();
        let _ = getf(gtif, 65029, &raw mut cnt16, &raw mut out_sp2);
        setf(gtif, 65030, 2u32, f_arr.as_ptr());
        let mut cnt32 = 0u32;
        let mut out_fp2: *const f32 = ptr::null();
        let _ = getf(gtif, 65030, &raw mut cnt32, &raw mut out_fp2);

        // Null buffer checks on live handle WITH valid ImageWidth & Tile/Strip sizes
        setf(gtif, 258, 8u32);
        setf(gtif, 277, 1u32);
        setf(gtif, 262, 1u32);
        setf(gtif, 278, 4u32);
        assert_eq!(TIFFReadScanline(gtif, ptr::null_mut(), 0, 0), -1);
        assert_eq!(TIFFWriteScanline(gtif, ptr::null_mut(), 0, 0), -1);
        assert_eq!(TIFFWriteEncodedStrip(gtif, 0, ptr::null_mut(), 4), -1);
        assert_eq!(TIFFWriteRawStrip(gtif, 0, ptr::null_mut(), 4), -1);
        assert_eq!(TIFFReadRawStrip(gtif, 0, ptr::null_mut(), 4), -1);
        assert_eq!(
            TIFFReadFromUserBuffer(gtif, 0, ptr::null_mut(), 0, ptr::null_mut(), 0),
            0
        );
        let strip_4x4 = [0u8; 16];
        setf(gtif, 34853, gps_off);
        assert_eq!(
            TIFFWriteEncodedStrip(gtif, 0, strip_4x4.as_ptr().cast_mut().cast(), 16),
            16
        );
        TIFFClose(gtif);

        let grt = TIFFOpen(gcpath.as_ptr(), c"r".as_ptr());
        assert!(!grt.is_null());
        assert_eq!(setf(grt, 256, 9u32), 0);
        assert_eq!(TIFFReadGPSDirectory(grt, gps_off), 1);
        let mut gps_ref_s: *const c_char = ptr::null();
        assert_eq!(getf(grt, 1, &raw mut gps_ref_s), 1);
        assert_eq!(getf(grt, 1, ptr::null_mut::<*const c_char>()), 1);
        let mut main_w_in_gps = 0u32;
        let _ = getf(grt, 256, &raw mut main_w_in_gps);
        let _ = TIFFFindField(grt, 256, tiff::abi_types::TiffDataTypeRaw(4));
        let _ = TIFFFieldWithName(grt, c"ImageWidth".as_ptr());
        let gps_f = TIFFFindField(grt, 1, tiff::abi_types::TiffDataTypeRaw(0));
        assert!(!gps_f.is_null());
        assert!(!TIFFFindField(grt, 1, tiff::abi_types::TiffDataTypeRaw(2)).is_null());
        assert!(TIFFFieldWithName(grt, ptr::null()).is_null());
        assert!(!TIFFFieldWithName(grt, TIFFFieldName(gps_f)).is_null());
        let main_arr2 = TestFieldArray {
            ty: 0,
            allocated_size: 0,
            count: 0,
            fields: ptr::null(),
        };
        let _ = TIFFReadCustomDirectory(grt, gps_off, (&raw const main_arr2).cast());
        assert_eq!(TIFFReadEXIFDirectory(grt, 0), 0);
        TIFFClose(grt);
        let _ = std::fs::remove_file(gpath);

        // Non-null buffers with null `tif` and no-width `ntif` so raster guards run past `buf.is_null()`
        let mut nb = [0u8; 16];
        let nb_ptr = nb.as_mut_ptr().cast::<c_void>();
        assert_eq!(TIFFReadScanline(ptr::null_mut(), nb_ptr, 0, 0), -1);
        assert_eq!(TIFFWriteScanline(ptr::null_mut(), nb_ptr, 0, 0), -1);
        assert_eq!(TIFFWriteEncodedStrip(ptr::null_mut(), 0, nb_ptr, 4), -1);
        assert_eq!(TIFFWriteRawStrip(ptr::null_mut(), 0, nb_ptr, 4), -1);
        assert_eq!(TIFFWriteEncodedTile(ptr::null_mut(), 0, nb_ptr, 4), -1);
        assert_eq!(TIFFWriteRawTile(ptr::null_mut(), 0, nb_ptr, 4), -1);
        assert_eq!(TIFFWriteTile(ptr::null_mut(), nb_ptr, 0, 0, 0, 0), -1);
        assert_eq!(
            TIFFReadFromUserBuffer(ptr::null_mut(), 0, nb_ptr, 4, nb_ptr, 4),
            0
        );

        let (ntpath, ntcpath) = temp_tif("null_buf_tiled_and_rgba");
        let ntif = TIFFOpen(ntcpath.as_ptr(), c"w".as_ptr());
        let mut rgba_dummy = [0u32; 16];
        assert_eq!(TIFFReadRGBAStripExt(ntif, 0, rgba_dummy.as_mut_ptr(), 1), 0);
        assert_eq!(
            TIFFReadRGBATileExt(ntif, 0, 0, rgba_dummy.as_mut_ptr(), 1),
            0
        );
        assert_eq!(TIFFReadScanline(ntif, nb_ptr, 0, 0), -1);
        assert_eq!(TIFFWriteScanline(ntif, nb_ptr, 0, 0), -1);
        assert_eq!(TIFFReadEncodedStrip(ntif, 0, nb_ptr, -1), -1);
        assert_eq!(TIFFReadEncodedTile(ntif, 0, nb_ptr, -1), -1);
        assert_eq!(TIFFReadTile(ntif, nb_ptr, 0, 0, 0, 0), -1);
        assert_eq!(TIFFWriteTile(ntif, nb_ptr, 0, 0, 0, 0), -1);
        setf(ntif, 256, 16u32);
        setf(ntif, 257, 16u32);
        setf(ntif, 258, 8u32);
        setf(ntif, 277, 1u32);
        setf(ntif, 262, 1u32);
        setf(ntif, 322, 16u32);
        setf(ntif, 323, 16u32);
        assert_eq!(TIFFReadEncodedTile(ntif, 0, ptr::null_mut(), 256), -1);
        assert_eq!(TIFFReadRawTile(ntif, 0, ptr::null_mut(), 256), -1);
        assert_eq!(TIFFWriteEncodedTile(ntif, 0, ptr::null_mut(), 256), -1);
        assert_eq!(TIFFWriteRawTile(ntif, 0, ptr::null_mut(), 256), -1);
        assert_eq!(TIFFReadTile(ntif, ptr::null_mut(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFWriteTile(ntif, ptr::null_mut(), 0, 0, 0, 0), -1);
        assert_eq!(TIFFReadBufferSetup(ntif, nb_ptr, 0), 1);
        TIFFCleanup(ntif);
        let _ = std::fs::remove_file(ntpath);

        // _TIFFRewriteField error path inside MemStreamState write failure
        let mut rw_mem = MemStreamState::default();
        let rw_mtif = TIFFClientOpen(
            c"rw_err".as_ptr(),
            c"w".as_ptr(),
            (&raw mut rw_mem).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!rw_mtif.is_null());
        rw_mem.fail_write = true;
        let _ = _TIFFRewriteField(
            rw_mtif,
            65500,
            tiff::abi_types::TiffDataTypeRaw(4),
            1,
            nb_ptr,
        );
        TIFFCleanup(rw_mtif);

        // 8) Client I/O error callbacks, null diagnostics, custom NoType, passcount, overflow tile_size, patched IFD RGBA
        (err_fn())(ptr::null(), ptr::null());
        (err_ext_fn())(ptr::null_mut(), ptr::null(), ptr::null());
        (err_ext_r_fn())(ptr::null_mut(), ptr::null(), ptr::null());
        (warn_fn())(ptr::null(), ptr::null());
        (warn_ext_fn())(ptr::null_mut(), ptr::null(), ptr::null());
        (warn_r)(ptr::null_mut(), ptr::null(), ptr::null());

        let mut mut_u32 = 0u32;
        assert_eq!(getf(ptr::null_mut(), 256, &raw mut mut_u32), 0);
        assert_eq!(
            (get_field_def_fn())(ptr::null_mut(), 256, &raw mut mut_u32),
            0
        );

        // ClientOpen missing write_proc / read_proc / fail_map
        {
            // SAFETY: Test map callback fails by returning `0`.
            unsafe extern "C" fn local_fail_map(
                _h: ThandleT,
                _b: *mut *mut c_void,
                _s: *mut ToffT,
            ) -> c_int {
                0
            }
            let mut mem_no_rw = MemStreamState::default();
            let w_no_write = TIFFClientOpen(
                c"no_w".as_ptr(),
                c"w".as_ptr(),
                (&raw mut mem_no_rw).cast(),
                None,
                None,
                Some(mem_seek_cb),
                Some(mem_close_cb),
                Some(mem_size_cb),
                None,
                None,
            );
            assert!(w_no_write.is_null());

            mem_no_rw.buf = vec![0x49, 0x49, 42, 0, 8, 0, 0, 0];
            let r_no_read = TIFFClientOpen(
                c"no_r".as_ptr(),
                c"r".as_ptr(),
                (&raw mut mem_no_rw).cast(),
                None,
                None,
                Some(mem_seek_cb),
                Some(mem_close_cb),
                Some(mem_size_cb),
                Some(local_fail_map),
                None,
            );
            assert!(r_no_read.is_null());
        }

        // Custom NoType field merge, ColorMap/Rational invalid set, JPEGTables/AsShotNeutral passcount, tile_size overflow
        let (ovpath, ovcpath) = temp_tif("fields_and_tile_overflow");
        let ovt = TIFFOpen(ovcpath.as_ptr(), c"w".as_ptr());
        let any_field = tiff::abi_types::TiffFieldInfo {
            field_tag: 65031,
            field_readcount: 1,
            field_writecount: 1,
            field_type: tiff::abi_types::TiffDataTypeRaw(0),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: c"AnyCustomTag".as_ptr(),
        };
        assert_eq!(TIFFMergeFieldInfo(ovt, &raw const any_field, 1), 0);
        assert_eq!(
            setf(
                ovt,
                320,
                ptr::null::<u16>(),
                ptr::null::<u16>(),
                ptr::null::<u16>()
            ),
            0
        );
        assert_eq!(setf(ovt, 282, f64::NAN), 0);
        let jp = [0xFFu8, 0xD8, 0xFF, 0xD9];
        assert_eq!(setf(ovt, 347, 4u32, jp.as_ptr()), 1);
        let mut jp_cnt = 0u64;
        let mut jp_ptr: *const u8 = ptr::null();
        assert_eq!(getf(ovt, 347, &raw mut jp_cnt, &raw mut jp_ptr), 1);
        let asn = [1.0f32, 1.0, 1.0];
        let _ = setf(ovt, 50728, 3u32, asn.as_ptr());
        let mut asn_cnt = 0u64;
        let mut asn_ptr: *const f32 = ptr::null();
        let _ = getf(ovt, 50728, &raw mut asn_cnt, &raw mut asn_ptr);

        let ascii_pc_fields = [
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65032,
                field_readcount: -1,
                field_writecount: -1,
                field_type: tiff::abi_types::TiffDataTypeRaw(2),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"AsciiPc16".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65033,
                field_readcount: -3,
                field_writecount: -3,
                field_type: tiff::abi_types::TiffDataTypeRaw(2),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"AsciiPc32".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(ovt, ascii_pc_fields.as_ptr(), 2), 0);
        let _ = setf(ovt, 65032, 3u32, c"hi".as_ptr());
        let _ = setf(ovt, 65033, 3u32, c"yo".as_ptr());
        let mut a_cnt = 0u64;
        let mut a_ptr: *const c_char = ptr::null();
        let _ = getf(ovt, 65032, &raw mut a_cnt, &raw mut a_ptr);
        let _ = getf(
            ovt,
            65032,
            ptr::null_mut::<u16>(),
            ptr::null_mut::<*const c_char>(),
        );
        let _ = getf(ovt, 65033, &raw mut a_cnt, &raw mut a_ptr);

        setf(ovt, 256, 0x4000_0000u32);
        setf(ovt, 257, 0x4000_0000u32);
        setf(ovt, 258, 64u32);
        setf(ovt, 277, 4u32);
        setf(ovt, 322, 0x4000_0000u32);
        setf(ovt, 323, 0x4000_0000u32);
        assert_eq!(TIFFReadEncodedTile(ovt, 0, nb_ptr, -1), -1);
        assert_eq!(TIFFReadTile(ovt, nb_ptr, 0, 0, 0, 0), -1);
        assert_eq!(TIFFWriteTile(ovt, nb_ptr, 0, 0, 0, 0), -1);
        TIFFCleanup(ovt);
        let _ = std::fs::remove_file(ovpath);

        // Patched classic LE TIFF IFD to cover RGBA header invalid enum error paths
        let mut base_mem = MemStreamState::default();
        let bw = TIFFClientOpen(
            c"rgba_patch_w".as_ptr(),
            c"w".as_ptr(),
            (&raw mut base_mem).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        setf(bw, 256, 2u32);
        setf(bw, 257, 2u32);
        setf(bw, 258, 8u32);
        setf(bw, 277, 1u32);
        setf(bw, 262, 1u32);
        setf(bw, 284, 1u32);
        setf(bw, 339, 1u32);
        setf(bw, 266, 1u32);
        setf(bw, 278, 2u32);
        assert_eq!(TIFFWriteEncodedStrip(bw, 0, nb_ptr, 4), 4);
        TIFFClose(bw);

        for (tag_id, bad_v) in [(284u16, 9u16), (339, 9), (266, 9)] {
            let mut patched = base_mem.buf.clone();
            if patched.len() >= 10 {
                let ifd_off = u32::from_le_bytes(patched[4..8].try_into().unwrap()) as usize;
                if ifd_off + 2 <= patched.len() {
                    let n_ent =
                        u16::from_le_bytes(patched[ifd_off..ifd_off + 2].try_into().unwrap())
                            as usize;
                    for i in 0..n_ent {
                        let eo = ifd_off + 2 + i * 12;
                        if eo + 12 <= patched.len() {
                            let t = u16::from_le_bytes(patched[eo..eo + 2].try_into().unwrap());
                            if t == tag_id {
                                patched[eo + 8..eo + 10].copy_from_slice(&bad_v.to_le_bytes());
                            }
                        }
                    }
                }
            }
            let mut pm = MemStreamState {
                buf: patched,
                ..MemStreamState::default()
            };
            let pr = TIFFClientOpen(
                c"rgba_patch_r".as_ptr(),
                c"r".as_ptr(),
                (&raw mut pm).cast(),
                Some(mem_read_cb),
                Some(mem_write_cb),
                Some(mem_seek_cb),
                Some(mem_close_cb),
                Some(mem_size_cb),
                None,
                None,
            );
            if !pr.is_null() {
                let _ = TIFFRGBAImageOK(pr, emsg.as_mut_ptr());
                TIFFClose(pr);
            }
        }

        // Fields/Directory/Raster final targeted edge hits (301/320 post-write errors, bps=5 ColorMap, GPS getf, Interop IFD, strip_size overflow)
        let (f2path, f2cpath) = temp_tif("final_edge_hits");
        let f2t = TIFFOpen(f2cpath.as_ptr(), c"w".as_ptr());
        let mut out_tf_unset: *const u16 = ptr::null();
        assert_eq!(getf(f2t, 301, &raw mut out_tf_unset), 0);
        let _ = getf(
            f2t,
            320,
            &raw mut out_tf_unset,
            &raw mut out_tf_unset,
            &raw mut out_tf_unset,
        );
        let _ = _TIFFRewriteField(f2t, 65500, tiff::abi_types::TiffDataTypeRaw(99), 1, nb_ptr);
        let template_fallback_fields = [
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65034,
                field_readcount: 99,
                field_writecount: 99,
                field_type: tiff::abi_types::TiffDataTypeRaw(18),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CustomIfd8".as_ptr(),
            },
            tiff::abi_types::TiffFieldInfo {
                field_tag: 65035,
                field_readcount: 99,
                field_writecount: 99,
                field_type: tiff::abi_types::TiffDataTypeRaw(17),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CustomSLong8".as_ptr(),
            },
        ];
        assert_eq!(
            TIFFMergeFieldInfo(f2t, template_fallback_fields.as_ptr(), 2),
            0
        );
        let wp_nan = [f32::NAN, 0.3f32];
        let _ = setf(f2t, 318, wp_nan.as_ptr());
        let cm_nan = [f32::NAN; 9];
        let _ = setf(f2t, 50721, 9u32, cm_nan.as_ptr());
        setf(f2t, 256, 2u32);
        setf(f2t, 257, 2u32);
        setf(f2t, 258, 4u32);
        setf(f2t, 277, 1u32);
        setf(f2t, 262, 3u32);
        let cm4 = [1u16; 16];
        assert_eq!(setf(f2t, 320, cm4.as_ptr(), cm4.as_ptr(), cm4.as_ptr()), 1);
        setf(f2t, 258, 5u32);
        let (mut r5, mut g5, mut b5): (*const u16, *const u16, *const u16) =
            (ptr::null(), ptr::null(), ptr::null());
        assert_eq!(getf(f2t, 320, &raw mut r5, &raw mut g5, &raw mut b5), 0);

        setf(f2t, 258, 8u32);
        setf(f2t, 262, 1u32);
        setf(f2t, 278, 2u32);
        assert_eq!(TIFFWriteEncodedStrip(f2t, 0, nb_ptr, 4), 4);
        let tf_post = [1u16; 256];
        let _ = setf(f2t, 301, tf_post.as_ptr());
        let _ = setf(
            f2t,
            320,
            tf_post.as_ptr(),
            tf_post.as_ptr(),
            tf_post.as_ptr(),
        );
        TIFFClose(f2t);

        let f2r = TIFFOpen(f2cpath.as_ptr(), c"r".as_ptr());
        let _ = setf(f2r, 301, tf_post.as_ptr());
        let _ = setf(
            f2r,
            320,
            tf_post.as_ptr(),
            tf_post.as_ptr(),
            tf_post.as_ptr(),
        );
        let interop_arr = TestFieldArray {
            ty: 3,
            allocated_size: 0,
            count: 0,
            fields: ptr::null(),
        };
        let _ = TIFFReadCustomDirectory(f2r, 8, (&raw const interop_arr).cast());
        TIFFClose(f2r);
        let _ = std::fs::remove_file(f2path);

        // strip_size overflow + GPS GetField lookup inside GPS domain
        let (sopath, socpath) = temp_tif("strip_overflow_and_gps_getf");
        let sot = TIFFOpen(socpath.as_ptr(), c"w".as_ptr());
        setf(sot, 256, 0x4000_0000u32);
        setf(sot, 257, 0x4000_0000u32);
        setf(sot, 258, 64u32);
        setf(sot, 277, 4u32);
        setf(sot, 278, 0x4000_0000u32);
        assert_eq!(TIFFReadEncodedStrip(sot, 0, nb_ptr, -1), -1);
        TIFFCleanup(sot);
        let _ = std::fs::remove_file(sopath);

        // Diagnostic re-entrant fallback, custom codec null name/init=0/read-only,
        // directory/field error branches, raster scanline & OOM guards, RGBA & YCbCr edges
        let eopts = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetErrorHandlerExtR(eopts, Some(local_err_r_continue), ptr::null_mut());
        assert!(
            TIFFOpenExt(
                c"/nonexistent_libtiff_cabi_path_999.tif".as_ptr(),
                c"r".as_ptr(),
                eopts
            )
            .is_null()
        );
        TIFFOpenOptionsFree(eopts);

        let null_name_codec = TIFFRegisterCODEC(65012, ptr::null(), Some(local_codec_fail));
        assert!(!null_name_codec.is_null());
        let (cpath, ccpath) = temp_tif("codec_and_field_edges");
        let ct = TIFFOpen(ccpath.as_ptr(), c"w".as_ptr());
        assert_eq!(TIFFSetCompressionScheme(ct, 65010), 1);
        assert_eq!(TIFFSetCompressionScheme(ct, 65012), 0);
        TIFFUnRegisterCODEC(null_name_codec);
        let close_codec = TIFFRegisterCODEC(
            65013,
            c"CloseFail".as_ptr(),
            Some(local_codec_close_and_fail),
        );
        assert!(!close_codec.is_null());
        let (c2p, c2cp) = temp_tif("codec_close_fail");
        let ct2 = TIFFOpen(c2cp.as_ptr(), c"w".as_ptr());
        assert_eq!(TIFFSetCompressionScheme(ct2, 65013), 0);
        TIFFUnRegisterCODEC(close_codec);
        let _ = std::fs::remove_file(c2p);
        setf(ct, 256, 2u32);
        setf(ct, 257, 2u32);
        setf(ct, 258, 8u32);
        setf(ct, 259, 1u32);
        setf(ct, 277, 1u32);
        setf(ct, 262, 1u32);
        setf(ct, 278, 2u32);
        let px = [1u8; 4];
        assert_eq!(
            TIFFWriteEncodedStrip(ct, 0, px.as_ptr().cast_mut().cast(), 4),
            4
        );
        TIFFClose(ct);

        let cr = TIFFOpen(ccpath.as_ptr(), c"r".as_ptr());
        assert_eq!(TIFFSetCompressionScheme(cr, 1), 1);
        assert_eq!(setf(cr, 333, 4i32, c"Cyan".as_ptr()), 0);
        assert_eq!(TIFFCreateDirectory(cr), -1);
        tiff::TIFFFreeDirectory(cr);
        assert_eq!(TIFFReadEXIFDirectory(ptr::null_mut(), 16), 0);
        assert_eq!(TIFFReadCustomDirectory(ptr::null_mut(), 16, ptr::null()), 0);
        TIFFClose(cr);

        let cw = TIFFOpen(ccpath.as_ptr(), c"w".as_ptr());
        // SAFETY: Casts `TIFFGetFieldDefaulted` variadic trampoline to C varargs signature.
        let getfd: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute(tiff::TIFFGetFieldDefaulted as *const ());
        let mut desc_ptr: *const c_char = ptr::null();
        assert_eq!(getfd(cw, 270, &raw mut desc_ptr), 0);
        assert_eq!(setf(cw, 333, 4i32, c"Cyan".as_ptr()), 1);
        assert_eq!(getf(cw, 333, ptr::null_mut::<*const c_char>()), 1);
        let nan_val = f64::NAN;
        assert_eq!(
            tiff::_TIFFRewriteField(
                cw,
                282,
                tiff::abi_types::TiffDataTypeRaw(5),
                1,
                (&raw const nan_val).cast_mut().cast(),
            ),
            0
        );
        assert_eq!(TIFFCreateGPSDirectory(cw), 0);
        assert_eq!(TIFFWriteCustomDirectory(cw, ptr::null_mut()), 0);
        assert_eq!(setf(cw, 1, c"N".as_ptr()), 1);
        assert_eq!(TIFFWriteCustomDirectory(cw, ptr::null_mut()), 1);
        TIFFCleanup(cw);
        let _ = std::fs::remove_file(cpath);

        let (rpath, rcpath) = temp_tif("raster_and_rgba_edges");
        let r_opts = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(r_opts, 64);
        let rt = TIFFOpenExt(rcpath.as_ptr(), c"w".as_ptr(), r_opts);
        let mut sl_buf = [0u8; 4];
        assert_eq!(TIFFReadScanline(rt, sl_buf.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(TIFFWriteScanline(rt, sl_buf.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(tiff::TIFFReadBufferSetup(rt, ptr::null_mut(), 128), 0);
        TIFFOpenOptionsFree(r_opts);

        let mut emsg = [0i8; 1024];
        assert_eq!(setf(rt, 256, 2u32), 1);
        assert_eq!(setf(rt, 257, 2u32), 1);
        assert_eq!(setf(rt, 258, 8u32), 1);
        assert_eq!(setf(rt, 277, 3u32), 1);
        let _ = setf(rt, 262, 999u32);
        let _ = tiff::TIFFRGBAImageOK(rt, emsg.as_mut_ptr());
        assert_eq!(setf(rt, 262, 6u32), 1);
        let luma = [0.299f32, 0.587, 0.114];
        let ref_bw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
        assert_eq!(setf(rt, 529, luma.as_ptr()), 1);
        assert_eq!(setf(rt, 532, ref_bw.as_ptr()), 1);
        let _ = tiff::TIFFRGBAImageOK(rt, emsg.as_mut_ptr());
        let _ = setf(rt, 530, 9u32, 9u32);
        let _ = tiff::TIFFRGBAImageOK(rt, emsg.as_mut_ptr());
        let _ = setf(rt, 530, 1u32, 1u32);
        let _ = setf(rt, 531, 99u32);
        let _ = tiff::TIFFRGBAImageOK(rt, emsg.as_mut_ptr());

        let (tpath, tcpath) = temp_tif("rgba_tile_overflow");
        let tt = TIFFOpen(tcpath.as_ptr(), c"w".as_ptr());
        setf(tt, 256, 2u32);
        setf(tt, 257, 2u32);
        setf(tt, 258, 8u32);
        setf(tt, 277, 1u32);
        setf(tt, 262, 1u32);
        setf(tt, 322, 0xFFFF_FFF0u32);
        setf(tt, 323, 0x2000_0010u32);
        let mut dummy_px = 0u32;
        assert_eq!(tiff::TIFFReadRGBATileExt(tt, 0, 0, &raw mut dummy_px, 0), 0);
        // `0xFFFF_FFF0 * 0x2000_0000 * 4 <= isize::MAX`, so `rgba_dst_len` passes and
        // `try_alloc_zeroed` hits OOM cleanly inside `read_decoded_tile`.
        setf(tt, 323, 0x2000_0000u32);
        assert_eq!(tiff::TIFFReadRGBATileExt(tt, 0, 0, &raw mut dummy_px, 1), 0);

        // Fresh MINISBLACK TIFF with 512 TB strip (< isize::MAX) triggers `alloc_zeroed_temp` OOM cleanly
        let (bspath, bscpath) = temp_tif("big_strip_oom");
        let bst = TIFFOpen(bscpath.as_ptr(), c"w".as_ptr());
        setf(bst, 256, 0x0100_0000u32);
        setf(bst, 257, 0x0010_0000u32);
        setf(bst, 258, 64u32);
        setf(bst, 277, 4u32);
        setf(bst, 262, 1u32);
        setf(bst, 278, 0x0010_0000u32);
        assert_eq!(
            TIFFReadEncodedStrip(bst, 0, sl_buf.as_mut_ptr().cast(), 4),
            -1
        );
        // 8-bit 1-sample variant (`<= isize::MAX` RGBA slice) triggers `try_alloc_zeroed` OOM in `read_decoded_strip`
        setf(bst, 258, 8u32);
        setf(bst, 277, 1u32);
        assert_eq!(tiff::TIFFReadRGBAStripExt(bst, 0, &raw mut dummy_px, 1), 0);
        // 16-bit 4-sample 0x4000_0000^2 makes RGBA slice pass (`2^62 <= isize::MAX`) while `strip_size()` overflows `isize::MAX`
        let es16 = [1u16];
        setf(bst, 256, 0x4000_0000u32);
        setf(bst, 257, 0x4000_0000u32);
        setf(bst, 258, 16u32);
        setf(bst, 277, 4u32);
        setf(bst, 262, 2u32);
        setf(bst, 338, 1u32, es16.as_ptr());
        setf(bst, 278, 0x4000_0000u32);
        assert_eq!(tiff::TIFFReadRGBAStripExt(bst, 0, &raw mut dummy_px, 1), 0);
        TIFFCleanup(bst);
        let _ = std::fs::remove_file(bspath);

        // 16-bit 4-sample 0x4000_0000^2 tile makes `rgba_dst_len` pass while `tile_size()` overflows `isize::MAX`
        let (gtpath, gtcpath) = temp_tif("big_tile_overflow");
        let gtt = TIFFOpen(gtcpath.as_ptr(), c"w".as_ptr());
        setf(gtt, 256, 4u32);
        setf(gtt, 257, 4u32);
        setf(gtt, 258, 16u32);
        setf(gtt, 277, 4u32);
        setf(gtt, 262, 2u32);
        setf(gtt, 338, 1u32, es16.as_ptr());
        setf(gtt, 322, 0x4000_0000u32);
        setf(gtt, 323, 0x4000_0000u32);
        assert_eq!(
            tiff::TIFFReadRGBATileExt(gtt, 0, 0, &raw mut dummy_px, 1),
            0
        );
        TIFFCleanup(gtt);
        let _ = std::fs::remove_file(gtpath);

        // Cross-type tag conversions (`tag_value_to_*`) via custom field re-typing & `INKNAMES` `[0]`
        let (x_path, x_cpath) = temp_tif("cross_tag_value_conv");
        let xt = TIFFOpen(x_cpath.as_ptr(), c"w".as_ptr());
        let empty_ink = [0u8; 1];
        assert_eq!(setf(xt, 333, 1i32, empty_ink.as_ptr()), 1);
        let mut ink_out: *const c_char = ptr::null();
        assert_eq!(getf(xt, 333, &raw mut ink_out), 1);

        let make_fi = |tag: u32, dt: u32, name: *const c_char| tiff::abi_types::TiffFieldInfo {
            field_tag: tag,
            field_readcount: 1,
            field_writecount: 1,
            field_type: tiff::abi_types::TiffDataTypeRaw(dt),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: name,
        };
        let x_init = [
            make_fi(65060, 3, c"ConvShort".as_ptr()),
            make_fi(65061, 1, c"ConvByte".as_ptr()),
            make_fi(65062, 12, c"ConvDouble".as_ptr()),
            make_fi(65063, 4, c"ConvLong".as_ptr()),
            make_fi(65064, 16, c"ConvLong8".as_ptr()),
            make_fi(65065, 6, c"ConvSByte".as_ptr()),
            make_fi(65066, 8, c"ConvSShort".as_ptr()),
            make_fi(65067, 9, c"ConvSLong".as_ptr()),
            make_fi(65068, 17, c"ConvSLong8".as_ptr()),
            make_fi(65069, 11, c"ConvFloat".as_ptr()),
        ];
        assert_eq!(TIFFMergeFieldInfo(xt, x_init.as_ptr(), 10), 0);
        setf(xt, 65060, 0x0105u32);
        setf(xt, 65061, 7u32);
        setf(xt, 65062, 2.5f64);
        setf(xt, 65063, 0x0109u32);
        setf(xt, 65064, 99u64);
        setf(xt, 65065, -2i32);
        setf(xt, 65066, -3i32);
        setf(xt, 65067, -4i32);
        setf(xt, 65068, -5i64);
        setf(xt, 65069, 3.5f64);

        // Re-register and `_TIFFRewriteField` cross-type values so `TIFFGetField` exercises `tag_value_to_*`
        let retype = [
            make_fi(65060, 1, c"ConvShort".as_ptr()),   // Short -> Byte
            make_fi(65063, 1, c"ConvLong".as_ptr()),    // Long -> Byte
            make_fi(65065, 1, c"ConvSByte".as_ptr()),   // SByte -> Byte
            make_fi(65061, 3, c"ConvByte".as_ptr()),    // Byte -> Short
            make_fi(65066, 3, c"ConvSShort".as_ptr()),  // SShort -> Short
            make_fi(65062, 11, c"ConvDouble".as_ptr()), // Double -> Float
            make_fi(65064, 4, c"ConvLong8".as_ptr()),   // Long8 -> Long
            make_fi(65067, 4, c"ConvSLong".as_ptr()),   // SLong -> Long
            make_fi(65068, 16, c"ConvSLong8".as_ptr()), // SLong8 -> Long8
            make_fi(65069, 12, c"ConvFloat".as_ptr()),  // Float -> Double
        ];
        assert_eq!(TIFFMergeFieldInfo(xt, retype.as_ptr(), 10), 0);
        let mut scratch = [0u64; 2];
        for tag in 65060u32..=65069 {
            let _ = getf(xt, tag, scratch.as_mut_ptr());
        }

        // Direct `_TIFFRewriteField` cross-type storage on fresh custom tags registered with target C type
        let rw_s = [0x0105u16];
        let rw_l = [0x0109u32];
        let rw_b = [7u8];
        let rw_sb = [-2i8];
        let rw_ss = [-3i16];
        let rw_sl = [-4i32];
        let rw_l8 = [99u64];
        let rw_sl8 = [-5i64];
        let rw_f = [3.5f32];
        let rw_d = [2.5f64];
        let rw_pairs: [(u16, u32, *mut c_void); 19] = [
            (65061, 3, rw_s.as_ptr().cast_mut().cast()),
            (65061, 4, rw_l.as_ptr().cast_mut().cast()),
            (65061, 6, rw_sb.as_ptr().cast_mut().cast()),
            (65060, 1, rw_b.as_ptr().cast_mut().cast()),
            (65060, 4, rw_l.as_ptr().cast_mut().cast()),
            (65060, 8, rw_ss.as_ptr().cast_mut().cast()),
            (65063, 1, rw_b.as_ptr().cast_mut().cast()),
            (65063, 3, rw_s.as_ptr().cast_mut().cast()),
            (65063, 16, rw_l8.as_ptr().cast_mut().cast()),
            (65069, 12, rw_d.as_ptr().cast_mut().cast()),
            (65069, 3, rw_s.as_ptr().cast_mut().cast()),
            (65062, 11, rw_f.as_ptr().cast_mut().cast()),
            (65065, 1, rw_b.as_ptr().cast_mut().cast()),
            (65066, 3, rw_s.as_ptr().cast_mut().cast()),
            (65067, 4, rw_l.as_ptr().cast_mut().cast()),
            (65067, 3, rw_s.as_ptr().cast_mut().cast()),
            (65067, 8, rw_ss.as_ptr().cast_mut().cast()),
            (65068, 16, rw_l8.as_ptr().cast_mut().cast()),
            (65068, 9, rw_sl.as_ptr().cast_mut().cast()),
        ];
        for (tag, dt, ptr_val) in rw_pairs {
            let _ =
                tiff::_TIFFRewriteField(xt, tag, tiff::abi_types::TiffDataTypeRaw(dt), 1, ptr_val);
            let _ = getf(xt, u32::from(tag), scratch.as_mut_ptr());
        }
        let _ = rw_sl8;
        TIFFCleanup(xt);
        let _ = std::fs::remove_file(x_path);

        setf(rt, 256, u32::MAX);
        setf(rt, 258, 64u32);
        setf(rt, 277, 65535u32);
        assert_eq!(TIFFReadScanline(rt, sl_buf.as_mut_ptr().cast(), 0, 0), -1);

        TIFFCleanup(tt);
        TIFFCleanup(rt);
        let _ = std::fs::remove_file(tpath);
        let _ = std::fs::remove_file(rpath);
    }

    TIFFSetErrorHandler(prev_e);
    TIFFSetErrorHandlerExt(prev_ee);
    TIFFSetWarningHandler(prev_w);
    TIFFSetWarningHandlerExt(prev_we);
}

// SAFETY: Test size callback returns `0` to exercise `SEEK_END` fallback for custom streams.
unsafe extern "C" fn zero_size_cb(_fd: ThandleT) -> ToffT {
    0
}

// SAFETY: Test size callback returns stale `8` to simulate ImageMagick Blob size lag.
unsafe extern "C" fn stale_eight_size_cb(_fd: ThandleT) -> ToffT {
    8
}

#[test]
fn ld_preload_conformance_regressions() {
    let _g = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let (p_path, c_path) = temp_tif("conformance_reg");
    let (pw_path, cw_path) = temp_tif("conformance_reg_w");

    // 1. Dynamic ImageLength growth when TIFFWriteScanline is called before setting ImageLength,
    //    plus TIFFSetSubDirectory(tif, 0) behavior on both writable and read-only handles.
    // SAFETY: Valid C ABI pointers and stack buffers for short-lived test TIFF handles.
    unsafe {
        let wt = TIFFOpen(c_path.as_ptr(), c"w".as_ptr());
        assert!(!wt.is_null());
        setf(wt, 256, 4u32); // ImageWidth (intentionally omit ImageLength)
        setf(wt, 258, 8u32); // BitsPerSample
        setf(wt, 277, 1u32); // SamplesPerPixel
        setf(wt, 262, 1u32); // Photometric MinIsBlack
        setf(wt, 278, 2u32); // RowsPerStrip = 2 (spans 3 strips for 5 rows)
        for r in 0u8..5 {
            let mut row = [r * 10 + 1, r * 10 + 2, r * 10 + 3, r * 10 + 4];
            assert_eq!(
                TIFFWriteScanline(wt, row.as_mut_ptr().cast(), u32::from(r), 0),
                1
            );
        }
        let mut out_len = 0u32;
        assert_eq!(getf(wt, 257, &raw mut out_len), 1);
        assert_eq!(out_len, 5);
        assert_eq!(TIFFSetSubDirectory(wt, 0), 0);
        TIFFCleanup(wt);

        // Also exercise single-strip auto-grow exceeding initial 64-row cap (`rows_per_strip` unset).
        let wl = TIFFOpen(cw_path.as_ptr(), c"w".as_ptr());
        assert!(!wl.is_null());
        setf(wl, 256, 2u32);
        setf(wl, 258, 8u32);
        setf(wl, 277, 1u32);
        setf(wl, 262, 1u32);
        for r in 0u32..70 {
            let mut row = [r as u8, (r + 1) as u8];
            assert_eq!(TIFFWriteScanline(wl, row.as_mut_ptr().cast(), r, 0), 1);
        }
        assert_eq!(getf(wl, 257, &raw mut out_len), 1);
        assert_eq!(out_len, 70);
        TIFFClose(wl);

        // Verify read-only TIFFSetSubDirectory(0) returns 1 and `CabiIo::len` handles 0-returning size_proc.
        let mut st = MemStreamState::default();
        let mt = TIFFClientOpen(
            c"mem0".as_ptr(),
            c"w".as_ptr(),
            (&raw mut st).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(zero_size_cb),
            None,
            None,
        );
        assert!(!mt.is_null());
        setf(mt, 256, 4u32);
        setf(mt, 257, 2u32);
        setf(mt, 258, 8u32);
        setf(mt, 277, 1u32);
        setf(mt, 262, 1u32);
        let mut r4 = [1u8, 2, 3, 4];
        assert_eq!(TIFFWriteScanline(mt, r4.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(mt, r4.as_mut_ptr().cast(), 1, 0), 1);
        TIFFClose(mt);
        assert!(!st.buf.is_empty());

        let mr = TIFFClientOpen(
            c"mem0_r".as_ptr(),
            c"r".as_ptr(),
            (&raw mut st).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(zero_size_cb),
            None,
            None,
        );
        assert!(!mr.is_null());
        assert_eq!(TIFFSetSubDirectory(mr, 0), 0);
        TIFFClose(mr);

        // Odd-length stream triggers 2-byte word alignment pad in `CabiIo::append_aligned`.
        let mut st_odd = MemStreamState {
            buf: vec![0xAA],
            pos: 1,
            ..MemStreamState::default()
        };
        let mt_odd = TIFFClientOpen(
            c"mem_odd".as_ptr(),
            c"w".as_ptr(),
            (&raw mut st_odd).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(zero_size_cb),
            None,
            None,
        );
        assert!(!mt_odd.is_null());
        setf(mt_odd, 256, 2u32);
        setf(mt_odd, 257, 1u32);
        setf(mt_odd, 258, 8u32);
        setf(mt_odd, 277, 1u32);
        setf(mt_odd, 262, 1u32);
        let mut r2 = [7u8, 8];
        assert_eq!(TIFFWriteScanline(mt_odd, r2.as_mut_ptr().cast(), 0, 0), 1);
        TIFFClose(mt_odd);

        // Also cover error paths in `CabiIo::append_aligned` (`fail_write`, `fail_seek`) on a direct `TIFFWriteEncodedStrip`.
        let mut st_pad_err = MemStreamState::default();
        let mt_perr = TIFFClientOpen(
            c"mem_perr".as_ptr(),
            c"w".as_ptr(),
            (&raw mut st_pad_err).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!mt_perr.is_null());
        setf(mt_perr, 256, 2u32);
        setf(mt_perr, 257, 1u32);
        setf(mt_perr, 258, 8u32);
        setf(mt_perr, 277, 1u32);
        setf(mt_perr, 262, 1u32);
        st_pad_err.buf.resize(9, 0);
        st_pad_err.fail_write = true;
        assert_eq!(
            TIFFWriteEncodedStrip(mt_perr, 0, r2.as_mut_ptr().cast(), 2),
            -1
        );
        st_pad_err.fail_seek = true;
        assert_eq!(
            TIFFWriteEncodedStrip(mt_perr, 0, r2.as_mut_ptr().cast(), 2),
            -1
        );
        st_pad_err.fail_write = false;
        st_pad_err.fail_seek = false;
        TIFFCleanup(mt_perr);

        // Partial bottom edge tile in TIFFReadRGBATileExt: pixels at bottom-left rows `(th-actual_h)..th`.
        let (pt_path, ct_path) = temp_tif("partial_rgba_tile");
        let wt_tile = TIFFOpen(ct_path.as_ptr(), c"w".as_ptr());
        assert!(!wt_tile.is_null());
        setf(wt_tile, 256, 20u32);
        setf(wt_tile, 257, 20u32);
        setf(wt_tile, 258, 8u32);
        setf(wt_tile, 277, 1u32);
        setf(wt_tile, 262, 1u32);
        setf(wt_tile, 322, 16u32);
        setf(wt_tile, 323, 16u32);
        let tile_px = [200u8; 256];
        for tidx in 0..4u32 {
            assert_eq!(
                TIFFWriteEncodedTile(wt_tile, tidx, tile_px.as_ptr().cast_mut().cast(), 256),
                256
            );
        }
        TIFFClose(wt_tile);

        let rt_tile = TIFFOpen(ct_path.as_ptr(), c"r".as_ptr());
        assert!(!rt_tile.is_null());
        let mut rgba = [0u32; 256];
        assert_eq!(
            TIFFReadRGBATileExt(rt_tile, 16, 16, rgba.as_mut_ptr(), 1),
            1
        );
        // Bottom-left corner: rows 0..12 padded 0, rows 12..16 populated for cols 0..4!
        assert_eq!(rgba[0], 0);
        assert_eq!(rgba[12 * 16] & 0xFF, 200);
        assert_eq!(rgba[15 * 16 + 3] & 0xFF, 200);
        assert_eq!(rgba[15 * 16 + 4], 0);
        TIFFClose(rt_tile);
        let _ = std::fs::remove_file(pt_path);

        // Stale client `size_proc` (ImageMagick Blob lag) + `TIFFCleanup` unmap-without-close parity.
        let mut st_lag = MemStreamState::default();
        let lag_w = TIFFClientOpen(
            c"mem_lag_w".as_ptr(),
            c"w".as_ptr(),
            (&raw mut st_lag).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(stale_eight_size_cb),
            None,
            None,
        );
        assert!(!lag_w.is_null());
        setf(lag_w, 256, 4u32);
        setf(lag_w, 257, 2u32);
        setf(lag_w, 258, 8u32);
        setf(lag_w, 277, 1u32);
        setf(lag_w, 262, 1u32);
        let mut lag_strip = [11u8, 22, 33, 44, 55, 66, 77, 88];
        assert_eq!(
            TIFFWriteEncodedStrip(lag_w, 0, lag_strip.as_mut_ptr().cast(), 8),
            8
        );
        TIFFClose(lag_w);
        assert!(st_lag.closed);
        assert!(st_lag.buf.len() > 16);

        st_lag.closed = false;
        st_lag.pos = 0;
        let lag_r = TIFFClientOpen(
            c"mem_lag_r".as_ptr(),
            c"r".as_ptr(),
            (&raw mut st_lag).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(stale_eight_size_cb),
            Some(mem_map_cb),
            Some(mem_unmap_cb),
        );
        assert!(!lag_r.is_null());
        assert!(st_lag.mapped);
        let mut lag_out = [0u8; 8];
        assert_eq!(
            TIFFReadEncodedStrip(lag_r, 0, lag_out.as_mut_ptr().cast(), 8),
            8
        );
        assert_eq!(lag_out, lag_strip);
        TIFFCleanup(lag_r);
        assert!(st_lag.unmapped);
        assert!(!st_lag.closed);
    }
    let _ = std::fs::remove_file(p_path);
    let _ = std::fs::remove_file(pw_path);
}

#[test]
#[allow(clippy::items_after_statements)]
fn wave3b_remediation_coverage_and_edge_cases() {
    let _guard = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let getdf = get_field_def_fn();

    // 1. Apache-2.0 version banner & per-codec TIFFGetMaxCompressionRatio.
    // SAFETY: `TIFFGetVersion` returns a static NUL-terminated string.
    let ver = unsafe { CStr::from_ptr(TIFFGetVersion()) }
        .to_str()
        .unwrap();
    assert_eq!(
        ver,
        "LIBTIFF, Version 4.7.2\nlibtiff-rs-experimental (Apache-2.0)"
    );

    let (p_ratio, c_ratio) = temp_tif("w3b_ratios");
    // SAFETY: Valid C pointers and variadic calls throughout test scope.
    unsafe {
        let wt = TIFFOpen(c_ratio.as_ptr(), c"w".as_ptr());
        assert!(!wt.is_null());
        let expected = [
            (1u32, 1u64),
            (2, 250),
            (3, 250),
            (32771, 250),
            (4, 0),
            (5, 1400),
            (6, 0),
            (7, 256),
            (8, 1032),
            (32946, 1032),
            (32773, 64),
            (32909, 4128),
            (34925, 7000),
            (50001, 78146),
            (50000, 0),
        ];
        for (scheme, ratio) in expected {
            assert_eq!(setf(wt, 259, scheme), 1, "scheme={scheme}");
            assert_eq!(TIFFGetMaxCompressionRatio(wt), ratio, "scheme={scheme}");
        }
        TIFFCleanup(wt);
    }
    let _ = std::fs::remove_file(p_ratio);

    // 2. Mode flags 'L', 'B', 'H', 'O', read-only mmap auto-open, TIFFCleanup flush, and required procs.
    let mut mem_cleanup = MemStreamState::default();
    // SAFETY: Valid client stream callbacks & C strings.
    unsafe {
        // Missing writeproc/closeproc/sizeproc must be rejected cleanly.
        let mut warn_hits = 0usize;
        unsafe extern "C" fn count_warn_r(
            _tif: *mut Tiff,
            user: *mut c_void,
            _mod: *const c_char,
            _fmt: *const c_char,
            _ap: TiffVaList,
        ) -> c_int {
            if !user.is_null() {
                // SAFETY: `user` points to stack `usize`.
                unsafe { *user.cast::<usize>() += 1 };
            }
            1
        }
        let opts = TIFFOpenOptionsAlloc();
        assert!(!opts.is_null());
        TIFFOpenOptionsSetErrorHandlerExtR(opts, Some(count_warn_r), (&raw mut warn_hits).cast());
        TIFFOpenOptionsSetWarningHandlerExtR(opts, Some(count_warn_r), (&raw mut warn_hits).cast());
        TIFFOpenOptionsSetWarnAboutUnknownTags(opts, 1);

        assert!(
            TIFFClientOpenExt(
                c"missing_w".as_ptr(),
                c"w".as_ptr(),
                ptr::null_mut(),
                Some(mem_read_cb),
                None,
                Some(mem_seek_cb),
                Some(mem_close_cb),
                Some(mem_size_cb),
                None,
                None,
                opts,
            )
            .is_null()
        );
        assert!(
            TIFFClientOpenExt(
                c"missing_c".as_ptr(),
                c"w".as_ptr(),
                ptr::null_mut(),
                Some(mem_read_cb),
                Some(mem_write_cb),
                Some(mem_seek_cb),
                None,
                Some(mem_size_cb),
                None,
                None,
                opts,
            )
            .is_null()
        );
        assert!(
            TIFFClientOpenExt(
                c"missing_sz".as_ptr(),
                c"r".as_ptr(),
                ptr::null_mut(),
                Some(mem_read_cb),
                Some(mem_write_cb),
                Some(mem_seek_cb),
                Some(mem_close_cb),
                None,
                None,
                None,
                opts,
            )
            .is_null()
        );
        assert!(warn_hits >= 3);

        // TIFFCleanup flushes writable stream WITHOUT calling closeproc.
        let cw = TIFFClientOpen(
            c"cleanup_flush".as_ptr(),
            c"w".as_ptr(),
            (&raw mut mem_cleanup).cast(),
            Some(mem_read_cb),
            Some(mem_write_cb),
            Some(mem_seek_cb),
            Some(mem_close_cb),
            Some(mem_size_cb),
            None,
            None,
        );
        assert!(!cw.is_null());
        setf(cw, 256, 2u32);
        setf(cw, 257, 2u32);
        setf(cw, 258, 8u32);
        setf(cw, 277, 1u32);
        setf(cw, 262, 1u32);
        let mut r2 = [11u8, 22];
        assert_eq!(TIFFWriteScanline(cw, r2.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(cw, r2.as_mut_ptr().cast(), 1, 0), 1);
        TIFFCleanup(cw);
        assert!(!mem_cleanup.closed);
        assert!(mem_cleanup.buf.len() > 16);

        // 'L' / 'B' / 'H' / 'O' flags on disk.
        let (p_lsb, c_lsb) = temp_tif("w3b_fill_lsb");
        let w_lsb = TIFFOpen(c_lsb.as_ptr(), c"wL".as_ptr());
        assert!(!w_lsb.is_null());
        assert_eq!(TIFFIsMSB2LSB(w_lsb), 0);
        setf(w_lsb, 256, 2u32);
        setf(w_lsb, 257, 2u32);
        setf(w_lsb, 258, 8u32);
        setf(w_lsb, 277, 1u32);
        setf(w_lsb, 262, 1u32);
        setf(w_lsb, 266, 1u32); // FillOrder = MSB2LSB on IFD
        assert_eq!(TIFFIsMSB2LSB(w_lsb), 0); // TIFFIsMSB2LSB queries host fill order ('L' -> 0)
        assert_eq!(TIFFWriteScanline(w_lsb, r2.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(w_lsb, r2.as_mut_ptr().cast(), 1, 0), 1);
        TIFFClose(w_lsb);

        let r_lsb = TIFFOpen(c_lsb.as_ptr(), c"rLO".as_ptr());
        assert!(!r_lsb.is_null());
        assert_eq!(TIFFIsMSB2LSB(r_lsb), 0); // 'L' overrides tag on open
        let mut out_row = [0u8; 2];
        assert_eq!(
            TIFFReadScanline(r_lsb, out_row.as_mut_ptr().cast(), 0, 0),
            1
        );
        assert_eq!(out_row, r2);
        TIFFClose(r_lsb);

        let r_msb = TIFFOpen(c_lsb.as_ptr(), c"rBH".as_ptr());
        assert!(!r_msb.is_null());
        assert_eq!(TIFFIsMSB2LSB(r_msb), 1);
        TIFFClose(r_msb);

        // Inject unknown tag 0x9876 on disk & verify warn_about_unknown_tags triggers warning!
        let mut raw_bytes = std::fs::read(&p_lsb).unwrap();
        let ifd0_off = u32::from_le_bytes(raw_bytes[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(raw_bytes[ifd0_off..ifd0_off + 2].try_into().unwrap());
        let last_tag_off = ifd0_off + 2 + (usize::from(count) - 1) * 12;
        // Clone IFD to EOF adding unknown tag 0x9876 in sorted order at the end.
        let new_ifd_off = raw_bytes.len();
        let new_count = count + 1;
        raw_bytes.extend_from_slice(&new_count.to_le_bytes());
        let existing = raw_bytes[ifd0_off + 2..last_tag_off + 12].to_vec();
        raw_bytes.extend_from_slice(&existing);
        raw_bytes.extend_from_slice(&0x9876u16.to_le_bytes()); // tag
        raw_bytes.extend_from_slice(&4u16.to_le_bytes()); // LONG
        raw_bytes.extend_from_slice(&1u32.to_le_bytes()); // count
        raw_bytes.extend_from_slice(&42u32.to_le_bytes()); // value
        raw_bytes.extend_from_slice(&0u32.to_le_bytes()); // next_ifd
        raw_bytes[4..8].copy_from_slice(&(new_ifd_off as u32).to_le_bytes());
        std::fs::write(&p_lsb, &raw_bytes).unwrap();

        let prev_w_hits = warn_hits;
        let r_warn = TIFFOpenExt(c_lsb.as_ptr(), c"rm".as_ptr(), opts);
        assert!(!r_warn.is_null());
        assert!(warn_hits > prev_w_hits);
        // Check anonymous tag stability when later merged via TIFFMergeFieldInfo!
        let anon_fld = TIFFFieldWithTag(r_warn, 0x9876);
        assert!(!anon_fld.is_null());
        assert_eq!(TIFFFieldIsAnonymous(anon_fld), 1);
        let merged = [TiffFieldInfo {
            field_tag: 0x9876,
            field_readcount: 1,
            field_writecount: 1,
            field_type: TiffDataTypeRaw(4),
            field_bit: 7,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: c"CustomKnown9876".as_ptr(),
        }];
        assert_eq!(TIFFMergeFieldInfo(r_warn, merged.as_ptr(), 1), 0);
        // Old `anon_fld` pointer and `TIFFFieldName(anon_fld)` must remain valid until close!
        assert_eq!(TIFFFieldTag(anon_fld), 0x9876);
        assert!(!TIFFFieldName(anon_fld).is_null());
        let promoted = TIFFFieldWithTag(r_warn, 0x9876);
        assert_eq!(TIFFFieldIsAnonymous(promoted), 0);
        assert_eq!(
            CStr::from_ptr(TIFFFieldName(promoted)).to_str().unwrap(),
            "CustomKnown9876"
        );
        TIFFClose(r_warn);
        TIFFOpenOptionsFree(opts);
        let _ = std::fs::remove_file(p_lsb);
    }

    // 3. P0/P1 Fields: Rational f32 scalar & array, custom short array, SGILOGDATAFMT/ENCODE,
    // INKNAMES -> NUMBEROFINKS, PERSAMPLE_MULTI, and large alignment-safe arrays.
    let (p_fld, c_fld) = temp_tif("w3b_fields");
    // SAFETY: Valid handle and typed C pointers.
    unsafe {
        let tif = TIFFOpen(c_fld.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());
        let custom = [
            TiffFieldInfo {
                field_tag: 65300,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(5), // RATIONAL
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CustomRatScalar".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65301,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(10), // SRATIONAL
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"CustomSRatArr".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65302,
                field_readcount: 2,
                field_writecount: 2,
                field_type: TiffDataTypeRaw(3), // SHORT[2] C0Short
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CustomShortPairArr".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(tif, custom.as_ptr(), 3), 0);
        assert_eq!(TIFFMergeFieldInfo(tif, custom.as_ptr(), u32::MAX), -1);
        let tight_m = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(tight_m, 16);
        let tif_tm = TIFFOpenExt(c_fld.as_ptr(), c"w".as_ptr(), tight_m);
        if !tif_tm.is_null() {
            assert_eq!(TIFFMergeFieldInfo(tif_tm, custom.as_ptr(), 3), -1);
            TIFFCleanup(tif_tm);
        }
        TIFFOpenOptionsFree(tight_m);

        let f_rat = TIFFFieldWithTag(tif, 65300);
        let f_srat_arr = TIFFFieldWithTag(tif, 65301);
        let f_sh_arr = TIFFFieldWithTag(tif, 65302);
        assert_eq!(TIFFFieldSetGetSize(f_rat), 4);
        assert_eq!(TIFFFieldSetGetSize(f_srat_arr), 4);
        assert_eq!(TIFFFieldSetGetSize(f_sh_arr), 2);

        // Set scalar Rational (passed as promoted f64 in varargs, read back as f32!).
        assert_eq!(setf(tif, 65300, 1.25f64), 1);
        let mut rat_guard = [0.0f32; 2];
        rat_guard[1] = 999.0f32;
        assert_eq!(getf(tif, 65300, rat_guard.as_mut_ptr()), 1);
        assert!((rat_guard[0] - 1.25f32).abs() < 1e-4);
        assert_eq!(rat_guard[1].to_bits(), 999.0f32.to_bits()); // no 8-byte overwrite!

        // Variable-length SRational f32 array (unaligned pointer test).
        let srat_vals = [-2.5f32, 3.75f32];
        let mut srat_bytes = [0u8; 9];
        srat_bytes[1..5].copy_from_slice(&srat_vals[0].to_ne_bytes());
        srat_bytes[5..9].copy_from_slice(&srat_vals[1].to_ne_bytes());
        assert_eq!(setf(tif, 65301, 2u32, srat_bytes.as_ptr().add(1)), 1);
        let mut out_cnt = 0u16;
        let mut out_srat_ptr: *const f32 = ptr::null();
        assert_eq!(getf(tif, 65301, &raw mut out_cnt, &raw mut out_srat_ptr), 1);
        assert_eq!(out_cnt, 2);
        assert!(((*out_srat_ptr) + 2.5f32).abs() < 1e-4);

        // Custom fixed Short[2] pointer tag (`rc=2, wc=2, pc=0, Short`).
        let pair_vals = [17u16, 42u16];
        assert_eq!(setf(tif, 65302, pair_vals.as_ptr()), 1);
        let mut out_pair: *const u16 = ptr::null();
        assert_eq!(getf(tif, 65302, &raw mut out_pair), 1);
        assert_eq!((*out_pair, *out_pair.add(1)), (17, 42));

        // SGILOGDATAFMT (4-byte write/read) & SGILOGENCODE (write-only -> Get returns 0).
        assert_eq!(setf(tif, 259, 34676u32), 1); // COMPRESSION_SGILOG activates SGILOG_* tags
        let mut fmt_out = [0xDEAD_BEEFu32; 2];
        assert_eq!(setf(tif, 65560, 1i32), 1); // SGILOGDATAFMT_16BIT = 1
        assert_eq!(getf(tif, 65560, fmt_out.as_mut_ptr()), 1);
        assert_eq!(fmt_out[0], 1);
        assert_eq!(fmt_out[1], 0xDEAD_BEEF);
        assert_eq!(setf(tif, 65561, 1i32), 1);
        let mut enc_dummy = 0i32;
        assert_eq!(getf(tif, 65561, &raw mut enc_dummy), 0);

        // INKNAMES auto-populates NUMBEROFINKS (tag 334).
        let inks = b"Cyan\0Magenta\0Yellow\0Black\0";
        assert_eq!(
            setf(
                tif,
                333,
                c_int::try_from(inks.len()).unwrap(),
                inks.as_ptr()
            ),
            1
        );
        let mut ninks = 0u16;
        assert_eq!(getf(tif, 334, &raw mut ninks), 1);
        assert_eq!(ninks, 4);

        // PERSAMPLE_MULTI per-sample array get/set (SMINSAMPLEVALUE/SMAXSAMPLEVALUE only; BITSPERSAMPLE stays scalar).
        assert_eq!(setf(tif, 277, 3u32), 1); // SamplesPerPixel = 3
        assert_eq!(setf(tif, 65563, 1u32), 1); // TIFFTAG_PERSAMPLE = PERSAMPLE_MULTI
        assert_eq!(setf(tif, 258, 8u32), 1);
        let mut out_bps = 0u16;
        assert_eq!(getf(tif, 258, &raw mut out_bps), 1);
        assert_eq!(out_bps, 8);
        let smin_arr = [0.5f64, 1.5, 2.5];
        assert_eq!(setf(tif, 340, smin_arr.as_ptr()), 1);
        let mut out_smin: *const f64 = ptr::null();
        assert_eq!(getf(tif, 340, &raw mut out_smin), 1);
        assert!(!out_smin.is_null());
        assert_eq!(
            (*out_smin, *out_smin.add(1), *out_smin.add(2)),
            (0.5, 1.5, 2.5)
        );
        assert_eq!(setf(tif, 65563, 0u32), 1); // Back to PERSAMPLE_MERGED

        // TagListEntry negative / OOB guards.
        assert_eq!(TIFFGetTagListEntry(tif, -1), u32::MAX);
        assert_eq!(TIFFGetTagListEntry(tif, 9999), u32::MAX);
        assert!(TIFFGetTagListCount(tif) >= 3);
        let t0 = TIFFGetTagListEntry(tif, 0);
        assert_ne!(t0, u32::MAX);
        assert_eq!(TIFFUnsetField(tif, 65300), 1);
        assert_eq!(TIFFGetTagListEntry(ptr::null_mut(), 0), u32::MAX);
        TIFFCleanup(tif);
    }
    let _ = std::fs::remove_file(p_fld);

    // 4. TIFFTAG_FAXFILLFUNC custom callback invocation on Fax4 decode + RGBA decode.
    static FAX_FILL_HITS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn custom_fax_fill(buf: *mut u8, runs: *mut u32, erun: *mut u32, lastx: u32) {
        FAX_FILL_HITS.fetch_add(1, Ordering::Relaxed);
        if buf.is_null() || runs.is_null() || erun.is_null() || lastx == 0 {
            return;
        }
        // Fill alternating black/white byte pattern so decode stays valid.
        let bytes = (lastx as usize).div_ceil(8);
        // SAFETY: `buf` points to at least `bytes` writable bytes.
        unsafe { std::ptr::write_bytes(buf, 0xAA, bytes) };
    }
    let (p_fax, c_fax) = temp_tif("w3b_fax_fill");
    // SAFETY: Valid Fax4 write & read with custom TIFFTAG_FAXFILLFUNC.
    unsafe {
        let wf = TIFFOpen(c_fax.as_ptr(), c"w".as_ptr());
        assert!(!wf.is_null());
        setf(wf, 256, 16u32);
        setf(wf, 257, 2u32);
        setf(wf, 258, 1u32);
        setf(wf, 277, 1u32);
        setf(wf, 262, 0u32);
        setf(wf, 259, 4u32); // CCITT Group 4
        let mut def_fn: *const c_void = ptr::null();
        assert_eq!(getdf(wf, 65540, &raw mut def_fn), 1);
        assert!(!def_fn.is_null());
        let mut r0 = [0xF0u8, 0x0F];
        assert_eq!(TIFFWriteScanline(wf, r0.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(wf, r0.as_mut_ptr().cast(), 1, 0), 1);
        TIFFClose(wf);

        let rf = TIFFOpen(c_fax.as_ptr(), c"r".as_ptr());
        assert!(!rf.is_null());
        FAX_FILL_HITS.store(0, Ordering::Relaxed);
        assert_eq!(setf(rf, 65540, custom_fax_fill as *const c_void), 1);
        let mut got_fn: *const c_void = ptr::null();
        assert_eq!(getf(rf, 65540, &raw mut got_fn), 1);
        assert_eq!(got_fn as usize, custom_fax_fill as *const c_void as usize);
        let mut out_scan = [0u8; 2];
        assert_eq!(TIFFReadScanline(rf, out_scan.as_mut_ptr().cast(), 0, 0), 1);
        assert!(FAX_FILL_HITS.load(Ordering::Relaxed) >= 1);
        assert_eq!(out_scan, [0xAA, 0xAA]);
        let mut rgba = [0u32; 32];
        let prev_hits = FAX_FILL_HITS.load(Ordering::Relaxed);
        assert_eq!(TIFFReadRGBAImage(rf, 16, 2, rgba.as_mut_ptr(), 1), 1);
        assert!(FAX_FILL_HITS.load(Ordering::Relaxed) > prev_hits);
        assert_eq!(TIFFUnsetField(rf, 65540), 1);
        TIFFClose(rf);
    }
    let _ = std::fs::remove_file(p_fax);

    // 5. SubIFD write chaining: Main0 [Sub0, Sub1] -> Main1 (both Classic & BigTIFF).
    for (tag_sfx, mode_c) in [("classic", c"w".as_ptr()), ("bigtiff", c"w8".as_ptr())] {
        let (p_sub, c_sub) = temp_tif(&format!("w3b_subifd_{tag_sfx}"));
        // SAFETY: Valid TIFF pointers & SubIFD write sequence matching LibTIFF C convention.
        unsafe {
            let wt = TIFFOpen(c_sub.as_ptr(), mode_c);
            assert!(!wt.is_null());
            // Main IFD 0 (4x2) declaring 2 SubIFDs
            setf(wt, 256, 4u32);
            setf(wt, 257, 2u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            let sub_zeros = [0u64, 0u64];
            assert_eq!(setf(wt, 330, 2u32, sub_zeros.as_ptr()), 1);
            let mut m0_row = [10u8, 11, 12, 13];
            assert_eq!(TIFFWriteScanline(wt, m0_row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteScanline(wt, m0_row.as_mut_ptr().cast(), 1, 0), 1);
            assert_eq!(TIFFWriteDirectory(wt), 1); // writes Main0, activates Sub0

            // SubIFD 0 (2x1)
            setf(wt, 256, 2u32);
            setf(wt, 257, 1u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            let mut s0_row = [51u8, 52];
            assert_eq!(TIFFWriteScanline(wt, s0_row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wt), 1); // writes Sub0, patches slot[0], activates Sub1

            // SubIFD 1 (2x1)
            setf(wt, 256, 2u32);
            setf(wt, 257, 1u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            let mut s1_row = [61u8, 62];
            assert_eq!(TIFFWriteScanline(wt, s1_row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wt), 1); // writes Sub1, patches slot[1], finishes SubIFDs

            // Main IFD 1 (2x1)
            assert_eq!(TIFFCreateDirectory(wt), 0);
            setf(wt, 256, 2u32);
            setf(wt, 257, 1u32);
            setf(wt, 258, 8u32);
            setf(wt, 277, 1u32);
            setf(wt, 262, 1u32);
            let mut m1_row = [71u8, 72];
            assert_eq!(TIFFWriteScanline(wt, m1_row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wt), 1);
            TIFFClose(wt);

            let rt = TIFFOpen(c_sub.as_ptr(), c"r".as_ptr());
            assert!(!rt.is_null());
            assert_eq!(TIFFNumberOfDirectories(rt), 2);
            let mut nsub = 0u16;
            let mut sub_offs: *const u64 = ptr::null();
            assert_eq!(getf(rt, 330, &raw mut nsub, &raw mut sub_offs), 1);
            assert_eq!(nsub, 2);
            let (off0, off1) = (*sub_offs, *sub_offs.add(1));
            assert!(off0 > 0 && off1 > off0);

            assert_eq!(TIFFSetSubDirectory(rt, off0), 1);
            let mut buf2 = [0u8; 2];
            assert_eq!(TIFFReadScanline(rt, buf2.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(buf2, [51, 52]);

            assert_eq!(TIFFSetSubDirectory(rt, off1), 1);
            assert_eq!(TIFFReadScanline(rt, buf2.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(buf2, [61, 62]);

            assert_eq!(TIFFSetDirectory(rt, 1), 1);
            assert_eq!(TIFFReadScanline(rt, buf2.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(buf2, [71, 72]);
            TIFFClose(rt);
        }
        let _ = std::fs::remove_file(p_sub);
    }

    // 6. SAFE-S1T26-W3-004 dimension bomb rejection on open & IFD switch.
    let (p_bomb, c_bomb) = temp_tif("w3b_dim_bomb");
    // Craft minimal Classic LE TIFF with valid IFD0 (2x1) -> bomb IFD1 (width=0x7FFFFFFF, bps=32, spp=4).
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"II*\0");
    bomb.extend_from_slice(&8u32.to_le_bytes()); // ifd0 at 8
    // IFD0 at 8: 6 entries (6*12+6 = 78 bytes -> next IFD at 86)
    bomb.extend_from_slice(&6u16.to_le_bytes());
    for (tag, val) in [
        (256u16, 2u32),
        (257, 1),
        (258, 8),
        (273, 180),
        (277, 1),
        (279, 2),
    ] {
        bomb.extend_from_slice(&tag.to_le_bytes());
        bomb.extend_from_slice(&4u16.to_le_bytes()); // LONG
        bomb.extend_from_slice(&1u32.to_le_bytes());
        bomb.extend_from_slice(&val.to_le_bytes());
    }
    bomb.extend_from_slice(&86u32.to_le_bytes()); // next IFD -> IFD1 at 86
    // IFD1 at 86: overflow dims (width * length * spp * 4 > u64::MAX / isize::MAX)
    bomb.extend_from_slice(&7u16.to_le_bytes());
    for (tag, val) in [
        (256u16, 0xFFFF_FFFFu32),
        (257, 0xFFFF_FFFF),
        (258, 32),
        (273, 190),
        (277, 4),
        (278, 0xFFFF_FFFF),
        (279, 2),
    ] {
        bomb.extend_from_slice(&tag.to_le_bytes());
        bomb.extend_from_slice(&4u16.to_le_bytes());
        bomb.extend_from_slice(&1u32.to_le_bytes());
        bomb.extend_from_slice(&val.to_le_bytes());
    }
    bomb.extend_from_slice(&0u32.to_le_bytes());
    bomb.resize(220, 0);
    std::fs::write(&p_bomb, &bomb).unwrap();
    // Also test standalone 1-IFD bomb directly at open + tiled zero-width IFD.
    let (p_bomb1, c_bomb1) = temp_tif("w3b_dim_bomb1");
    let mut bomb1 = Vec::new();
    bomb1.extend_from_slice(b"II*\0");
    bomb1.extend_from_slice(&8u32.to_le_bytes());
    bomb1.extend_from_slice(&bomb[86..]);
    std::fs::write(&p_bomb1, &bomb1).unwrap();
    let (p_bomb2, c_bomb2) = temp_tif("w3b_dim_bomb2");
    let mut bomb2 = Vec::new();
    bomb2.extend_from_slice(b"II*\0");
    bomb2.extend_from_slice(&8u32.to_le_bytes());
    bomb2.extend_from_slice(&7u16.to_le_bytes());
    for (tag, val) in [
        (256u16, 0xFFFF_FFFFu32),
        (257, 0xFFFF_FFFF),
        (258, 32),
        (277, 4),
        (322, 0xFFFF_FFFF),
        (323, 0xFFFF_FFFF),
        (324, 150),
    ] {
        bomb2.extend_from_slice(&tag.to_le_bytes());
        bomb2.extend_from_slice(&4u16.to_le_bytes());
        bomb2.extend_from_slice(&1u32.to_le_bytes());
        bomb2.extend_from_slice(&val.to_le_bytes());
    }
    bomb2.extend_from_slice(&0u32.to_le_bytes());
    bomb2.resize(180, 0);
    std::fs::write(&p_bomb2, &bomb2).unwrap();
    // SAFETY: Valid C paths.
    unsafe {
        assert!(TIFFOpen(c_bomb1.as_ptr(), c"r".as_ptr()).is_null());
        assert!(TIFFOpen(c_bomb2.as_ptr(), c"r".as_ptr()).is_null());
        let rt = TIFFOpen(c_bomb.as_ptr(), c"r".as_ptr());
        assert!(!rt.is_null());
        assert_eq!(TIFFReadDirectory(rt), 0);
        assert_eq!(TIFFSetDirectory(rt, 1), 0);
        assert_eq!(TIFFSetSubDirectory(rt, 86), 0);
        TIFFClose(rt);
    }
    let _ = std::fs::remove_file(p_bomb);
    let _ = std::fs::remove_file(p_bomb1);
    let _ = std::fs::remove_file(p_bomb2);

    // 7. TIFFRGBAImage palette cmaps, 4-sample RGB default alpha=1, custom get/put, float gray reject, orient fallback.
    let (p_rgba, c_rgba) = temp_tif("w3b_rgba");
    let (p_pal, c_pal) = temp_tif("w3b_pal");
    let (p_flt, c_flt) = temp_tif("w3b_flt");
    // SAFETY: Valid TIFF pointers and TiffRgbaImage structs.
    unsafe {
        // 4-sample RGB without ExtraSamples -> img.alpha == 1 (DEFAULT_EXTRASAMPLE_AS_ALPHA)
        let w4 = TIFFOpen(c_rgba.as_ptr(), c"w".as_ptr());
        assert!(!w4.is_null());
        setf(w4, 256, 2u32);
        setf(w4, 257, 2u32);
        setf(w4, 258, 8u32);
        setf(w4, 277, 4u32);
        setf(w4, 262, 2u32);
        setf(w4, 284, 1u32);
        let mut px4 = [10u8, 20, 30, 128, 40, 50, 60, 200];
        assert_eq!(TIFFWriteScanline(w4, px4.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteScanline(w4, px4.as_mut_ptr().cast(), 1, 0), 1);
        TIFFClose(w4);

        let r4 = TIFFOpen(c_rgba.as_ptr(), c"r".as_ptr());
        assert!(!r4.is_null());
        let mut img = TiffRgbaImage::default();
        let mut emsg = [0 as c_char; 1024];
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut img, r4, 1, emsg.as_mut_ptr()),
            1
        );
        assert_eq!(img.alpha, 1);
        assert!(img.get.is_some());
        assert!(img.put.contig.is_some());

        // Custom put.contig dispatch
        static PUT_CONTIG_HITS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn custom_put_c(
            _img: *mut TiffRgbaImage,
            cp: *mut u32,
            _x: u32,
            _y: u32,
            w: u32,
            h: u32,
            _fromskew: i32,
            _toskew: i32,
            _pp: *mut u8,
        ) {
            PUT_CONTIG_HITS.fetch_add(1, Ordering::Relaxed);
            if !cp.is_null() {
                // SAFETY: `cp` holds `w * h` pixels.
                unsafe {
                    for i in 0..(w as usize * h as usize) {
                        *cp.add(i) = 0x1122_3344;
                    }
                }
            }
        }
        img.put.contig = Some(custom_put_c);
        let mut out_rgba = [0u32; 4];
        assert_eq!(
            TIFFRGBAImageGet(&raw mut img, out_rgba.as_mut_ptr(), 2, 2),
            1
        );
        assert_eq!(PUT_CONTIG_HITS.load(Ordering::Relaxed), 1);
        assert_eq!(out_rgba, [0x1122_3344; 4]);

        // Custom img.get dispatch
        static CUSTOM_GET_HITS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn custom_get_cb(
            _img: *mut TiffRgbaImage,
            cp: *mut u32,
            w: u32,
            h: u32,
        ) -> c_int {
            CUSTOM_GET_HITS.fetch_add(1, Ordering::Relaxed);
            if !cp.is_null() && w > 0 && h > 0 {
                // SAFETY: `cp` holds at least 1 pixel.
                unsafe { *cp = 0xAABB_CCDD };
            }
            1
        }
        img.get = Some(custom_get_cb);
        assert_eq!(
            TIFFRGBAImageGet(&raw mut img, out_rgba.as_mut_ptr(), 2, 2),
            1
        );
        assert_eq!(CUSTOM_GET_HITS.load(Ordering::Relaxed), 1);
        assert_eq!(out_rgba[0], 0xAABB_CCDD);
        TIFFRGBAImageEnd(&raw mut img);

        // Out-of-range orientation 99 falls back to TopLeft and returns 1
        assert_eq!(
            TIFFReadRGBAImageOriented(r4, 2, 2, out_rgba.as_mut_ptr(), 99, 1),
            1
        );
        TIFFClose(r4);

        // Palette TIFF sets non-null redcmap/greencmap/bluecmap + custom put.separate (via PlanarConfig=2)
        let wp = TIFFOpen(c_pal.as_ptr(), c"w".as_ptr());
        setf(wp, 256, 2u32);
        setf(wp, 257, 1u32);
        setf(wp, 258, 8u32);
        setf(wp, 277, 1u32);
        setf(wp, 262, 3u32); // Palette
        let mut rcm = vec![0u16; 256];
        let mut gcm = vec![0u16; 256];
        let mut bcm = vec![0u16; 256];
        rcm[1] = 0xFF00;
        gcm[1] = 0x8000;
        bcm[1] = 0x4000;
        assert_eq!(
            setf(
                wp,
                320,
                rcm.as_mut_ptr(),
                gcm.as_mut_ptr(),
                bcm.as_mut_ptr()
            ),
            1
        );
        let mut idx = [1u8, 0];
        assert_eq!(TIFFWriteScanline(wp, idx.as_mut_ptr().cast(), 0, 0), 1);
        TIFFClose(wp);

        let rp = TIFFOpen(c_pal.as_ptr(), c"r".as_ptr());
        let mut pimg = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut pimg, rp, 1, emsg.as_mut_ptr()),
            1
        );
        assert!(!pimg.redcmap.is_null() && !pimg.greencmap.is_null() && !pimg.bluecmap.is_null());
        assert_eq!(*pimg.redcmap.add(1), 0xFF);
        assert_eq!(*pimg.greencmap.add(1), 0x80);
        assert_eq!(*pimg.bluecmap.add(1), 0x40);
        // Sub-window col_offset branch + End cleanup
        pimg.col_offset = 1;
        let mut sub_px = [0u32; 1];
        assert_eq!(
            TIFFRGBAImageGet(&raw mut pimg, sub_px.as_mut_ptr(), 1, 1),
            1
        );
        TIFFRGBAImageEnd(&raw mut pimg);
        assert!(pimg.redcmap.is_null());
        TIFFClose(rp);

        // Float32 grayscale rejected by TIFFRGBAImageOK & TIFFRGBAImageBegin
        let wflt = TIFFOpen(c_flt.as_ptr(), c"w".as_ptr());
        setf(wflt, 256, 2u32);
        setf(wflt, 257, 1u32);
        setf(wflt, 258, 32u32);
        setf(wflt, 277, 1u32);
        setf(wflt, 262, 1u32);
        setf(wflt, 339, 3u32); // IEEEFP
        let mut fpx = [0.5f32, 0.25f32];
        assert_eq!(TIFFWriteScanline(wflt, fpx.as_mut_ptr().cast(), 0, 0), 1);
        TIFFClose(wflt);
        let rflt = TIFFOpen(c_flt.as_ptr(), c"r".as_ptr());
        assert_eq!(TIFFRGBAImageOK(rflt, emsg.as_mut_ptr()), 0);
        let mut fimg = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut fimg, rflt, 1, emsg.as_mut_ptr()),
            0
        );
        TIFFClose(rflt);
    }
    let _ = std::fs::remove_file(p_rgba);
    let _ = std::fs::remove_file(p_pal);
    let _ = std::fs::remove_file(p_flt);

    // 8. Raster staging + OOM tracker + raw stream cap + separate put custom callback.
    let (p_sep, c_sep) = temp_tif("w3b_sep_oom");
    // SAFETY: Valid TIFF pointers & OpenOptions.
    unsafe {
        let ws = TIFFOpen(c_sep.as_ptr(), c"w".as_ptr());
        setf(ws, 256, 4u32);
        setf(ws, 257, 2u32);
        setf(ws, 258, 8u32);
        setf(ws, 277, 3u32);
        setf(ws, 262, 2u32);
        setf(ws, 284, 2u32); // PlanarConfig = Separate
        setf(ws, 278, 2u32);
        let mut plane = [10u8, 20, 30, 40, 50, 60, 70, 80];
        for s in 0..3u32 {
            assert_eq!(
                TIFFWriteEncodedStrip(ws, s, plane.as_mut_ptr().cast(), 8),
                8
            );
        }
        TIFFClose(ws);

        let rs = TIFFOpen(c_sep.as_ptr(), c"r".as_ptr());
        // Partial strip read forces per-handle `scratch_buf` reuse branch!
        let mut partial = [0u8; 4];
        assert_eq!(
            TIFFReadEncodedStrip(rs, 0, partial.as_mut_ptr().cast(), 4),
            4
        );
        assert_eq!(partial, [10, 20, 30, 40]);
        // Raw strip with huge size capped cleanly to actual strip bytes.
        let mut full_raw = [0u8; 16];
        assert_eq!(
            TIFFReadRawStrip(rs, 0, full_raw.as_mut_ptr().cast(), 1000),
            8
        );
        assert_eq!(&full_raw[..8], &plane);
        // Zero size raw strip returns -1 matching LibTIFF TIFFReadRawStrip.
        assert_eq!(TIFFReadRawStrip(rs, 0, full_raw.as_mut_ptr().cast(), 0), -1);

        // Separate custom put dispatch
        static PUT_SEP_HITS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn custom_put_s(
            _img: *mut TiffRgbaImage,
            cp: *mut u32,
            _x: u32,
            _y: u32,
            _w: u32,
            _h: u32,
            _fromskew: i32,
            _toskew: i32,
            _r: *mut u8,
            _g: *mut u8,
            _b: *mut u8,
            _a: *mut u8,
        ) {
            PUT_SEP_HITS.fetch_add(1, Ordering::Relaxed);
            if !cp.is_null() {
                // SAFETY: `cp` has capacity for >=1 pixel.
                unsafe { *cp = 0x5566_7788 };
            }
        }
        let mut simg = TiffRgbaImage::default();
        let mut emsg = [0 as c_char; 1024];
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut simg, rs, 1, emsg.as_mut_ptr()),
            1
        );
        assert_eq!(simg.is_contig, 0);
        assert!(simg.put.separate.is_some());
        simg.put.separate = Some(custom_put_s);
        let mut rgba = [0u32; 8];
        assert_eq!(TIFFRGBAImageGet(&raw mut simg, rgba.as_mut_ptr(), 4, 2), 1);
        assert_eq!(PUT_SEP_HITS.load(Ordering::Relaxed), 1);
        assert_eq!(rgba[0], 0x5566_7788);
        TIFFRGBAImageEnd(&raw mut simg);
        TIFFClose(rs);

        // Tight single-alloc limit rejects oversized staging cleanly.
        let tight = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(tight, 4);
        let rs_tight = TIFFOpenExt(c_sep.as_ptr(), c"r".as_ptr(), tight);
        if !rs_tight.is_null() {
            assert_eq!(
                TIFFReadEncodedStrip(rs_tight, 0, partial.as_mut_ptr().cast(), 4),
                -1
            );
            TIFFClose(rs_tight);
        }
        TIFFOpenOptionsFree(tight);
    }
    let _ = std::fs::remove_file(p_sep);

    // 9. Remaining Wave 3B edge branches: BE + nested SubIFD + TIFFClose auto-flush, zero-width IFD,
    // scratch_buf reuse + partial staged OOM, FAXFILLFUNC before Compression, LogLuv/Swab boundaries,
    // and RGBA sub-window/strip/tile errors.
    let (p_be_sub, c_be_sub) = temp_tif("w3b_be_nested_sub");
    let (p_close_sub, c_close_sub) = temp_tif("w3b_close_sub");
    let (p_zero_w, c_zero_w) = temp_tif("w3b_zero_w");
    let (p_zero_w1, c_zero_w1) = temp_tif("w3b_zero_w1");
    let (p_oom_strip, c_oom_strip) = temp_tif("w3b_oom_strip");
    // SAFETY: Valid TIFF pointers and test buffers.
    unsafe {
        // BE Classic + BE BigTIFF nested SubIFD (`Main0 -> Sub0 [SubSub0]`)
        for mode_c in [c"wb".as_ptr(), c"w8b".as_ptr()] {
            let wb = TIFFOpen(c_be_sub.as_ptr(), mode_c);
            assert!(!wb.is_null());
            setf(wb, 256, 2u32);
            setf(wb, 257, 1u32);
            setf(wb, 258, 8u32);
            setf(wb, 277, 1u32);
            setf(wb, 262, 1u32);
            let z1 = [0u64; 1];
            assert_eq!(setf(wb, 330, 1u32, z1.as_ptr()), 1);
            let mut px2 = [33u8, 44];
            assert_eq!(TIFFWriteScanline(wb, px2.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wb), 1); // Main0 -> Sub0

            // Sub0 declares nested child SubIFD!
            setf(wb, 256, 2u32);
            setf(wb, 257, 1u32);
            setf(wb, 258, 8u32);
            setf(wb, 277, 1u32);
            setf(wb, 262, 1u32);
            assert_eq!(setf(wb, 330, 1u32, z1.as_ptr()), 1);
            assert_eq!(TIFFWriteScanline(wb, px2.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wb), 1); // Sub0 -> nested SubSub0

            setf(wb, 256, 2u32);
            setf(wb, 257, 1u32);
            setf(wb, 258, 8u32);
            setf(wb, 277, 1u32);
            setf(wb, 262, 1u32);
            let mut ssub = [99u8, 88];
            assert_eq!(TIFFWriteScanline(wb, ssub.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteDirectory(wb), 1); // flushes SubSub0
            TIFFClose(wb);
        }
        let _ = std::fs::remove_file(&p_be_sub);

        // Dirty pending SubIFD flushed automatically on `TIFFClose`.
        let wc = TIFFOpen(c_close_sub.as_ptr(), c"w".as_ptr());
        setf(wc, 256, 2u32);
        setf(wc, 257, 1u32);
        setf(wc, 258, 8u32);
        setf(wc, 277, 1u32);
        setf(wc, 262, 1u32);
        let z1 = [0u64; 1];
        assert_eq!(setf(wc, 330, 1u32, z1.as_ptr()), 1);
        let mut px2 = [55u8, 66];
        assert_eq!(TIFFWriteScanline(wc, px2.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFWriteDirectory(wc), 1);
        setf(wc, 256, 2u32);
        setf(wc, 257, 1u32);
        setf(wc, 258, 8u32);
        setf(wc, 277, 1u32);
        setf(wc, 262, 1u32);
        assert_eq!(TIFFWriteScanline(wc, px2.as_mut_ptr().cast(), 0, 0), 1);
        TIFFClose(wc); // dir_dirty && !pending_subifds.is_empty() auto-flushes!
        let rc = TIFFOpen(c_close_sub.as_ptr(), c"r".as_ptr());
        assert!(!rc.is_null());
        let mut nsub = 0u16;
        let mut offs: *const u64 = ptr::null();
        assert_eq!(getf(rc, 330, &raw mut nsub, &raw mut offs), 1);
        assert_eq!(nsub, 1);
        assert_eq!(TIFFSetSubDirectory(rc, *offs), 1);
        assert_eq!(TIFFUnlinkDirectory(rc, 99), 0);
        TIFFClose(rc);
        let _ = std::fs::remove_file(&p_close_sub);

        // Zero-width readable IFD reaches `validate_readable_main_ifd_dims` (`scan == 0`).
        let mut zw = Vec::new();
        zw.extend_from_slice(b"II*\0");
        zw.extend_from_slice(&8u32.to_le_bytes());
        zw.extend_from_slice(&6u16.to_le_bytes());
        for (tag, val) in [
            (256u16, 2u32),
            (257, 1),
            (258, 8),
            (273, 180),
            (277, 1),
            (279, 2),
        ] {
            zw.extend_from_slice(&tag.to_le_bytes());
            zw.extend_from_slice(&4u16.to_le_bytes());
            zw.extend_from_slice(&1u32.to_le_bytes());
            zw.extend_from_slice(&val.to_le_bytes());
        }
        zw.extend_from_slice(&86u32.to_le_bytes());
        zw.extend_from_slice(&6u16.to_le_bytes());
        for (tag, val) in [
            (256u16, 0u32),
            (257, 1),
            (258, 8),
            (273, 180),
            (277, 1),
            (279, 2),
        ] {
            zw.extend_from_slice(&tag.to_le_bytes());
            zw.extend_from_slice(&4u16.to_le_bytes());
            zw.extend_from_slice(&1u32.to_le_bytes());
            zw.extend_from_slice(&val.to_le_bytes());
        }
        zw.extend_from_slice(&0u32.to_le_bytes());
        zw.resize(200, 0);
        std::fs::write(&p_zero_w, &zw).unwrap();
        let mut zw1 = Vec::new();
        zw1.extend_from_slice(b"II*\0");
        zw1.extend_from_slice(&8u32.to_le_bytes());
        zw1.extend_from_slice(&zw[86..]);
        std::fs::write(&p_zero_w1, &zw1).unwrap();
        assert!(TIFFOpen(c_zero_w1.as_ptr(), c"r".as_ptr()).is_null());
        let rzw = TIFFOpen(c_zero_w.as_ptr(), c"r".as_ptr());
        assert!(!rzw.is_null());
        assert_eq!(TIFFReadDirectory(rzw), 0);
        assert_eq!(TIFFSetDirectory(rzw, 1), 0);
        assert_eq!(TIFFSetSubDirectory(rzw, 86), 0);
        TIFFClose(rzw);
        let _ = std::fs::remove_file(&p_zero_w);
        let _ = std::fs::remove_file(&p_zero_w1);

        // Multi-strip 64x32 RGB TIFF: partial strip 0 + strip 1 (`scratch_buf` reuse) + OOM on open budget `1500`
        // + FAXFILLFUNC installed before Compression + Scanline missing ImageWidth + RGBA strip/tile/subwindow errs.
        let wo = TIFFOpen(c_oom_strip.as_ptr(), c"w".as_ptr());
        // Check missing ImageWidth scanline write/read error path
        let mut dummy_row = [0u8; 4];
        assert_eq!(
            TIFFWriteScanline(wo, dummy_row.as_mut_ptr().cast(), 0, 0),
            -1
        );
        assert_eq!(
            TIFFReadScanline(wo, dummy_row.as_mut_ptr().cast(), 0, 0),
            -1
        );
        setf(wo, 65540, custom_fax_fill as *const c_void);
        setf(wo, 259, 4u32); // `COMPRESSION` set AFTER `FAXFILLFUNC` retains trampoline
        setf(wo, 259, 1u32); // restore Uncompressed
        setf(wo, 256, 64u32);
        setf(wo, 257, 32u32);
        setf(wo, 258, 8u32);
        setf(wo, 277, 3u32);
        setf(wo, 262, 2u32);
        setf(wo, 278, 16u32); // 2 strips * 3072 bytes each
        // Also merge a PassCount Double tag + fixed Double[2] tag and read them back (`f64_bufs` path)
        let dflds = [
            TiffFieldInfo {
                field_tag: 65310,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: c"PassDoubleArr".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65311,
                field_readcount: 2,
                field_writecount: 2,
                field_type: TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"FixedDoubleArr".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(wo, dflds.as_ptr(), 2), 0);
        let dvals = [1.25f64, 2.5f64];
        assert_eq!(setf(wo, 65310, 2u32, dvals.as_ptr()), 1);
        assert_eq!(setf(wo, 65311, dvals.as_ptr()), 1);
        let mut dcnt = 0u16;
        let mut dptr1: *const f64 = ptr::null();
        let mut dptr2: *const f64 = ptr::null();
        assert_eq!(getf(wo, 65310, &raw mut dcnt, &raw mut dptr1), 1);
        assert_eq!(getf(wo, 65311, &raw mut dptr2), 1);
        let mut s_data = vec![7u8; 3072];
        assert_eq!(
            TIFFWriteEncodedStrip(wo, 0, s_data.as_mut_ptr().cast(), 3072),
            3072
        );
        s_data.fill(9u8);
        assert_eq!(
            TIFFWriteEncodedStrip(wo, 1, s_data.as_mut_ptr().cast(), 3072),
            3072
        );
        TIFFClose(wo);

        let ro = TIFFOpen(c_oom_strip.as_ptr(), c"r".as_ptr());
        let mut p4 = [0u8; 4];
        assert_eq!(TIFFReadEncodedStrip(ro, 0, p4.as_mut_ptr().cast(), 4), 4);
        assert_eq!(p4, [7; 4]);
        // Second partial strip read hits `scratch_buf.len() >= expected_len` branch!
        assert_eq!(TIFFReadEncodedStrip(ro, 1, p4.as_mut_ptr().cast(), 4), 4);
        assert_eq!(p4, [9; 4]);
        assert_eq!(TIFFReadRawTile(ro, 99, p4.as_mut_ptr().cast(), 4), -1);

        // RGBA Strip/Tile validation error branches & sub-window error
        let mut rgba_s = vec![0u32; 64 * 16];
        assert_eq!(TIFFReadRGBAStripExt(ro, 1, rgba_s.as_mut_ptr(), 1), 0); // row not multiple of rps
        assert_eq!(TIFFReadRGBATileExt(ro, 0, 0, rgba_s.as_mut_ptr(), 1), 0); // not tiled
        TIFFClose(ro);

        // Open succeeds with 2048-byte limit, but partial strip (3072 bytes) fails `tracker.try_alloc`!
        let mid = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(mid, 2048);
        let ro_mid = TIFFOpenExt(c_oom_strip.as_ptr(), c"r".as_ptr(), mid);
        assert!(!ro_mid.is_null());
        assert_eq!(
            TIFFReadEncodedStrip(ro_mid, 0, p4.as_mut_ptr().cast(), 4),
            -1
        );
        TIFFClose(ro_mid);
        TIFFOpenOptionsFree(mid);
        let _ = std::fs::remove_file(&p_oom_strip);

        // Float32 gray error in `TIFFReadRGBAStripExt`/`TileExt` & `LogLuv` + `Swab` boundary checks
        let (p_fg, c_fg) = temp_tif("w3b_fg_err");
        let wfg = TIFFOpen(c_fg.as_ptr(), c"w".as_ptr());
        setf(wfg, 256, 2u32);
        setf(wfg, 257, 2u32);
        setf(wfg, 258, 32u32);
        setf(wfg, 277, 1u32);
        setf(wfg, 262, 1u32);
        setf(wfg, 339, 3u32);
        let mut frow = [0.5f32; 2];
        TIFFWriteScanline(wfg, frow.as_mut_ptr().cast(), 0, 0);
        TIFFWriteScanline(wfg, frow.as_mut_ptr().cast(), 1, 0);
        TIFFClose(wfg);
        let rfg = TIFFOpen(c_fg.as_ptr(), c"r".as_ptr());
        let mut rfg_out = [0u32; 4];
        assert_eq!(TIFFReadRGBAStripExt(rfg, 0, rfg_out.as_mut_ptr(), 1), 0);
        assert_eq!(TIFFReadRGBATileExt(rfg, 0, 0, rfg_out.as_mut_ptr(), 1), 0);
        TIFFClose(rfg);
        let _ = std::fs::remove_file(&p_fg);

        assert_eq!(LogL16fromY(1e20, 0), 0x7FFF);
        assert_eq!(LogL16fromY(1e-20, 0), 0);
        assert_eq!(LogL16fromY(-1e20, 0), 0xFFFF);
        assert_eq!(LogL16fromY(-1e-20, 0), 0);
        let _ = LogL16fromY(5.5e-20, 1);
        let _ = LogL16fromY(-5.5e-20, 1);
        let _ = LogL16fromY(1.83e19, 1);
        let _ = LogL16fromY(-1.83e19, 1);
        assert!(uv_encode(f64::INFINITY, 0.5, 0) >= 0);
        let big_xyz = [1e6_f32, 0.5, 0.0];
        let _ = LogLuv24fromXYZ(big_xyz.as_ptr(), 0);
        TIFFSwabArrayOfShort(ptr::null_mut(), 0);
        TIFFSwabArrayOfLong(ptr::null_mut(), -1);
        TIFFReverseBits(ptr::null_mut(), 0);

        // 10. `validate_readable_main_ifd_dims` `isize::MAX` rejection (`0xC000_0000 x 0xC000_0000`,
        // fits in `u64` without overflowing `vstrip_size64` so `validate_readable_main_ifd_dims` runs!),
        // GPS Rational Double tags (`C0Double` tag 2 & `Double` tag 6), `TIFFGetReadProc` `unix_read_proc`,
        // and RGBA corrupt LZW `sub-window` + `custom_put` errors & direct default `put` invocation.
        let (p_bomb3, c_bomb3) = temp_tif("w3b_isize_bomb");
        let (p_bomb3_1, c_bomb3_1) = temp_tif("w3b_isize_bomb1");
        let mut isz = Vec::new();
        isz.extend_from_slice(b"II*\0");
        isz.extend_from_slice(&8u32.to_le_bytes());
        isz.extend_from_slice(&6u16.to_le_bytes());
        for (tag, val) in [
            (256u16, 2u32),
            (257, 1),
            (258, 8),
            (273, 190),
            (277, 1),
            (279, 2),
        ] {
            isz.extend_from_slice(&tag.to_le_bytes());
            isz.extend_from_slice(&4u16.to_le_bytes());
            isz.extend_from_slice(&1u32.to_le_bytes());
            isz.extend_from_slice(&val.to_le_bytes());
        }
        isz.extend_from_slice(&86u32.to_le_bytes());
        isz.extend_from_slice(&7u16.to_le_bytes());
        for (tag, val) in [
            (256u16, 0xC000_0000u32),
            (257, 0xC000_0000),
            (258, 8),
            (273, 190),
            (277, 1),
            (278, 0xC000_0000),
            (279, 2),
        ] {
            isz.extend_from_slice(&tag.to_le_bytes());
            isz.extend_from_slice(&4u16.to_le_bytes());
            isz.extend_from_slice(&1u32.to_le_bytes());
            isz.extend_from_slice(&val.to_le_bytes());
        }
        isz.extend_from_slice(&0u32.to_le_bytes());
        isz.resize(220, 0);
        std::fs::write(&p_bomb3, &isz).unwrap();
        let mut isz1 = Vec::new();
        isz1.extend_from_slice(b"II*\0");
        isz1.extend_from_slice(&8u32.to_le_bytes());
        isz1.extend_from_slice(&isz[86..]);
        std::fs::write(&p_bomb3_1, &isz1).unwrap();
        assert!(TIFFOpen(c_bomb3_1.as_ptr(), c"r".as_ptr()).is_null());
        let r_isz = TIFFOpen(c_bomb3.as_ptr(), c"r".as_ptr());
        assert!(!r_isz.is_null());
        assert_eq!(TIFFReadDirectory(r_isz), 0);
        assert_eq!(TIFFSetDirectory(r_isz, 1), 0);
        assert_eq!(TIFFSetSubDirectory(r_isz, 86), 0);
        // Exercise `unix_read_proc` directly via `TIFFGetReadProc`!
        let rd_proc = TIFFGetReadProc(r_isz).unwrap();
        let mut probe4 = [0u8; 4];
        assert_eq!(
            rd_proc(TIFFClientdata(r_isz), probe4.as_mut_ptr().cast(), 4),
            4
        );
        assert_eq!(&probe4, b"II*\0");
        TIFFClose(r_isz);
        let _ = std::fs::remove_file(&p_bomb3);
        let _ = std::fs::remove_file(&p_bomb3_1);

        // GPS Rational Double tags (`SetGetType::C0Double` tag 2 & `SetGetType::Double` tag 6)
        let (p_gps, c_gps) = temp_tif("w3b_gps_rat8");
        let wgps = TIFFOpen(c_gps.as_ptr(), c"w".as_ptr());
        assert!(!wgps.is_null());
        assert_eq!(TIFFCreateGPSDirectory(wgps), 0);
        let lat = [37.0f64, 25.0, 12.0];
        assert_eq!(setf(wgps, 2, lat.as_ptr()), 1); // GPSLatitude (C0Double)
        assert_eq!(setf(wgps, 6, 123.5f64), 1); // GPSAltitude (Double Rational)
        let mut lat_out: *const f64 = ptr::null();
        let mut alt_out = 0.0f64;
        assert_eq!(getf(wgps, 2, &raw mut lat_out), 1);
        assert_eq!(getf(wgps, 6, &raw mut alt_out), 1);
        assert!((alt_out - 123.5).abs() < 1e-4);
        assert!((*lat_out - 37.0).abs() < 1e-4);
        TIFFCleanup(wgps);
        let _ = std::fs::remove_file(&p_gps);

        // Corrupt LZW RGBA subwindow & custom_put error + direct default put.contig / put.separate invocation
        let (p_bad_rgba, c_bad_rgba) = temp_tif("w3b_bad_rgba");
        let wbad = TIFFOpen(c_bad_rgba.as_ptr(), c"w".as_ptr());
        setf(wbad, 256, 4u32);
        setf(wbad, 257, 2u32);
        setf(wbad, 258, 8u32);
        setf(wbad, 277, 1u32);
        setf(wbad, 262, 1u32);
        setf(wbad, 259, 5u32);
        let mut junk = [0xFFu8; 4];
        TIFFWriteRawStrip(wbad, 0, junk.as_mut_ptr().cast(), 4);
        TIFFClose(wbad);
        let rbad = TIFFOpen(c_bad_rgba.as_ptr(), c"r".as_ptr());
        let mut bimg = TiffRgbaImage::default();
        let mut emsg = [0 as c_char; 1024];
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut bimg, rbad, 1, emsg.as_mut_ptr()),
            1
        );
        // Invoke default `put.contig` directly on valid small buffer
        let mut dst4 = [0u32; 4];
        let mut src4 = [10u8, 20, 30, 40];
        if let Some(pc) = bimg.put.contig {
            pc(
                &raw mut bimg,
                dst4.as_mut_ptr(),
                0,
                0,
                2,
                2,
                0,
                0,
                src4.as_mut_ptr(),
            );
            pc(
                ptr::null_mut(),
                dst4.as_mut_ptr(),
                0,
                0,
                2,
                2,
                0,
                0,
                src4.as_mut_ptr(),
            );
            pc(
                &raw mut bimg,
                dst4.as_mut_ptr(),
                0,
                0,
                0,
                2,
                0,
                0,
                src4.as_mut_ptr(),
            );
            let orig_spp = bimg.samplesperpixel;
            let orig_alpha = bimg.alpha;
            let mut dst8 = [0u32; 8];
            let mut src32 = [10u8; 32];
            for spp in [2u16, 3, 4] {
                bimg.samplesperpixel = spp;
                bimg.alpha = i32::from(spp == 4);
                pc(
                    &raw mut bimg,
                    dst8.as_mut_ptr(),
                    0,
                    0,
                    2,
                    2,
                    0,
                    0,
                    src32.as_mut_ptr(),
                );
            }
            bimg.samplesperpixel = orig_spp;
            bimg.alpha = orig_alpha;
        }
        // Sub-window read errors on corrupt LZW with `stoponerr=1`
        bimg.col_offset = 1;
        assert_eq!(TIFFRGBAImageGet(&raw mut bimg, dst4.as_mut_ptr(), 2, 2), 0);
        // Custom put.contig read errors on corrupt LZW with `stoponerr=1`
        unsafe extern "C" fn noop_put_c(
            _i: *mut TiffRgbaImage,
            _cp: *mut u32,
            _x: u32,
            _y: u32,
            _w: u32,
            _h: u32,
            _fs: i32,
            _ts: i32,
            _pp: *mut u8,
        ) {
        }
        bimg.col_offset = 0;
        bimg.put.contig = Some(noop_put_c);
        assert_eq!(TIFFRGBAImageGet(&raw mut bimg, dst4.as_mut_ptr(), 2, 2), 0);
        TIFFRGBAImageEnd(&raw mut bimg);
        TIFFClose(rbad);
        let _ = std::fs::remove_file(&p_bad_rgba);

        // Separate-plane default `put.separate` direct invocation via `TIFFRGBAImageBegin`
        let (p_sp, c_sp) = temp_tif("w3b_sep_put_direct");
        let wsp = TIFFOpen(c_sp.as_ptr(), c"w".as_ptr());
        setf(wsp, 256, 2u32);
        setf(wsp, 257, 1u32);
        setf(wsp, 258, 8u32);
        setf(wsp, 277, 3u32);
        setf(wsp, 262, 2u32);
        setf(wsp, 284, 2u32);
        let mut p2 = [1u8, 2];
        TIFFWriteEncodedStrip(wsp, 0, p2.as_mut_ptr().cast(), 2);
        TIFFWriteEncodedStrip(wsp, 1, p2.as_mut_ptr().cast(), 2);
        TIFFWriteEncodedStrip(wsp, 2, p2.as_mut_ptr().cast(), 2);
        TIFFClose(wsp);
        let rsp = TIFFOpen(c_sp.as_ptr(), c"r".as_ptr());
        let mut simg = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut simg, rsp, 1, emsg.as_mut_ptr()),
            1
        );
        let mut d2 = [0u32; 2];
        let (mut pr, mut pg, mut pb) = ([1u8, 2], [3u8, 4], [5u8, 6]);
        if let Some(ps) = simg.put.separate {
            ps(
                &raw mut simg,
                d2.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                pr.as_mut_ptr(),
                pg.as_mut_ptr(),
                pb.as_mut_ptr(),
                ptr::null_mut(),
            );
            ps(
                ptr::null_mut(),
                d2.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                pr.as_mut_ptr(),
                pg.as_mut_ptr(),
                pb.as_mut_ptr(),
                ptr::null_mut(),
            );
            ps(
                &raw mut simg,
                d2.as_mut_ptr(),
                0,
                0,
                0,
                1,
                0,
                0,
                pr.as_mut_ptr(),
                pg.as_mut_ptr(),
                pb.as_mut_ptr(),
                ptr::null_mut(),
            );
            let mut d8 = [0u32; 8];
            let (mut rr, mut gg, mut bb, mut aa) = ([1u8; 8], [2u8; 8], [3u8; 8], [200u8; 8]);
            ps(
                &raw mut simg,
                d8.as_mut_ptr(),
                0,
                0,
                2,
                2,
                0,
                0,
                rr.as_mut_ptr(),
                gg.as_mut_ptr(),
                bb.as_mut_ptr(),
                aa.as_mut_ptr(),
            );
        }
        assert_eq!(d2, [0xFF05_0301, 0xFF06_0402]);
        TIFFRGBAImageEnd(&raw mut simg);
        TIFFClose(rsp);
        let _ = std::fs::remove_file(&p_sp);

        // 11. `cabi_default_fax_fill_runs`, `TIFFTAG_DECODE` (pass_count SRational sgs=8), `SMINSAMPLEVALUE` (`Double`
        // PERSAMPLE_MULTI padding), tight `AllocTracker` OOM in `TIFFSetField`, `raster` overflow/zero-len bounds,
        // `LogL16fromY` dither overflow, `TIFFRGBAImageBegin` cmap OOM, and `SubIFD` write failure propagation.
        assert_eq!(setf(ptr::null_mut(), 256, 1u32), 0);
        let (p_ex, c_ex) = temp_tif("w3b_s11_extras");
        let wex = TIFFOpen(c_ex.as_ptr(), c"w".as_ptr());
        assert!(!wex.is_null());
        assert_eq!(setf(wex, 259, 3u32), 1); // COMPRESSION_CCITTFAX3 enables TIFFTAG_FAXFILLFUNC
        let mut fax_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(getf(wex, 65540, &raw mut fax_ptr), 1); // TIFFTAG_FAXFILLFUNC
        assert!(!fax_ptr.is_null());
        assert_eq!(getf(wex, 65540, ptr::null_mut::<*mut c_void>()), 1);
        let fax_fn: unsafe extern "C" fn(*mut u8, *mut u32, *mut u32, u32) =
            std::mem::transmute(fax_ptr);
        let mut fax_buf = [0u8; 2];
        let mut fax_runs = [0u32, 8u32];
        fax_fn(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 0);
        fax_fn(
            fax_buf.as_mut_ptr(),
            fax_runs.as_mut_ptr(),
            fax_runs.as_mut_ptr().add(2),
            8,
        );
        assert_eq!(fax_buf[0], 0xFF);
        // `TIFFTAG_DECODE` (433): `pass_count = true`, `SRational`
        let dec_vals = [0.0f32, 1.0f32];
        assert_eq!(setf(wex, 433, 2u32, dec_vals.as_ptr()), 1);
        let mut dec_cnt = 0u16;
        let mut dec_out: *const f32 = ptr::null();
        assert_eq!(getf(wex, 433, &raw mut dec_cnt, &raw mut dec_out), 1);
        assert_eq!(dec_cnt, 2);
        assert!((*dec_out - 0.0).abs() < 1e-6);
        assert_eq!(
            setf(
                wex,
                320,
                ptr::null::<u16>(),
                ptr::null::<u16>(),
                ptr::null::<u16>()
            ),
            0
        );
        assert_eq!(setf(wex, 333, 0i32, ptr::null::<u8>()), 0);
        // Tight `max_single_mem_alloc` rejects `TIFFMergeFieldInfo` (`fields.rs:1698`) while `"w"` open succeeds.
        let opts_sm = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts_sm, 64);
        let w_sm = TIFFOpenExt(c_ex.as_ptr(), c"w".as_ptr(), opts_sm);
        TIFFOpenOptionsFree(opts_sm);
        if !w_sm.is_null() {
            let sm_fields = [
                TiffFieldInfo {
                    field_tag: 65211,
                    field_readcount: 1,
                    field_writecount: 1,
                    field_type: TiffDataTypeRaw(4),
                    field_bit: 100,
                    field_oktochange: 1,
                    field_passcount: 0,
                    field_name: c"SmA".as_ptr().cast_mut(),
                },
                TiffFieldInfo {
                    field_tag: 65212,
                    field_readcount: 1,
                    field_writecount: 1,
                    field_type: TiffDataTypeRaw(4),
                    field_bit: 100,
                    field_oktochange: 1,
                    field_passcount: 0,
                    field_name: c"SmB".as_ptr().cast_mut(),
                },
                TiffFieldInfo {
                    field_tag: 65213,
                    field_readcount: 1,
                    field_writecount: 1,
                    field_type: TiffDataTypeRaw(4),
                    field_bit: 100,
                    field_oktochange: 1,
                    field_passcount: 0,
                    field_name: c"SmC".as_ptr().cast_mut(),
                },
            ];
            assert_eq!(TIFFMergeFieldInfo(w_sm, sm_fields.as_ptr(), 3), -1);
            TIFFCleanup(w_sm);
        }
        // `CCITTFAX3` round-trip in `cabi_unit` covers default `cabi_fax_fill_trampoline` (`fn_addr == 0`).
        let (p_fax3, c_fax3) = temp_tif("w3b_s11_fax3");
        let wfax3 = TIFFOpen(c_fax3.as_ptr(), c"w".as_ptr());
        setf(wfax3, 256, 8u32);
        setf(wfax3, 257, 1u32);
        setf(wfax3, 258, 1u32);
        setf(wfax3, 277, 1u32);
        setf(wfax3, 259, 3u32);
        let mut fax_px = [0xAAu8; 1];
        assert_eq!(
            TIFFWriteEncodedStrip(wfax3, 0, fax_px.as_mut_ptr().cast(), 1),
            1
        );
        TIFFClose(wfax3);
        let rfax3 = TIFFOpen(c_fax3.as_ptr(), c"r".as_ptr());
        let mut fax_out = [0u8; 1];
        assert_eq!(
            TIFFReadEncodedStrip(rfax3, 0, fax_out.as_mut_ptr().cast(), 1),
            1
        );
        assert_eq!(fax_out[0], 0xAA);
        {
            unsafe extern "C" fn custom_fax_noop(
                _buf: *mut u8,
                _runs: *mut u32,
                _erun: *mut u32,
                _lastx: u32,
            ) {
            }
            assert_eq!(setf(rfax3, 65540, custom_fax_noop as *mut c_void), 1);
            assert_eq!(
                TIFFReadEncodedStrip(rfax3, 0, fax_out.as_mut_ptr().cast(), 1),
                1
            );
        }
        // Exercise `unix_*_proc` / `unix_dummy_map_proc` / `unix_dummy_unmap_proc` boundary branches on `rfax3`.
        let th_bad = (-1isize) as ThandleT;
        assert_eq!(
            TIFFGetReadProc(rfax3).unwrap()(th_bad, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            TIFFGetReadProc(rfax3).unwrap()(th_bad, fax_out.as_mut_ptr().cast(), 1),
            -1
        );
        assert_eq!(
            TIFFGetWriteProc(rfax3).unwrap()(th_bad, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            TIFFGetWriteProc(rfax3).unwrap()(th_bad, fax_out.as_mut_ptr().cast(), 1),
            -1
        );
        assert_eq!(
            TIFFGetSeekProc(rfax3).unwrap()(th_bad, u64::MAX, 0),
            u64::MAX
        );
        assert_eq!(TIFFGetSeekProc(rfax3).unwrap()(th_bad, 0, 0), u64::MAX);
        assert_eq!(TIFFGetCloseProc(rfax3).unwrap()(th_bad), -1);
        assert_eq!(TIFFGetSizeProc(rfax3).unwrap()(th_bad), u64::MAX);
        let mut dm_base: *mut c_void = ptr::null_mut();
        let mut dm_sz: ToffT = 0;
        assert_eq!(
            TIFFGetMapFileProc(rfax3).unwrap()(th_bad, &raw mut dm_base, &raw mut dm_sz),
            0
        );
        TIFFGetUnmapFileProc(rfax3).unwrap()(th_bad, dm_base, dm_sz);
        TIFFClose(rfax3);
        let _ = std::fs::remove_file(&p_fax3);
        // Exercise custom scalar & pass-count field types (`SByte`, `SShort`, `Long`, `Ifd`, `SLong`, `Long8`, `SLong8`, `Ifd8`, `Float`, `Double`) inside `cabi_unit`.
        let cust_types = [
            (65220u32, 6u32, 0u8, "CSByte"),
            (65221, 8, 0, "CSShort"),
            (65222, 4, 0, "CLong"),
            (65223, 13, 0, "CIfd"),
            (65224, 9, 0, "CSLong"),
            (65225, 16, 0, "CLong8"),
            (65226, 17, 0, "CSLong8"),
            (65227, 18, 0, "CIfd8"),
            (65228, 11, 0, "CFloat"),
            (65229, 12, 0, "CDouble"),
            (65230, 6, 1, "CPSByte"),
            (65231, 8, 1, "CPSShort"),
            (65232, 9, 1, "CPSLong"),
            (65233, 16, 1, "CPLong8"),
            (65234, 17, 1, "CPSLong8"),
            (65235, 11, 1, "CPFloat"),
            (65236, 12, 1, "CPDouble"),
        ];
        let cust_names: Vec<std::ffi::CString> = cust_types
            .iter()
            .map(|&(_, _, _, n)| std::ffi::CString::new(n).unwrap())
            .collect();
        let cust_infos: Vec<TiffFieldInfo> = cust_types
            .iter()
            .zip(cust_names.iter())
            .map(|(&(tag, dt, pc, _), nm)| TiffFieldInfo {
                field_tag: tag,
                field_readcount: if pc == 1 || dt == 2 { -1 } else { 1 },
                field_writecount: if pc == 1 || dt == 2 { -1 } else { 1 },
                field_type: TiffDataTypeRaw(dt),
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: pc,
                field_name: nm.as_ptr().cast_mut(),
            })
            .collect();
        assert_eq!(
            TIFFMergeFieldInfo(wex, cust_infos.as_ptr(), cust_infos.len() as u32),
            0
        );
        assert_eq!(setf(wex, 65220, -3i32), 1);
        assert_eq!(setf(wex, 65221, -4i32), 1);
        assert_eq!(setf(wex, 65222, 42u32), 1);
        assert_eq!(setf(wex, 65223, 84u32), 1);
        assert_eq!(setf(wex, 65224, -5i32), 1);
        assert_eq!(setf(wex, 65225, 100u64), 1);
        assert_eq!(setf(wex, 65226, -100i64), 1);
        assert_eq!(setf(wex, 65227, 200u64), 1);
        assert_eq!(setf(wex, 65228, 1.5f64), 1);
        assert_eq!(setf(wex, 65229, 2.5f64), 1);
        let (mut s_b, mut s_s, mut s_i, mut s_f) = (0i8, 0i16, 0i32, 0f32);
        let (mut u_l, mut u_ifd, mut u_l8, mut i_l8, mut u_ifd8, mut f_d) =
            (0u32, 0u32, 0u64, 0i64, 0u64, 0f64);
        assert_eq!(getf(wex, 65220, &raw mut s_b), 1);
        assert_eq!(getf(wex, 65221, &raw mut s_s), 1);
        assert_eq!(getf(wex, 65222, &raw mut u_l), 1);
        assert_eq!(getf(wex, 65223, &raw mut u_ifd), 1);
        assert_eq!(getf(wex, 65224, &raw mut s_i), 1);
        assert_eq!(getf(wex, 65225, &raw mut u_l8), 1);
        assert_eq!(getf(wex, 65226, &raw mut i_l8), 1);
        assert_eq!(getf(wex, 65227, &raw mut u_ifd8), 1);
        assert_eq!(getf(wex, 65228, &raw mut s_f), 1);
        assert_eq!(getf(wex, 65229, &raw mut f_d), 1);
        let ps_b = [-1i8, 2];
        let ps_s = [-3i16, 4];
        let ps_i = [-5i32, 6];
        let ps_u64 = [7u64, 8];
        let ps_i64 = [-9i64, 10];
        let ps_f32 = [1.25f32, 2.5];
        let ps_f64 = [3.5f64, 4.5];
        assert_eq!(setf(wex, 65230, 2u32, ps_b.as_ptr()), 1);
        assert_eq!(setf(wex, 65231, 2u32, ps_s.as_ptr()), 1);
        assert_eq!(setf(wex, 65232, 2u32, ps_i.as_ptr()), 1);
        assert_eq!(setf(wex, 65233, 2u32, ps_u64.as_ptr()), 1);
        assert_eq!(setf(wex, 65234, 2u32, ps_i64.as_ptr()), 1);
        assert_eq!(setf(wex, 65235, 2u32, ps_f32.as_ptr()), 1);
        assert_eq!(setf(wex, 65236, 2u32, ps_f64.as_ptr()), 1);
        let mut p_cnt = 0u16;
        let (mut p_b, mut p_s, mut p_i): (*const i8, *const i16, *const i32) =
            (ptr::null(), ptr::null(), ptr::null());
        let (mut p_u64, mut p_i64): (*const u64, *const i64) = (ptr::null(), ptr::null());
        let (mut p_f32, mut p_f64): (*const f32, *const f64) = (ptr::null(), ptr::null());
        assert_eq!(getf(wex, 65230, &raw mut p_cnt, &raw mut p_b), 1);
        assert_eq!(getf(wex, 65231, &raw mut p_cnt, &raw mut p_s), 1);
        assert_eq!(getf(wex, 65232, &raw mut p_cnt, &raw mut p_i), 1);
        assert_eq!(getf(wex, 65233, &raw mut p_cnt, &raw mut p_u64), 1);
        assert_eq!(getf(wex, 65234, &raw mut p_cnt, &raw mut p_i64), 1);
        assert_eq!(getf(wex, 65235, &raw mut p_cnt, &raw mut p_f32), 1);
        assert_eq!(getf(wex, 65236, &raw mut p_cnt, &raw mut p_f64), 1);

        // Cross-type `tag_value_to_*` conversion arms and rational NaN / Undefined edges
        let x_defs: &[(u32, u32, u8, &str)] = &[
            (65237, 3, 1, "CPShort"),
            (65238, 1, 1, "CPByte"),
            (65239, 4, 1, "CPLong"),
            (65240, 5, 1, "CPRat"),
            (65241, 10, 1, "CPSRat"),
            (65242, 7, 1, "CPUndef"),
        ];
        let x_names: Vec<std::ffi::CString> = x_defs
            .iter()
            .map(|&(_, _, _, n)| std::ffi::CString::new(n).unwrap())
            .collect();
        let x_infos: Vec<TiffFieldInfo> = x_defs
            .iter()
            .zip(x_names.iter())
            .map(|(&(tag, dt, pc, _), nm)| TiffFieldInfo {
                field_tag: tag,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(dt),
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: pc,
                field_name: nm.as_ptr().cast_mut(),
            })
            .collect();
        assert_eq!(
            TIFFMergeFieldInfo(wex, x_infos.as_ptr(), x_infos.len() as u32),
            0
        );
        let ps_u16 = [10u16, 20];
        let ps_u8 = [11u8, 12];
        let ps_u32 = [13u32, 14];
        let ps_rat = [1.5f32, 2.5];
        let ps_srat = [-1.5f32, 2.5];
        let ps_undef = [65u8, 66, 0];
        assert_eq!(setf(wex, 65237, 2u32, ps_u16.as_ptr()), 1);
        assert_eq!(setf(wex, 65238, 2u32, ps_u8.as_ptr()), 1);
        assert_eq!(setf(wex, 65239, 2u32, ps_u32.as_ptr()), 1);
        assert_eq!(setf(wex, 65240, 2u32, ps_rat.as_ptr()), 1);
        assert_eq!(setf(wex, 65241, 2u32, ps_srat.as_ptr()), 1);
        assert_eq!(setf(wex, 65242, 3u32, ps_undef.as_ptr()), 1);
        assert_eq!(setf(wex, 65240, 1u32, [f32::NAN].as_ptr()), 0);
        assert_eq!(setf(wex, 65241, 1u32, [f32::NAN].as_ptr()), 0);

        let remerge_reads: &[(u32, u32)] = &[
            (65230, 11), // SBytes -> Float (_)
            (65230, 1),  // SBytes -> Byte
            (65231, 3),  // SShorts -> Short
            (65231, 9),  // SShorts -> SLong
            (65231, 17), // SShorts -> SLong8 (_)
            (65232, 4),  // SLongs -> Long
            (65232, 17), // SLongs -> SLong8
            (65232, 16), // SLongs -> Long8 (_)
            (65233, 4),  // Long8s -> Long
            (65233, 17), // Long8s -> SLong8
            (65233, 9),  // Long8s -> SLong (_)
            (65234, 16), // SLong8s -> Long8
            (65234, 3),  // SLong8s -> Short (_)
            (65235, 12), // Floats -> Double
            (65235, 4),  // Floats -> Long (_)
            (65236, 11), // Doubles -> Float
            (65236, 8),  // Doubles -> SShort (_)
            (65237, 8),  // Shorts -> SShort
            (65237, 4),  // Shorts -> Long
            (65237, 9),  // Shorts -> SLong
            (65237, 16), // Shorts -> Long8
            (65237, 11), // Shorts -> Float
            (65237, 12), // Shorts -> Double (_)
            (65237, 6),  // Shorts -> SByte (_)
            (65238, 6),  // Bytes -> SByte
            (65238, 3),  // Bytes -> Short
            (65238, 4),  // Bytes -> Long
            (65238, 2),  // Bytes -> Ascii (_)
            (65239, 3),  // Longs -> Short
            (65239, 9),  // Longs -> SLong
            (65239, 16), // Longs -> Long8
            (65240, 11), // Rationals -> Float
            (65240, 12), // Rationals -> Double
            (65241, 11), // SRationals -> Float
            (65241, 12), // SRationals -> Double
            (65242, 6),  // Undefined -> SByte
            (65242, 3),  // Undefined -> Short
            (65242, 1),  // Undefined -> Byte
            (65242, 2),  // Undefined -> Ascii
        ];
        let mut raw_ptr: *const c_void = ptr::null();
        let nm_x = c"ReTyped".as_ptr().cast_mut();
        for &(tag, dt) in remerge_reads {
            let fi = TiffFieldInfo {
                field_tag: tag,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(dt),
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: nm_x,
            };
            assert_eq!(TIFFMergeFieldInfo(wex, &raw const fi, 1), 0);
            let _ = getf(wex, tag, &raw mut p_cnt, &raw mut raw_ptr);
        }

        assert_eq!(setf(wex, 259, 1u32), 1);
        assert_eq!(setf(wex, 65230, 0u32, ptr::null::<i8>()), 1);
        assert_eq!(setf(wex, 65230, 2u32, ptr::null::<i8>()), 0);
        // `SMINSAMPLEVALUE` (340) + `PERSAMPLE = 1` (`pad_vec_to_spp::<f64>`); `BITSPERSAMPLE` remains scalar `uint16_t`.
        assert_eq!(setf(wex, 340, 0.25f64), 1);
        setf(wex, 258, 8u32);
        setf(wex, 277, 2u32);
        setf(wex, 65563, 1u32);
        let mut smin_out: *const f64 = ptr::null();
        let mut bps_ps: u16 = 0;
        assert_eq!(getf(wex, 340, &raw mut smin_out), 1);
        assert_eq!(getf(wex, 258, &raw mut bps_ps), 1);
        assert!((*smin_out - 0.25).abs() < 1e-12 && (*smin_out.add(1) - 0.25).abs() < 1e-12);
        assert_eq!(bps_ps, 8);
        let smin_vals = [0.25f64, 0.25f64];
        assert_eq!(setf(wex, 340, smin_vals.as_ptr()), 1);
        assert_eq!(getf(wex, 340, &raw mut smin_out), 1);
        assert_eq!(setf(wex, 65563, 0u32), 1);
        // `raster`: huge `"w"` dimensions overflowing `scanline_size()` / `strip_size()`
        setf(wex, 256, u32::MAX);
        setf(wex, 257, u32::MAX);
        setf(wex, 278, u32::MAX);
        setf(wex, 277, 65535u32);
        setf(wex, 258, 65535u32);
        let mut tmp_b = [0u8; 8];
        assert_eq!(TIFFReadScanline(wex, tmp_b.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(TIFFWriteScanline(wex, tmp_b.as_mut_ptr().cast(), 0, 0), -1);
        assert_eq!(
            TIFFReadEncodedStrip(wex, 0, tmp_b.as_mut_ptr().cast(), 8),
            -1
        );
        assert_eq!(TIFFReadRawStrip(wex, 0, ptr::null_mut(), 0), -1);
        assert_eq!(TIFFReadRawStrip(wex, 0, tmp_b.as_mut_ptr().cast(), 0), -1);
        TIFFCleanup(wex);
        let _ = std::fs::remove_file(&p_ex);

        // `LogL16fromY` dither overflow / underflow
        for _ in 0..16 {
            let _ = LogL16fromY(1.837_19e19, 1);
            let _ = LogL16fromY(-1.837_19e19, 1);
            let _ = LogL16fromY(5.42e-20, 1);
            let _ = LogL16fromY(-5.42e-20, 1);
        }

        // `TIFFSetField` tight `AllocTracker` OOM on custom array & `TIFFRGBAImageBegin` palette cmap OOM
        let (p_oom2, c_oom2) = temp_tif("w3b_s11_oom2");
        let w_pal_src = TIFFOpen(c_oom2.as_ptr(), c"w".as_ptr());
        setf(w_pal_src, 256, 2u32);
        setf(w_pal_src, 257, 2u32);
        setf(w_pal_src, 258, 8u32);
        setf(w_pal_src, 277, 1u32);
        setf(w_pal_src, 262, 3u32);
        let cm = vec![0u16; 768];
        setf(
            w_pal_src,
            320,
            cm.as_ptr(),
            cm[256..].as_ptr(),
            cm[512..].as_ptr(),
        );
        let mut px4 = [0u8; 4];
        TIFFWriteEncodedStrip(w_pal_src, 0, px4.as_mut_ptr().cast(), 4);
        TIFFClose(w_pal_src);
        for max_cum in (1500isize..=3800).step_by(100) {
            let opts_pal = TIFFOpenOptionsAlloc();
            TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts_pal, max_cum);
            let r_pal_oom = TIFFOpenExt(c_oom2.as_ptr(), c"r".as_ptr(), opts_pal);
            TIFFOpenOptionsFree(opts_pal);
            if !r_pal_oom.is_null() {
                let mut pimg = TiffRgbaImage::default();
                let mut em = [0 as c_char; 512];
                let ok = TIFFRGBAImageBegin(&raw mut pimg, r_pal_oom, 0, em.as_mut_ptr());
                TIFFClose(r_pal_oom);
                if ok == 0 {
                    break;
                }
            }
        }
        let opts_tiny = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts_tiny, 256);
        let w_tiny = TIFFOpenExt(c_oom2.as_ptr(), c"w".as_ptr(), opts_tiny);
        if !w_tiny.is_null() {
            let custom = [TiffFieldInfo {
                field_tag: 65210,
                field_readcount: 200,
                field_writecount: 200,
                field_type: TiffDataTypeRaw(4),
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"TinyC0".as_ptr().cast_mut(),
            }];
            let _ = TIFFMergeFieldInfo(w_tiny, custom.as_ptr(), 1);
            let arr = [1u32; 200];
            assert_eq!(setf(w_tiny, 65210, arr.as_ptr()), 0);
            setf(w_tiny, 258, 8u32);
            let cm256 = [0u16; 256];
            assert_eq!(
                setf(w_tiny, 320, cm256.as_ptr(), cm256.as_ptr(), cm256.as_ptr()),
                0
            );
            let ink600 = [b'a'; 600];
            assert_eq!(setf(w_tiny, 333, 600i32, ink600.as_ptr()), 0);
            TIFFCleanup(w_tiny);
        }
        TIFFOpenOptionsFree(opts_tiny);
        let _ = std::fs::remove_file(&p_oom2);

        // Corrupt 2-strip LZW RGBA with `stoponerr=0` populating `read_errors` (`sub-window`, `custom_put`, `custom_separate`, & staged `read_encoded_strip` failure)
        let (p_err_lzw, c_err_lzw) = temp_tif("w3b_s11_err_lzw");
        let w_el = TIFFOpen(c_err_lzw.as_ptr(), c"w".as_ptr());
        setf(w_el, 256, 2u32);
        setf(w_el, 257, 2u32);
        setf(w_el, 258, 8u32);
        setf(w_el, 277, 1u32);
        setf(w_el, 262, 1u32);
        setf(w_el, 278, 1u32);
        setf(w_el, 259, 5u32);
        let mut g2 = [10u8, 20u8];
        let mut j2 = [0xFFu8, 0xFFu8];
        TIFFWriteEncodedStrip(w_el, 0, g2.as_mut_ptr().cast(), 2);
        TIFFWriteRawStrip(w_el, 1, j2.as_mut_ptr().cast(), 2);
        TIFFClose(w_el);
        let r_el = TIFFOpen(c_err_lzw.as_ptr(), c"r".as_ptr());
        let mut s1_buf = [0u8; 1];
        assert_eq!(TIFFReadRawStrip(r_el, 0, ptr::null_mut(), 0), -1);
        assert_eq!(TIFFReadRawStrip(r_el, 0, s1_buf.as_mut_ptr().cast(), 0), -1);
        assert_eq!(
            TIFFReadEncodedStrip(r_el, 1, s1_buf.as_mut_ptr().cast(), 1),
            -1
        );
        let mut el_img = TiffRgbaImage::default();
        let mut el_em = [0 as c_char; 512];
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut el_img, r_el, 0, el_em.as_mut_ptr()),
            1
        );
        let mut el_dst = [0u32; 4];
        el_img.col_offset = 1;
        assert_eq!(
            TIFFRGBAImageGet(&raw mut el_img, el_dst.as_mut_ptr(), 1, 2),
            1
        );
        unsafe extern "C" fn el_noop_put(
            _i: *mut TiffRgbaImage,
            _cp: *mut u32,
            _x: u32,
            _y: u32,
            _w: u32,
            _h: u32,
            _fs: i32,
            _ts: i32,
            _pp: *mut u8,
        ) {
        }
        unsafe extern "C" fn el_noop_sep(
            _i: *mut TiffRgbaImage,
            _cp: *mut u32,
            _x: u32,
            _y: u32,
            _w: u32,
            _h: u32,
            _fs: i32,
            _ts: i32,
            _r: *mut u8,
            _g: *mut u8,
            _b: *mut u8,
            _a: *mut u8,
        ) {
        }
        el_img.col_offset = 0;
        el_img.put.contig = Some(el_noop_put);
        assert_eq!(
            TIFFRGBAImageGet(&raw mut el_img, el_dst.as_mut_ptr(), 2, 2),
            1
        );
        el_img.is_contig = 0;
        el_img.put.contig = None;
        el_img.put.separate = Some(el_noop_sep);
        assert_eq!(
            TIFFRGBAImageGet(&raw mut el_img, el_dst.as_mut_ptr(), 2, 2),
            1
        );
        // Null `tif` direct-path guard + float-gray sub-window `decode_rgba_for_get` Err path (with valid `el_img.get`)
        let saved_tif = el_img.tif;
        el_img.tif = ptr::null_mut();
        el_img.col_offset = 0;
        el_img.is_contig = 1;
        el_img.put.contig = None;
        el_img.put.separate = None;
        assert_eq!(
            TIFFRGBAImageGet(&raw mut el_img, el_dst.as_mut_ptr(), 2, 2),
            0
        );
        // `decode_rgba_for_get` `cabi_rgba_image_ok` error via `TIFFRGBAImageGet` sub-window on float grayscale
        let (p_fg2, c_fg2) = temp_tif("w3b_s11_fg_get");
        let wfg2 = TIFFOpen(c_fg2.as_ptr(), c"w".as_ptr());
        setf(wfg2, 256, 2u32);
        setf(wfg2, 257, 2u32);
        setf(wfg2, 258, 32u32);
        setf(wfg2, 339, 3u32);
        setf(wfg2, 277, 1u32);
        setf(wfg2, 262, 1u32);
        let mut frow2 = [0.5f32; 2];
        TIFFWriteScanline(wfg2, frow2.as_mut_ptr().cast(), 0, 0);
        TIFFWriteScanline(wfg2, frow2.as_mut_ptr().cast(), 1, 0);
        TIFFClose(wfg2);
        let rfg2 = TIFFOpen(c_fg2.as_ptr(), c"r".as_ptr());
        el_img.tif = rfg2;
        el_img.col_offset = 1;
        assert_eq!(
            TIFFRGBAImageGet(&raw mut el_img, el_dst.as_mut_ptr(), 1, 2),
            0
        );
        el_img.tif = saved_tif;
        TIFFRGBAImageEnd(&raw mut el_img);
        TIFFClose(r_el);
        TIFFClose(rfg2);
        let _ = std::fs::remove_file(&p_err_lzw);
        let _ = std::fs::remove_file(&p_fg2);

        // `SubIFD` write error propagation via failing C write callback at each write step
        static SUB_MEM: std::sync::Mutex<(Vec<u8>, usize)> = std::sync::Mutex::new((Vec::new(), 0));
        static WRITE_BUDGET: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static FAIL_SUB_READ: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        unsafe extern "C" fn sub_read(_h: ThandleT, buf: *mut c_void, sz: TmsizeT) -> TmsizeT {
            if FAIL_SUB_READ.load(Ordering::Relaxed) || buf.is_null() || sz <= 0 {
                return 0;
            }
            let mut g = SUB_MEM.lock().unwrap();
            let cur = g.1;
            let avail = g.0.len().saturating_sub(cur);
            let n = (sz.cast_unsigned()).min(avail);
            if n == 0 {
                return 0;
            }
            // SAFETY: Caller guarantees `buf` is valid for writes of `sz` bytes (`n <= sz`).
            unsafe {
                std::ptr::copy_nonoverlapping(g.0[cur..].as_ptr(), buf.cast::<u8>(), n);
            }
            g.1 += n;
            n.cast_signed()
        }
        unsafe extern "C" fn sub_write(_h: ThandleT, buf: *mut c_void, sz: TmsizeT) -> TmsizeT {
            let cur_b = WRITE_BUDGET.load(Ordering::Relaxed);
            if cur_b == 0 {
                return 0;
            }
            WRITE_BUDGET.store(cur_b - 1, Ordering::Relaxed);
            let n = usize::try_from(sz.max(0)).unwrap_or(0);
            let mut g = SUB_MEM.lock().unwrap();
            let cur = g.1;
            if cur + n > g.0.len() {
                g.0.resize(cur + n, 0);
            }
            if n > 0 && !buf.is_null() {
                // SAFETY: Caller guarantees `buf` holds at least `n` readable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.cast::<u8>(), g.0[cur..].as_mut_ptr(), n);
                }
            }
            g.1 += n;
            sz
        }
        unsafe extern "C" fn sub_seek(_h: ThandleT, off: ToffT, whence: c_int) -> ToffT {
            let mut g = SUB_MEM.lock().unwrap();
            let next = match whence {
                0 => usize::try_from(off).unwrap_or(0),
                1 => g.1.saturating_add(usize::try_from(off).unwrap_or(0)),
                2 => g.0.len(),
                _ => return u64::MAX,
            };
            g.1 = next;
            next as ToffT
        }
        unsafe extern "C" fn ok_close(_h: ThandleT) -> c_int {
            0
        }
        unsafe extern "C" fn sub_size(_h: ThandleT) -> ToffT {
            SUB_MEM.lock().unwrap().0.len() as ToffT
        }
        for budget in 0..=16 {
            FAIL_SUB_READ.store(false, Ordering::Relaxed);
            {
                let mut g = SUB_MEM.lock().unwrap();
                g.0.clear();
                g.1 = 0;
            }
            WRITE_BUDGET.store(100, Ordering::Relaxed);
            let w_sub_fail = TIFFClientOpen(
                c"sub_fail".as_ptr(),
                c"w".as_ptr(),
                ptr::null_mut(),
                Some(sub_read),
                Some(sub_write),
                Some(sub_seek),
                Some(ok_close),
                Some(sub_size),
                None,
                None,
            );
            assert!(!w_sub_fail.is_null());
            setf(w_sub_fail, 256, 1u32);
            setf(w_sub_fail, 257, 1u32);
            setf(w_sub_fail, 258, 8u32);
            setf(w_sub_fail, 277, 1u32);
            let sub_z = [0u64; 1];
            setf(w_sub_fail, 330, 1u32, sub_z.as_ptr());
            let mut px1 = [1u8; 1];
            TIFFWriteEncodedStrip(w_sub_fail, 0, px1.as_mut_ptr().cast(), 1);
            if budget == 16 {
                FAIL_SUB_READ.store(true, Ordering::Relaxed);
            } else {
                WRITE_BUDGET.store(budget, Ordering::Relaxed);
            }
            let rc1 = TIFFWriteDirectory(w_sub_fail);
            if rc1 == 1 {
                setf(w_sub_fail, 256, 1u32);
                setf(w_sub_fail, 257, 1u32);
                setf(w_sub_fail, 258, 8u32);
                setf(w_sub_fail, 277, 1u32);
                setf(w_sub_fail, 330, 1u32, sub_z.as_ptr());
                TIFFWriteEncodedStrip(w_sub_fail, 0, px1.as_mut_ptr().cast(), 1);
                let rc2 = TIFFWriteDirectory(w_sub_fail);
                if rc2 == 1 {
                    setf(w_sub_fail, 256, 1u32);
                    setf(w_sub_fail, 257, 1u32);
                    setf(w_sub_fail, 258, 8u32);
                    setf(w_sub_fail, 277, 1u32);
                    TIFFWriteEncodedStrip(w_sub_fail, 0, px1.as_mut_ptr().cast(), 1);
                    let _ = TIFFWriteDirectory(w_sub_fail);
                }
            }
            TIFFCleanup(w_sub_fail);
        }
        FAIL_SUB_READ.store(false, Ordering::Relaxed);

        // Cross-handle `tag_value_to_*`, `tag_value_first_f64`, and YCbCr/Lab `rgba_cabi` coverage.
        let (p_xt, c_xt) = temp_tif("w3b_s11_xtypes");
        let w_xt = TIFFOpen(c_xt.as_ptr(), c"w8".as_ptr());
        assert!(!w_xt.is_null());
        let xt_defs: &[(u32, u32, u8, &str)] = &[
            (65250, 1, 1, "XByte"),
            (65251, 6, 1, "XSByte"),
            (65252, 3, 1, "XShort"),
            (65253, 8, 1, "XSShort"),
            (65254, 4, 1, "XLong"),
            (65255, 9, 1, "XSLong"),
            (65256, 16, 1, "XLong8"),
            (65257, 17, 1, "XSLong8"),
            (65258, 11, 1, "XFloat"),
            (65259, 12, 1, "XDouble"),
            (65260, 5, 1, "XRat"),
            (65261, 10, 1, "XSRat"),
            (65262, 7, 1, "XUndef"),
            (65263, 2, 0, "XAscii"),
            (65264, 13, 1, "XIfd"),
            (65265, 18, 1, "XIfd8"),
        ];
        let xt_names: Vec<CString> = xt_defs
            .iter()
            .map(|&(_, _, _, n)| CString::new(n).unwrap())
            .collect();
        let xt_infos: Vec<TiffFieldInfo> = xt_defs
            .iter()
            .zip(xt_names.iter())
            .map(|(&(tag, dt, pc, _), nm)| TiffFieldInfo {
                field_tag: tag,
                field_readcount: if pc == 1 || dt == 2 { -1 } else { 1 },
                field_writecount: if pc == 1 || dt == 2 { -1 } else { 1 },
                field_type: TiffDataTypeRaw(dt),
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: pc,
                field_name: nm.as_ptr().cast_mut(),
            })
            .collect();
        assert_eq!(
            TIFFMergeFieldInfo(w_xt, xt_infos.as_ptr(), xt_infos.len() as u32),
            0
        );
        setf(w_xt, 256, 2u32);
        setf(w_xt, 257, 2u32);
        setf(w_xt, 258, 8u32);
        setf(w_xt, 277, 1u32);
        setf(w_xt, 262, 1u32);
        assert_eq!(setf(w_xt, 65250, 2u32, [65u8, 66].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65251, 2u32, [-1i8, 2].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65252, 2u32, [10u16, 20].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65253, 2u32, [-3i16, 4].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65254, 2u32, [100u32, 200].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65255, 2u32, [-5i32, 6].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65256, 2u32, [1000u64, 2000].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65257, 2u32, [-9i64, 10].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65258, 2u32, [1.25f32, 2.5].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65259, 2u32, [3.5f64, 4.5].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65260, 2u32, [1.5f32, 2.5].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65261, 2u32, [-1.5f32, 2.5].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65262, 3u32, [67u8, 68, 0].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65263, c"hi".as_ptr()), 1);
        assert_eq!(setf(w_xt, 65264, 2u32, [8u32, 16].as_ptr()), 1);
        assert_eq!(setf(w_xt, 65265, 2u32, [8u64, 16].as_ptr()), 1);
        let mut px4 = [1u8, 2, 3, 4];
        assert_eq!(
            TIFFWriteEncodedStrip(w_xt, 0, px4.as_mut_ptr().cast(), 4),
            4
        );
        TIFFClose(w_xt);

        let xt_groups: &[(u32, u8, &[u32])] = &[
            (1, 1, &[65250, 65251, 65262, 65252, 65253]),
            (6, 1, &[65251, 65250, 65262, 65252]),
            (3, 1, &[65252, 65253, 65250, 65262, 65254, 65258]),
            (8, 1, &[65253, 65252, 65254]),
            (
                4,
                1,
                &[65254, 65264, 65255, 65252, 65250, 65256, 65265, 65258],
            ),
            (9, 1, &[65255, 65254, 65264, 65252, 65253, 65258]),
            (16, 1, &[65256, 65265, 65254, 65264, 65257, 65252, 65258]),
            (17, 1, &[65257, 65256, 65255, 65258]),
            (11, 1, &[65258, 65259, 65260, 65261, 65252, 65250]),
            (12, 1, &[65259, 65258, 65260, 65261, 65252]),
            (2, 0, &[65263, 65250, 65262, 65251, 65252]),
            (12, 0, &[65259, 65258, 65260, 65261, 65252, 65254, 65263]),
        ];
        for &(target_dt, pc, tags) in xt_groups {
            let r_xt = TIFFOpen(c_xt.as_ptr(), c"r".as_ptr());
            assert!(!r_xt.is_null());
            let nm = CString::new(format!("XT_{target_dt}_{pc}")).unwrap();
            let fis: Vec<TiffFieldInfo> = tags
                .iter()
                .map(|&tag| TiffFieldInfo {
                    field_tag: tag,
                    field_readcount: if pc == 1 || target_dt == 2 { -1 } else { 1 },
                    field_writecount: if pc == 1 || target_dt == 2 { -1 } else { 1 },
                    field_type: TiffDataTypeRaw(target_dt),
                    field_bit: 100,
                    field_oktochange: 1,
                    field_passcount: pc,
                    field_name: nm.as_ptr().cast_mut(),
                })
                .collect();
            assert_eq!(TIFFMergeFieldInfo(r_xt, fis.as_ptr(), fis.len() as u32), 0);
            for &tag in tags {
                if pc == 1 {
                    let mut cnt = 0u16;
                    let mut out_p: *const c_void = ptr::null();
                    let _ = getf(r_xt, tag, &raw mut cnt, &raw mut out_p);
                } else if target_dt == 2 {
                    let mut s_p: *const c_char = ptr::null();
                    let _ = getf(r_xt, tag, &raw mut s_p);
                } else {
                    let mut d_v = 0.0f64;
                    let _ = getf(r_xt, tag, &raw mut d_v);
                }
            }
            TIFFClose(r_xt);
        }
        let _ = std::fs::remove_file(&p_xt);

        // YCbCr + CIELab + Double/SRational/fallback colorimetry tags in `rgba_cabi`
        let (p_yc, c_yc) = temp_tif("w3b_s11_ycbcr_hdr");
        let w_yc = TIFFOpen(c_yc.as_ptr(), c"w".as_ptr());
        setf(w_yc, 256, 2u32);
        setf(w_yc, 257, 2u32);
        setf(w_yc, 258, 8u32);
        setf(w_yc, 277, 3u32);
        setf(w_yc, 262, 6u32); // PHOTOMETRIC_YCBCR
        setf(w_yc, 530, 1u32, 1u32);
        let yc_coeff = [0.299f32, 0.587, 0.114];
        setf(w_yc, 529, yc_coeff.as_ptr());
        let rbw = [0.0f32, 255.0, 128.0, 255.0, 128.0, 255.0];
        setf(w_yc, 532, rbw.as_ptr());
        let wp = [0.3127f32, 0.3290];
        setf(w_yc, 318, wp.as_ptr());
        let pc_rgb = [0.64f32, 0.33, 0.30, 0.60, 0.15, 0.06];
        setf(w_yc, 319, pc_rgb.as_ptr());
        let mut yc_px = [128u8; 12];
        TIFFWriteEncodedStrip(w_yc, 0, yc_px.as_mut_ptr().cast(), 12);
        TIFFClose(w_yc);
        let r_yc = TIFFOpen(c_yc.as_ptr(), c"r".as_ptr());
        let mut yc_out = [0u32; 4];
        assert_eq!(TIFFReadRGBAImage(r_yc, 2, 2, yc_out.as_mut_ptr(), 0), 1);
        TIFFClose(r_yc);
        let _ = std::fs::remove_file(&p_yc);

        // Raw crafted TIFF with DOUBLE (529), SRATIONAL (532), and ASCII fallback (318) for `tag_to_f32s`
        let (p_ryc, c_ryc) = temp_tif("w3b_s11_ycbcr_raw");
        let mut ryc = Vec::new();
        ryc.extend_from_slice(b"II*\0");
        ryc.extend_from_slice(&8u32.to_le_bytes()); // IFD @ 8
        let entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 2),           // Width
            (257, 4, 1, 2),           // Height
            (258, 3, 1, 8),           // BPS
            (262, 3, 1, 6),           // Photometric YCbCr
            (273, 4, 1, 1024),        // StripOffsets
            (277, 3, 1, 3),           // SPP
            (279, 4, 1, 12),          // StripByteCounts
            (318, 2, 4, 0x0064_6162), // WhitePoint ASCII "bad\0"
            (529, 12, 3, 512),        // YCbCrCoefficients DOUBLE @ 512
            (532, 10, 6, 600),        // ReferenceBlackWhite SRATIONAL @ 600
        ];
        ryc.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(t, ty, cnt, val) in entries {
            ryc.extend_from_slice(&t.to_le_bytes());
            ryc.extend_from_slice(&ty.to_le_bytes());
            ryc.extend_from_slice(&cnt.to_le_bytes());
            ryc.extend_from_slice(&val.to_le_bytes());
        }
        ryc.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        ryc.resize(512, 0);
        for d in [0.299f64, 0.587, 0.114] {
            ryc.extend_from_slice(&d.to_le_bytes());
        }
        ryc.resize(600, 0);
        for &(n, d) in &[
            (0i32, 1i32),
            (255, 1),
            (128, 1),
            (255, 1),
            (128, 1),
            (255, 1),
        ] {
            ryc.extend_from_slice(&n.to_le_bytes());
            ryc.extend_from_slice(&d.to_le_bytes());
        }
        ryc.resize(1024 + 12, 128);
        std::fs::write(&p_ryc, &ryc).unwrap();
        let r_ryc = TIFFOpen(c_ryc.as_ptr(), c"r".as_ptr());
        if !r_ryc.is_null() {
            let mut ryc_img = TiffRgbaImage::default();
            let mut ryc_em = [0 as c_char; 512];
            let _ = TIFFRGBAImageBegin(&raw mut ryc_img, r_ryc, 0, ryc_em.as_mut_ptr());
            TIFFRGBAImageEnd(&raw mut ryc_img);
            TIFFClose(r_ryc);
        }
        let _ = std::fs::remove_file(&p_ryc);

        TIFFPrintDirectory(ptr::null_mut(), (&raw mut emsg).cast::<CFile>(), 0);
    }
}

#[test]
fn gdal_rplus_strile_invalidation_regression() {
    let _guard = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let (path, cpath) = temp_tif("gdal_rplus_strile_invalidation");

    // Case A: Exact GDAL r+ skeleton -> TIFFGetField(STRIPBYTECOUNTS) -> TIFFWriteEncodedStrip -> TIFFFlush -> TIFFGetField(STRIPBYTECOUNTS).
    // SAFETY: Caller uses live TIFF handles and valid strip buffers matching image dimensions.
    unsafe {
        let w = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
        assert!(!w.is_null());
        assert_eq!(setf(w, 256, 8u32), 1); // IMAGEWIDTH
        assert_eq!(setf(w, 257, 4u32), 1); // IMAGELENGTH
        assert_eq!(setf(w, 258, 8u32), 1); // BITSPERSAMPLE
        assert_eq!(setf(w, 277, 1u32), 1); // SAMPLESPERPIXEL
        assert_eq!(setf(w, 259, 1u32), 1); // COMPRESSION_NONE
        assert_eq!(setf(w, 262, 1u32), 1); // PHOTOMETRIC_MINISBLACK
        assert_eq!(setf(w, 278, 4u32), 1); // ROWSPERSTRIP
        assert_eq!(TIFFWriteCheck(w, 0, c"test".as_ptr()), 1);
        assert_eq!(TIFFWriteDirectory(w), 1);
        TIFFClose(w);

        let rw = TIFFOpen(cpath.as_ptr(), c"r+".as_ptr());
        assert!(!rw.is_null());
        let mut sbc0: *const u64 = ptr::null();
        assert_eq!(getf(rw, 279, &raw mut sbc0), 1); // STRIPBYTECOUNTS
        assert!(!sbc0.is_null());
        assert_eq!(*sbc0, 0);
        let mut soff0: *const u64 = ptr::null();
        assert_eq!(getf(rw, 273, &raw mut soff0), 1); // STRIPOFFSETS
        assert!(!soff0.is_null());

        let mut payload = [0xA5u8; 32];
        assert_eq!(
            TIFFWriteEncodedStrip(rw, 0, payload.as_mut_ptr().cast(), 32),
            32
        );
        assert_eq!(TIFFFlush(rw), 1);

        let mut sbc1: *const u64 = ptr::null();
        assert_eq!(getf(rw, 279, &raw mut sbc1), 1);
        assert!(!sbc1.is_null());
        assert_eq!(*sbc1, 32);
        TIFFClose(rw);

        let r = TIFFOpen(cpath.as_ptr(), c"r".as_ptr());
        assert!(!r.is_null());
        let mut read_back = [0u8; 32];
        assert_eq!(
            TIFFReadEncodedStrip(r, 0, read_back.as_mut_ptr().cast(), 32),
            32
        );
        assert_eq!(read_back, [0xA5u8; 32]);
        TIFFClose(r);
    }

    // Case B: Compressed LZW strip growth after TIFFGetField + TIFFWriteEncodedStrip + TIFFFlushData.
    // SAFETY: Valid LZW strip write/flush/re-query sequence.
    unsafe {
        let w = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
        assert!(!w.is_null());
        assert_eq!(setf(w, 256, 32u32), 1);
        assert_eq!(setf(w, 257, 4u32), 1);
        assert_eq!(setf(w, 258, 8u32), 1);
        assert_eq!(setf(w, 277, 1u32), 1);
        assert_eq!(setf(w, 259, 5u32), 1); // LZW
        assert_eq!(setf(w, 262, 1u32), 1);
        assert_eq!(setf(w, 278, 4u32), 1);
        let mut zeros = [0x11u8; 128];
        assert_eq!(
            TIFFWriteEncodedStrip(w, 0, zeros.as_mut_ptr().cast(), 128),
            128
        );
        assert_eq!(TIFFFlush(w), 1);
        let mut sbc_small: *const u64 = ptr::null();
        assert_eq!(getf(w, 279, &raw mut sbc_small), 1);
        let len_small = *sbc_small;
        assert!(len_small > 0);

        let mut noisy: Vec<u8> = (0..128u32).map(|i| ((i * 73) ^ (i >> 1)) as u8).collect();
        assert_eq!(
            TIFFWriteEncodedStrip(w, 0, noisy.as_mut_ptr().cast(), 128),
            128
        );
        assert_eq!(TIFFFlushData(w), 1);
        let mut sbc_big: *const u64 = ptr::null();
        assert_eq!(getf(w, 279, &raw mut sbc_big), 1);
        let len_big = *sbc_big;
        assert_ne!(len_big, len_small);
        assert!(len_big > len_small);
        TIFFClose(w);

        let r = TIFFOpen(cpath.as_ptr(), c"r".as_ptr());
        assert!(!r.is_null());
        let mut out = vec![0u8; 128];
        assert_eq!(
            TIFFReadEncodedStrip(r, 0, out.as_mut_ptr().cast(), 128),
            128
        );
        assert_eq!(out, noisy);
        TIFFClose(r);
    }

    let _ = std::fs::remove_file(path);
}

#[test]
fn hot_scalar_cache_persample_and_tag_methods_fallback() {
    let _guard = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let getdf = get_field_def_fn();
    let (path, cpath) = temp_tif("hot_scalar_cache");

    // SAFETY: Caller supplies valid handles and stack pointers matching TIFF tags.
    unsafe {
        let tif = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
        assert!(!tif.is_null());

        // Absent vs defaulted before setting fields.
        let mut width = 999u32;
        assert_eq!(getf(tif, 256, &raw mut width), 0); // IMAGEWIDTH
        assert_eq!(getdf(tif, 256, &raw mut width), 0);
        let mut orient = 0u16;
        assert_eq!(getf(tif, 274, &raw mut orient), 0); // ORIENTATION
        assert_eq!(getdf(tif, 274, &raw mut orient), 1);
        assert_eq!(orient, 1);
        let mut rps = 0u32;
        assert_eq!(getdf(tif, 278, &raw mut rps), 1); // ROWSPERSTRIP default u32::MAX
        assert_eq!(rps, u32::MAX);

        // Explicit set + HotScalarCache hit + unset invalidation.
        assert_eq!(setf(tif, 256, 64u32), 1);
        assert_eq!(setf(tif, 257, 16u32), 1);
        assert_eq!(setf(tif, 274, 6u32), 1);
        assert_eq!(getf(tif, 256, &raw mut width), 1);
        assert_eq!(width, 64);
        assert_eq!(getf(tif, 274, &raw mut orient), 1);
        assert_eq!(orient, 6);
        assert_eq!(TIFFUnsetField(tif, 274), 1);
        assert_eq!(getf(tif, 274, &raw mut orient), 0);
        assert_eq!(getdf(tif, 274, &raw mut orient), 1);
        assert_eq!(orient, 1);

        // PREDICTOR absent default under COMPRESSION_NONE (no default) vs LZW (default 1).
        let mut pred = 99u16;
        assert_eq!(setf(tif, 259, 1u32), 1);
        assert_eq!(getdf(tif, 317, &raw mut pred), 0); // PREDICTOR
        assert_eq!(setf(tif, 259, 5u32), 1); // LZW
        assert_eq!(getdf(tif, 317, &raw mut pred), 1);
        assert_eq!(pred, 1);
        assert_eq!(setf(tif, 317, 2u32), 1);
        assert_eq!(getf(tif, 317, &raw mut pred), 1);
        assert_eq!(pred, 2);

        // PERSAMPLE_MULTI (1) -> PERSAMPLE_MERGED (0) -> TIFFUnsetField(PERSAMPLE) bypass + reset.
        // Only SMINSAMPLEVALUE (340) / SMAXSAMPLEVALUE (341) become per-sample double*;
        // BITSPERSAMPLE (258) stays scalar uint16_t on both Set and Get.
        assert_eq!(setf(tif, 277, 3u32), 1); // SAMPLESPERPIXEL=3
        assert_eq!(setf(tif, 258, 8u32), 1); // BITSPERSAMPLE=8
        assert_eq!(setf(tif, 65563, 1u32), 1); // TIFFTAG_PERSAMPLE = PERSAMPLE_MULTI
        assert_eq!(setf(tif, 258, 16u32), 1);
        let mut bps_multi_scalar = 0u16;
        assert_eq!(getf(tif, 258, &raw mut bps_multi_scalar), 1);
        assert_eq!(bps_multi_scalar, 16);
        let smin_arr = [1.0f64, 2.5, 3.25];
        assert_eq!(setf(tif, 340, smin_arr.as_ptr()), 1);
        let mut smin_out: *const f64 = ptr::null();
        assert_eq!(getf(tif, 340, &raw mut smin_out), 1);
        assert!(!smin_out.is_null());
        assert_eq!(
            (*smin_out, *smin_out.add(1), *smin_out.add(2)),
            (1.0, 2.5, 3.25)
        );

        assert_eq!(setf(tif, 65563, 0u32), 1); // PERSAMPLE_MERGED
        assert_eq!(setf(tif, 258, 12u32), 1);
        let mut bps_scalar = 0u16;
        assert_eq!(getf(tif, 258, &raw mut bps_scalar), 1);
        assert_eq!(bps_scalar, 12);
        let mut smin_scalar = 0.0f64;
        assert_eq!(getf(tif, 340, &raw mut smin_scalar), 1);
        assert!((smin_scalar - 1.0).abs() < 1e-12);

        assert_eq!(setf(tif, 65563, 1u32), 1);
        assert_eq!(TIFFUnsetField(tif, 65563), 1);
        let mut bps_scalar2 = 0u16;
        assert_eq!(getf(tif, 258, &raw mut bps_scalar2), 1);
        assert_eq!(bps_scalar2, 12);

        // TIFFFreeDirectory / TIFFCreateDirectory clear cached hot scalars.
        assert_eq!(setf(tif, 256, 32u32), 1);
        TIFFFreeDirectory(tif);
        assert_eq!(TIFFCreateDirectory(tif), 0);
        assert_eq!(getf(tif, 256, &raw mut width), 0);

        // Custom TIFFTagMethods vgetfield fallback when returning 0 in TIFFGetFieldDefaulted.
        {
            static CUSTOM_VGET_HITS: AtomicUsize = AtomicUsize::new(0);
            unsafe extern "C" fn custom_vget_zero_local(
                _tif: *mut Tiff,
                _tag: u32,
                _ap: TiffVaList,
            ) -> c_int {
                CUSTOM_VGET_HITS.fetch_add(1, Ordering::Relaxed);
                0
            }
            CUSTOM_VGET_HITS.store(0, Ordering::Relaxed);
            let tm = TIFFAccessTagMethods(tif);
            let orig_vg = (*tm).vgetfield;
            (*tm).vgetfield = Some(custom_vget_zero_local);
            let mut ori2 = 0u16;
            assert_eq!(getdf(tif, 274, &raw mut ori2), 1);
            assert_eq!(ori2, 1);
            assert!(CUSTOM_VGET_HITS.load(Ordering::Relaxed) >= 1);
            (*tm).vgetfield = orig_vg;
        }

        // TIFFMergeFieldInfo sets has_custom_override and falls through cleanly.
        let custom_name = CString::new("CustomHotBypass").unwrap();
        let info = [TiffFieldInfo {
            field_tag: 65011,
            field_readcount: 1,
            field_writecount: 1,
            field_type: TiffDataTypeRaw(4),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: custom_name.as_ptr(),
        }];
        assert_eq!(TIFFMergeFieldInfo(tif, info.as_ptr(), 1), 0);
        assert_eq!(setf(tif, 256, 48u32), 1);
        assert_eq!(getf(tif, 256, &raw mut width), 1);
        assert_eq!(width, 48);

        TIFFCleanup(tif);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn direct_strip_and_gray1_fast_path_coverage() {
    let _guard = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let (p_strip, cp_strip) = temp_tif("direct_strip_contig");
    let (p_sep, cp_sep) = temp_tif("direct_strip_sep");
    let (p_g1, cp_g1) = temp_tif("direct_gray1");
    let (p_trunc, cp_trunc) = temp_tif("direct_gray1_trunc");

    // 1. Contig NONE mmap DirectStripCache hits + fallbacks (size==0, short size, OOB strip).
    // SAFETY: Caller supplies valid TIFF handles and pixel buffers matching dimensions.
    unsafe {
        let w = TIFFOpen(cp_strip.as_ptr(), c"w".as_ptr());
        assert!(!w.is_null());
        assert_eq!(setf(w, 256, 4u32), 1); // width
        assert_eq!(setf(w, 257, 5u32), 1); // height (rps=2 -> 3 strips: 2, 2, 1 rows)
        assert_eq!(setf(w, 258, 8u32), 1);
        assert_eq!(setf(w, 277, 3u32), 1);
        assert_eq!(setf(w, 259, 1u32), 1); // NONE
        assert_eq!(setf(w, 262, 2u32), 1); // RGB
        assert_eq!(setf(w, 284, 1u32), 1); // CONTIG
        assert_eq!(setf(w, 278, 2u32), 1); // ROWSPERSTRIP
        let src: Vec<u8> = (0u8..60).collect(); // 5 * 4 * 3 = 60 bytes
        assert_eq!(
            TIFFWriteEncodedStrip(w, 0, src[0..24].as_ptr().cast_mut().cast(), 24),
            24
        );
        assert_eq!(
            TIFFWriteEncodedStrip(w, 1, src[24..48].as_ptr().cast_mut().cast(), 24),
            24
        );
        assert_eq!(
            TIFFWriteEncodedStrip(w, 2, src[48..60].as_ptr().cast_mut().cast(), 12),
            12
        );
        TIFFClose(w);

        let r = TIFFOpen(cp_strip.as_ptr(), c"r".as_ptr());
        assert!(!r.is_null());
        let mut raw_buf = [0u8; 24];
        assert_eq!(TIFFReadRawStrip(r, 0, raw_buf.as_mut_ptr().cast(), -1), 24);
        assert_eq!(raw_buf, src[0..24]);
        assert_eq!(TIFFCurrentStrip(r), 0);
        // Zero size -> -1, OOB strip -> -1 fallback
        assert_eq!(TIFFReadRawStrip(r, 1, raw_buf.as_mut_ptr().cast(), 0), -1);
        assert_eq!(TIFFReadRawStrip(r, 99, raw_buf.as_mut_ptr().cast(), 24), -1);

        // Full strip reads via direct mmap path (including trailing partial strip 2)
        let mut enc_buf = [0u8; 24];
        assert_eq!(
            TIFFReadEncodedStrip(r, 1, enc_buf.as_mut_ptr().cast(), -1),
            24
        );
        assert_eq!(enc_buf, src[24..48]);
        assert_eq!(TIFFCurrentStrip(r), 1);
        let mut tail_buf = [0u8; 12];
        assert_eq!(
            TIFFReadEncodedStrip(r, 2, tail_buf.as_mut_ptr().cast(), 12),
            12
        );
        assert_eq!(tail_buf, src[48..60]);
        // Short buffer falls back to scratch_buf decode path
        let mut short_buf = [0u8; 4];
        assert_eq!(
            TIFFReadEncodedStrip(r, 0, short_buf.as_mut_ptr().cast(), 4),
            4
        );
        assert_eq!(short_buf, src[0..4]);

        // Scanline reads via direct mmap path + TIFFCurrentRow
        let mut row_buf = [0u8; 12];
        for row in 0..5u32 {
            assert_eq!(TIFFReadScanline(r, row_buf.as_mut_ptr().cast(), row, 0), 1);
            assert_eq!(row_buf, src[(row as usize) * 12..(row as usize + 1) * 12]);
            assert_eq!(TIFFCurrentRow(r), row + 1);
            assert_eq!(TIFFCurrentStrip(r), row / 2);
        }
        // Warm HotScalarCache hit path via TIFFGetFieldDefaulted on open read handle
        let mut ori = 0u16;
        let getdf = get_field_def_fn();
        assert_eq!(getdf(r, 274, &raw mut ori), 1);
        assert_eq!(getdf(r, 274, &raw mut ori), 1);
        assert_eq!(ori, 1);
        let mut w_q = 0u32;
        assert_eq!(getf(r, 256, &raw mut w_q), 1);
        assert_eq!(getf(r, 256, &raw mut w_q), 1);
        assert_eq!(w_q, 4);
        TIFFClose(r);
    }

    // 2. PlanarConfig=2 (Separate) scanline + strip direct mmap reads
    // SAFETY: Valid separate-planar write and read sequence.
    unsafe {
        let w = TIFFOpen(cp_sep.as_ptr(), c"w".as_ptr());
        assert!(!w.is_null());
        assert_eq!(setf(w, 256, 3u32), 1);
        assert_eq!(setf(w, 257, 2u32), 1);
        assert_eq!(setf(w, 258, 8u32), 1);
        assert_eq!(setf(w, 277, 2u32), 1); // 2 planes
        assert_eq!(setf(w, 259, 1u32), 1);
        assert_eq!(setf(w, 262, 1u32), 1);
        assert_eq!(setf(w, 284, 2u32), 1); // SEPARATE
        assert_eq!(setf(w, 278, 2u32), 1);
        let p0 = [10u8, 11, 12, 20, 21, 22];
        let p1 = [30u8, 31, 32, 40, 41, 42];
        assert_eq!(
            TIFFWriteEncodedStrip(w, 0, p0.as_ptr().cast_mut().cast(), 6),
            6
        );
        assert_eq!(
            TIFFWriteEncodedStrip(w, 1, p1.as_ptr().cast_mut().cast(), 6),
            6
        );
        TIFFClose(w);

        let r = TIFFOpen(cp_sep.as_ptr(), c"r".as_ptr());
        assert!(!r.is_null());
        let mut rbuf = [0u8; 3];
        assert_eq!(TIFFReadScanline(r, rbuf.as_mut_ptr().cast(), 1, 1), 1);
        assert_eq!(rbuf, [40u8, 41, 42]);
        assert_eq!(TIFFCurrentStrip(r), 1);
        assert_eq!(TIFFCurrentRow(r), 2);
        TIFFClose(r);
    }

    // 3. Direct 1-bit grayscale RGBA LUT path: non-multiple-of-8 width (w=13, h=3, rps=2),
    // MinIsBlack + MinIsWhite, TopLeft + BotLeft orientation flip.
    // SAFETY: Valid 1-bit TIFF images and caller ABGR buffers.
    unsafe {
        // w=13 -> row_bytes=2, h=3, rps=2 -> 2 strips (4 bytes, 2 bytes)
        let row0 = [0b1010_0000u8, 0b1000_0000u8]; // bits: 1,0,1,0,0,0,0,0, 1,0,0,0,0
        let row1 = [0b0100_0000u8, 0b0000_1000u8]; // bits: 0,1,0,0,0,0,0,0, 0,0,0,0,1
        let row2 = [0b1111_1111u8, 0b1111_1000u8]; // all 1s
        for (photo, black, white) in [
            (1u32, 0xFF00_0000u32, 0xFFFF_FFFFu32), // MinIsBlack
            (0u32, 0xFFFF_FFFFu32, 0xFF00_0000u32), // MinIsWhite
        ] {
            let w = TIFFOpen(cp_g1.as_ptr(), c"w".as_ptr());
            assert!(!w.is_null());
            assert_eq!(setf(w, 256, 13u32), 1);
            assert_eq!(setf(w, 257, 3u32), 1);
            assert_eq!(setf(w, 258, 1u32), 1);
            assert_eq!(setf(w, 277, 1u32), 1);
            assert_eq!(setf(w, 259, 1u32), 1);
            assert_eq!(setf(w, 262, photo), 1);
            assert_eq!(setf(w, 274, 1u32), 1); // ORIENTATION_TOPLEFT
            assert_eq!(setf(w, 278, 2u32), 1);
            let s0 = [row0[0], row0[1], row1[0], row1[1]];
            let s1 = [row2[0], row2[1]];
            assert_eq!(
                TIFFWriteEncodedStrip(w, 0, s0.as_ptr().cast_mut().cast(), 4),
                4
            );
            assert_eq!(
                TIFFWriteEncodedStrip(w, 1, s1.as_ptr().cast_mut().cast(), 2),
                2
            );
            TIFFClose(w);

            let r = TIFFOpen(cp_g1.as_ptr(), c"r".as_ptr());
            assert!(!r.is_null());
            let mut raster_tl = vec![0u32; 13 * 3];
            assert_eq!(
                TIFFReadRGBAImageOriented(r, 13, 3, raster_tl.as_mut_ptr(), 1, 1),
                1
            );
            assert_eq!(raster_tl[0], white);
            assert_eq!(raster_tl[1], black);
            assert_eq!(raster_tl[2], white);
            assert_eq!(raster_tl[8], white); // remainder tail bit 8 == 1
            assert_eq!(raster_tl[13 + 12], white); // row1 tail bit 12 == 1
            assert!(raster_tl[26..39].iter().all(|&px| px == white));

            let mut raster_bl = vec![0u32; 13 * 3];
            assert_eq!(
                TIFFReadRGBAImageOriented(r, 13, 3, raster_bl.as_mut_ptr(), 4, 1),
                1
            );
            assert_eq!(&raster_bl[0..13], &raster_tl[26..39]);
            assert_eq!(&raster_bl[26..39], &raster_tl[0..13]);

            // Exercise fallback gates inside try_direct_gray1_rgba (wrong width, unsupported orient, zero-size reads).
            let mut tmp_rt = vec![0u32; 13 * 3];
            assert_eq!(
                TIFFReadRGBAImageOriented(r, 13, 3, tmp_rt.as_mut_ptr(), 6, 1),
                1
            );
            let mut tmp_small = vec![0u32; 12 * 3];
            assert_eq!(
                TIFFReadRGBAImageOriented(r, 12, 3, tmp_small.as_mut_ptr(), 1, 1),
                1
            );
            assert_eq!(
                TIFFReadEncodedStrip(r, 99, tmp_small.as_mut_ptr().cast(), -1),
                -1
            );
            assert_eq!(
                TIFFReadRawStrip(r, 99, tmp_small.as_mut_ptr().cast(), -1),
                -1
            );
            assert_eq!(
                TIFFReadScanline(r, tmp_small.as_mut_ptr().cast(), 99, 0),
                -1
            );
            assert_eq!(
                TIFFReadEncodedStrip(r, 0, tmp_small.as_mut_ptr().cast(), 0),
                0
            );
            assert_eq!(TIFFReadRawStrip(r, 0, tmp_small.as_mut_ptr().cast(), 0), -1);
            TIFFClose(r);
        }

        // Also cover RGB8 non-1bit fallback gate in try_direct_gray1_rgba + MinIsWhite even-byte fast Gray1.
        {
            let r_rgb = TIFFOpen(cp_strip.as_ptr(), c"r".as_ptr());
            assert!(!r_rgb.is_null());
            let mut dst_rgb = vec![0u32; 4 * 5];
            assert_eq!(
                TIFFReadRGBAImageOriented(r_rgb, 4, 5, dst_rgb.as_mut_ptr(), 1, 1),
                1
            );
            TIFFClose(r_rgb);

            let p_mw = std::env::temp_dir().join(format!("cabi_ds_mw_{}.tif", std::process::id()));
            let cp_mw = CString::new(p_mw.to_str().unwrap()).unwrap();
            let w_mw = TIFFOpen(cp_mw.as_ptr(), c"w".as_ptr());
            assert!(!w_mw.is_null());
            assert_eq!(setf(w_mw, 256, 16u32), 1);
            assert_eq!(setf(w_mw, 257, 2u32), 1);
            assert_eq!(setf(w_mw, 258, 1u32), 1);
            assert_eq!(setf(w_mw, 277, 1u32), 1);
            assert_eq!(setf(w_mw, 262, 0u32), 1); // MinIsWhite
            assert_eq!(setf(w_mw, 259, 1u32), 1);
            assert_eq!(setf(w_mw, 284, 1u32), 1);
            assert_eq!(setf(w_mw, 278, 2u32), 1);
            let mut row = [0x80u8, 0x01u8];
            assert_eq!(TIFFWriteScanline(w_mw, row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteScanline(w_mw, row.as_mut_ptr().cast(), 1, 0), 1);
            TIFFClose(w_mw);

            let r_mw = TIFFOpen(cp_mw.as_ptr(), c"r".as_ptr());
            assert!(!r_mw.is_null());
            let mut dst_mw = vec![0u32; 16 * 2];
            assert_eq!(
                TIFFReadRGBAImageOriented(r_mw, 16, 2, dst_mw.as_mut_ptr(), 1, 1),
                1
            );
            assert_eq!(dst_mw[0], 0xFF00_0000u32);
            assert_eq!(dst_mw[15], 0xFF00_0000u32);
            assert_eq!(dst_mw[1], 0xFFFF_FFFFu32);
            TIFFClose(r_mw);

            // Cover non-0/1 photometric and non-1/4 orientation fallback gates on mapped 1-bit TIFFs.
            let r_o2 = TIFFOpen(cp_mw.as_ptr(), c"r+".as_ptr());
            assert!(!r_o2.is_null());
            assert_eq!(setf(r_o2, 274, 2u32), 1); // ORIENTATION_TOPRIGHT
            TIFFClose(r_o2);
            let r_o2_r = TIFFOpen(cp_mw.as_ptr(), c"r".as_ptr());
            assert!(!r_o2_r.is_null());
            assert_eq!(
                TIFFReadRGBAImageOriented(r_o2_r, 16, 2, dst_mw.as_mut_ptr(), 1, 1),
                1
            );
            TIFFClose(r_o2_r);

            let p_pal1 =
                std::env::temp_dir().join(format!("cabi_ds_pal1_{}.tif", std::process::id()));
            let cp_pal1 = CString::new(p_pal1.to_str().unwrap()).unwrap();
            let w_pal1 = TIFFOpen(cp_pal1.as_ptr(), c"w".as_ptr());
            assert!(!w_pal1.is_null());
            assert_eq!(setf(w_pal1, 256, 16u32), 1);
            assert_eq!(setf(w_pal1, 257, 2u32), 1);
            assert_eq!(setf(w_pal1, 258, 1u32), 1);
            assert_eq!(setf(w_pal1, 277, 1u32), 1);
            assert_eq!(setf(w_pal1, 262, 3u32), 1); // Palette
            assert_eq!(setf(w_pal1, 259, 1u32), 1);
            assert_eq!(setf(w_pal1, 284, 1u32), 1);
            assert_eq!(setf(w_pal1, 278, 2u32), 1);
            let pal = [0u16, 65535, 0, 65535, 0, 65535];
            let set_cmap: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
            assert_eq!(
                set_cmap(
                    w_pal1,
                    320,
                    pal.as_ptr(),
                    pal[2..].as_ptr(),
                    pal[4..].as_ptr()
                ),
                1
            );
            assert_eq!(TIFFWriteScanline(w_pal1, row.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFWriteScanline(w_pal1, row.as_mut_ptr().cast(), 1, 0), 1);
            TIFFClose(w_pal1);
            let r_pal1 = TIFFOpen(cp_pal1.as_ptr(), c"r".as_ptr());
            assert!(!r_pal1.is_null());
            assert_eq!(
                TIFFReadRGBAImageOriented(r_pal1, 16, 2, dst_mw.as_mut_ptr(), 1, 1),
                1
            );
            TIFFClose(r_pal1);
            let _ = std::fs::remove_file(&p_pal1);
            let _ = std::fs::remove_file(&p_mw);
        }

        // Truncated 1-bit strip falls back to libtiff-core error reporting (stop=1 -> returns 0)
        let mut trunc_tif = Vec::new();
        trunc_tif.extend_from_slice(b"II*\0");
        trunc_tif.extend_from_slice(&8u32.to_le_bytes());
        let entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 16),  // Width
            (257, 4, 1, 2),   // Height
            (258, 3, 1, 1),   // BPS=1
            (259, 3, 1, 1),   // NONE
            (262, 3, 1, 1),   // MinIsBlack
            (273, 4, 1, 200), // StripOffsets past short EOF
            (277, 3, 1, 1),   // SPP
            (278, 4, 1, 2),   // RPS
            (279, 4, 1, 1),   // StripByteCounts too short (1 < 4)
        ];
        trunc_tif.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(t, ty, cnt, val) in entries {
            trunc_tif.extend_from_slice(&t.to_le_bytes());
            trunc_tif.extend_from_slice(&ty.to_le_bytes());
            trunc_tif.extend_from_slice(&cnt.to_le_bytes());
            trunc_tif.extend_from_slice(&val.to_le_bytes());
        }
        trunc_tif.extend_from_slice(&0u32.to_le_bytes());
        trunc_tif.resize(201, 0);
        std::fs::write(&p_trunc, &trunc_tif).unwrap();
        let rt = TIFFOpen(cp_trunc.as_ptr(), c"r".as_ptr());
        if !rt.is_null() {
            let mut dst = vec![0u32; 16 * 2];
            assert_eq!(
                TIFFReadRGBAImageOriented(rt, 16, 2, dst.as_mut_ptr(), 1, 1),
                0
            );
            TIFFClose(rt);
        }

        // Invalid Photometric/PlanarConfig/SampleFormat/FillOrder error gates in TIFFRGBAImageOK.
        for bad_tag in [(262u16, 99u32), (284, 9), (339, 9), (266, 9)] {
            let mut raw = Vec::new();
            let mut es = vec![
                (256u16, 4u16, 1u32, 4u32),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 160),
                (277, 3, 1, 1),
                (278, 4, 1, 2),
                (279, 4, 1, 8),
                (284, 3, 1, 1),
            ];
            if let Some(slot) = es.iter_mut().find(|e| e.0 == bad_tag.0) {
                slot.3 = bad_tag.1;
            } else {
                es.push((bad_tag.0, 3, 1, bad_tag.1));
            }
            es.sort_by_key(|e| e.0);
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            raw.extend_from_slice(&(es.len() as u16).to_le_bytes());
            for (t, ty, cnt, val) in es {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            raw.resize(180, 0);
            let p_bad = std::env::temp_dir().join(format!(
                "cabi_rgba_bad_{}_{}.tif",
                bad_tag.0,
                std::process::id()
            ));
            std::fs::write(&p_bad, &raw).unwrap();
            let cp_bad = CString::new(p_bad.to_str().unwrap()).unwrap();
            let r_bad = TIFFOpen(cp_bad.as_ptr(), c"r".as_ptr());
            if !r_bad.is_null() {
                let mut emsg = [0 as std::ffi::c_char; 1024];
                assert_eq!(TIFFRGBAImageOK(r_bad, emsg.as_mut_ptr()), 0);
                TIFFClose(r_bad);
            }
            let _ = std::fs::remove_file(&p_bad);
        }
    }

    for p in [p_strip, p_sep, p_g1, p_trunc] {
        let _ = std::fs::remove_file(p);
    }

    // Cover swab_bitrev empty/overflow early returns (checked_mul & > isize::MAX guards).
    // SAFETY: `TIFFSwabArrayOfShort`/`Long` validate length overflow before dereferencing pointers.
    unsafe {
        let mut short_buf = [0x1234u16];
        let mut long_buf = [0x1234_5678u32];
        TIFFSwabArrayOfShort(short_buf.as_mut_ptr(), 0);
        TIFFSwabArrayOfShort(short_buf.as_mut_ptr(), isize::MAX);
        TIFFSwabArrayOfLong(long_buf.as_mut_ptr(), isize::MAX);
    }
}

#[test]
fn wave3b_cabi_fields_and_raster_branch_coverage() {
    static FAX_HITS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn custom_fax_fill_cb(
        dst: *mut u8,
        runs: *const u32,
        eruns: *const u32,
        lastx: u32,
    ) {
        FAX_HITS.fetch_add(1, Ordering::Relaxed);
        if !dst.is_null() && !runs.is_null() && !eruns.is_null() && lastx > 0 {
            // SAFETY: Test-only callback zeroes output row buffer for `lastx.div_ceil(8)` bytes.
            unsafe { ptr::write_bytes(dst, 0xFF, (lastx as usize).div_ceil(8)) };
        }
    }

    static LOCAL_EXT_HITS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn local_tag_extender(_tif: *mut Tiff) {
        LOCAL_EXT_HITS.fetch_add(1, Ordering::Relaxed);
    }

    let _guard = lock_hooks();
    let setf = set_field_fn();
    let getf = get_field_fn();
    let getdf = get_field_def_fn();

    let (p_g4, cp_g4) = temp_tif("w3b_fax_fill");
    let (p_ovr, cp_ovr) = temp_tif("w3b_scan_ovf");

    // 1. Custom FAXFILLFUNC trampoline during real CCITT G4 strip decoding + extender + custom tags.
    // SAFETY: Valid TIFF handles and stack buffers.
    unsafe {
        let prev_ext = TIFFSetTagExtender(Some(local_tag_extender));
        let tw = TIFFOpen(cp_g4.as_ptr(), c"w".as_ptr());
        assert!(!tw.is_null());
        assert!(LOCAL_EXT_HITS.load(Ordering::Relaxed) >= 1);
        assert_eq!(setf(tw, 256, 16u32), 1); // ImageWidth
        assert_eq!(setf(tw, 257, 2u32), 1); // ImageLength
        assert_eq!(setf(tw, 258, 1u32), 1); // BitsPerSample
        assert_eq!(setf(tw, 277, 1u32), 1); // SamplesPerPixel
        assert_eq!(setf(tw, 259, 4u32), 1); // CCITT Group 4
        assert_eq!(setf(tw, 262, 0u32), 1); // MinIsWhite
        assert_eq!(setf(tw, 284, 1u32), 1); // Contig
        assert_eq!(setf(tw, 278, 2u32), 1); // RowsPerStrip
        let mut rows = [0xAAu8, 0x55u8, 0xF0u8, 0x0Fu8];
        assert!(TIFFWriteEncodedStrip(tw, 0, rows.as_mut_ptr().cast(), 4) > 0);
        TIFFClose(tw);
        TIFFSetTagExtender(prev_ext);

        let tr = TIFFOpen(cp_g4.as_ptr(), c"r".as_ptr());
        assert!(!tr.is_null());
        assert_eq!(setf(tr, 65540, custom_fax_fill_cb as *const c_void), 1);
        let mut out = [0u8; 8];
        FAX_HITS.store(0, Ordering::Relaxed);
        assert_eq!(TIFFReadEncodedStrip(tr, 0, out.as_mut_ptr().cast(), 4), 4);
        assert_eq!(TIFFReadRawStrip(tr, 0, out.as_mut_ptr().cast(), 0), -1);
        assert_eq!(TIFFReadEXIFDirectory(tr, 0), 0);
        assert!(FAX_HITS.load(Ordering::Relaxed) >= 1);
        assert_eq!(setf(tr, 65540, ptr::null::<c_void>()), 1);
        assert_eq!(TIFFReadEncodedStrip(tr, 0, out.as_mut_ptr().cast(), 4), 4);
        TIFFClose(tr);

        // 2. Scanline overflow (`ImageWidth = 0x7FFF_FFFF, SamplesPerPixel = 4`) -> `scanline_size()` Err -> -1,
        //    plus SByte/SShort/Double custom fields + PERSAMPLE arrays + vgetfield hook fallback.
        let tovr = TIFFOpen(cp_ovr.as_ptr(), c"w".as_ptr());
        assert!(!tovr.is_null());
        let nm_sb = CString::new("W3bSByteArr").unwrap();
        let nm_ss = CString::new("W3bSShort").unwrap();
        let nm_sl = CString::new("W3bSLong").unwrap();
        let nm_db = CString::new("W3bDouble").unwrap();
        let cinfo = [
            TiffFieldInfo {
                field_tag: 65101,
                field_readcount: 2,
                field_writecount: 2,
                field_type: TiffDataTypeRaw(6), // SBYTE
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: nm_sb.as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65102,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(8), // SSHORT
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: nm_ss.as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65103,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(9), // SLONG
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: nm_sl.as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65104,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(12), // DOUBLE
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: nm_db.as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(tovr, cinfo.as_ptr(), 4), 0);
        let sb_vals: [i8; 2] = [-5, 12];
        assert_eq!(setf(tovr, 65101, sb_vals.as_ptr()), 1);
        assert_eq!(setf(tovr, 65102, -42i32), 1);
        assert_eq!(setf(tovr, 65103, -123_456i32), 1);
        assert_eq!(setf(tovr, 65104, 3.25f64), 1);
        let mut sb_out: *mut i8 = ptr::null_mut();
        assert_eq!(getf(tovr, 65101, &raw mut sb_out), 1);
        assert!(!sb_out.is_null());

        // PERSAMPLE short & double scalar/per-sample arrays.
        assert_eq!(setf(tovr, 258, 8u32), 1);
        assert_eq!(setf(tovr, 277, 4u32), 1);
        assert_eq!(setf(tovr, 65563, 1u32), 1); // TIFFTAG_PERSAMPLE = PERSAMPLE_MULTI
        let ps_f64 = [0.0f64, 0.0, 0.0, 0.0];
        assert_eq!(setf(tovr, 340, ps_f64.as_ptr()), 1); // SMinSampleValue
        assert_eq!(setf(tovr, 341, ps_f64.as_ptr()), 1);
        assert_eq!(setf(tovr, 280, 0u32), 1); // MinSampleValue remains scalar uint16_t
        assert_eq!(setf(tovr, 258, 8u32), 1); // BitsPerSample remains scalar uint16_t
        assert_eq!(setf(tovr, 339, 1u32), 1); // SampleFormat remains scalar uint16_t
        let mut got_bps = 0u16;
        assert_eq!(getf(tovr, 258, &raw mut got_bps), 1);
        assert_eq!(got_bps, 8);
        assert_eq!(setf(tovr, 65563, 0u32), 1); // PERSAMPLE_MERGED

        // Trigger `scanline_size()` Err in both TIFFReadScanline & TIFFWriteScanline.
        assert_eq!(setf(tovr, 256, 0x7FFF_FFFFu32), 1);
        let mut scratch = [0u8; 8];
        assert_eq!(
            TIFFReadScanline(tovr, scratch.as_mut_ptr().cast(), 0, 0),
            -1
        );
        assert_eq!(
            TIFFWriteScanline(tovr, scratch.as_mut_ptr().cast(), 0, 0),
            -1
        );

        let mut ori = 0u16;
        assert_eq!(getdf(tovr, 274, &raw mut ori), 1);
        TIFFCleanup(tovr);
    }
    let _ = std::fs::remove_file(p_g4);
    let _ = std::fs::remove_file(p_ovr);
}

#[test]
fn w3b2_fields_persample_hotset_and_merge_field_info_coverage() {
    use std::ffi::{CString, c_int, c_void};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static PUT_HITS: AtomicUsize = AtomicUsize::new(0);
    // SAFETY: Dummy fax fill callback for `COMPRESSION` + `FAXFILLFUNC` guard coverage.
    unsafe extern "C" fn fax_noop(_buf: *mut u8, _runs: *mut u32, _erun: *mut u32, _lastx: u32) {
        PUT_HITS.fetch_add(1, Ordering::Relaxed);
    }

    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    let mk = |tag: &str| {
        let p = std::env::temp_dir().join(format!("cabi_w3b2_f_{tag}_{}.tif", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let c = CString::new(p.to_str().unwrap()).unwrap();
        (p, c)
    };
    let (p_ps, c_ps) = mk("ps");
    let (p_tight, c_tight) = mk("tight");
    let (p_raw, c_raw) = mk("raw");
    let (p_c0, c_c0) = mk("c0");

    // SAFETY: Valid C ABI calls and owned buffers throughout.
    unsafe {
        let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
        let getf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFGetField);
        // 1. Hot scalar short-circuit + FAXFILLFUNC + PERSAMPLE_MULTI scalar vs SMin/SMax + G4 max ratio + SetCompressionScheme.
        let w = TIFFOpen(c_ps.as_ptr(), c"w".as_ptr());
        assert!(!w.is_null());
        assert_eq!(setf(w, 256, 512u32), 1);
        assert_eq!(setf(w, 256, 512u32), 1); // hot_set_eligible unchanged short-circuit
        assert_eq!(setf(w, 257, 2u32), 1);
        assert_eq!(setf(w, 277, 1u32), 1); // spp=1 first for 1143 coverage
        assert_eq!(setf(w, 65563, 1u32), 1); // TIFFTAG_PERSAMPLE = PERSAMPLE_MULTI
        assert_eq!(setf(w, 258, 8u32), 1); // spp==1 scalar u16 path
        assert_eq!(setf(w, 277, 4u32), 1); // now spp=4
        assert_eq!(setf(w, 258, 8u32), 1); // spp>1 replicates internally, stays scalar C ABI
        assert_eq!(setf(w, 280, 0u32), 1); // MinSampleValue stays scalar u16
        assert_eq!(setf(w, 281, 255u32), 1); // MaxSampleValue stays scalar u16
        assert_eq!(setf(w, 339, 1u32), 1); // SampleFormat stays scalar u16
        assert_eq!(setf(w, 262, 2u32), 1);
        assert_eq!(setf(w, 266, 1u32), 1);
        assert_eq!(setf(w, 284, 1u32), 1);
        assert_eq!(setf(w, 278, 2u32), 1);

        // SMinSampleValue (340) / SMaxSampleValue (341): scalar under PERSAMPLE_MERGED, pointer-to-spp under PERSAMPLE_MULTI
        assert_eq!(setf(w, 65563, 0u32), 1);
        assert_eq!(setf(w, 340, 1.5f64), 1);
        assert_eq!(setf(w, 341, 200.5f64), 1);
        assert_eq!(setf(w, 65563, 1u32), 1);
        let smin_arr = [1.0f64, 2.0, 3.0, 4.0];
        let smax_arr = [10.0f64, 20.0, 30.0, 40.0];
        assert_eq!(setf(w, 340, smin_arr.as_ptr()), 1);
        assert_eq!(setf(w, 341, smax_arr.as_ptr()), 1);

        let mut bps_out = 0u16;
        assert_eq!(getf(w, 258, &raw mut bps_out), 1);
        assert_eq!(bps_out, 8);

        // CCITTFAX4 max compression ratio + FAXFILLFUNC + TIFFSetCompressionScheme invalidation
        assert_eq!(setf(w, 259, 4u32), 1);
        assert_eq!(setf(w, 259, 4u32), 1); // unchanged COMPRESSION short-circuit (no fax_fill_func)
        assert_eq!(TIFFGetMaxCompressionRatio(w), 512);
        assert_eq!(setf(w, 65540, fax_noop as *const c_void), 1); // TIFFTAG_FAXFILLFUNC while scheme == FAX4
        assert_eq!(setf(w, 259, 4u32), 1); // unchanged COMPRESSION with fax_fill_func active -> does NOT skip!
        assert_eq!(TIFFSetCompressionScheme(w, 32773), 1);
        let mut comp_live = 0u16;
        assert_eq!(getf(w, 259, &raw mut comp_live), 1);
        assert_eq!(comp_live, 32773);

        // Switch back to None + write pixels cleanly.
        assert_eq!(setf(w, 259, 1u32), 1);
        assert_eq!(setf(w, 259, 1u32), 1);
        assert_eq!(setf(w, 256, 4u32), 1);
        assert_eq!(setf(w, 256, 4u32), 1);
        let row = [1u8; 16];
        assert_eq!(
            TIFFWriteScanline(w, row.as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        assert_eq!(
            TIFFWriteScanline(w, row.as_ptr().cast_mut().cast(), 1, 0),
            1
        );
        TIFFClose(w);

        // Width-unset CCITTFAX4 returns max compression ratio 0.
        let w_now = TIFFOpen(c_tight.as_ptr(), c"w".as_ptr());
        assert!(!w_now.is_null());
        assert_eq!(setf(w_now, 259, 4u32), 1);
        assert_eq!(TIFFGetMaxCompressionRatio(w_now), 0);
        TIFFCleanup(w_now);
        let _ = std::fs::remove_file(&p_tight);

        // Tight single alloc limit on PERSAMPLE_MULTI replicated scalar `BITSPERSAMPLE` (hits 1133-1139).
        let opts = TIFFOpenOptionsAlloc();
        assert!(!opts.is_null());
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 4);
        let wt = TIFFOpenExt(c_tight.as_ptr(), c"w".as_ptr(), opts);
        assert!(!wt.is_null());
        assert_eq!(setf(wt, 277, 4u32), 1);
        assert_eq!(setf(wt, 65563, 1u32), 1);
        assert_eq!(setf(wt, 258, 8u32), 0);
        TIFFCleanup(wt);
        TIFFOpenOptionsFree(opts);

        // Reopen multi-sample file as `"r"` and set `PERSAMPLE_MULTI` (covers S1-T22-CONF-W3B2-001 & 002).
        let r = TIFFOpen(c_ps.as_ptr(), c"r".as_ptr());
        assert!(!r.is_null());
        assert_eq!(setf(r, 65563, 1u32), 1);
        let mut r_bps = 0u16;
        assert_eq!(getf(r, 258, &raw mut r_bps), 1);
        assert_eq!(r_bps, 8);
        let mut smin_ptr: *const f64 = ptr::null();
        assert_eq!(getf(r, 340, &raw mut smin_ptr), 1);
        assert!(!smin_ptr.is_null());
        let got_smin = std::slice::from_raw_parts(smin_ptr, 4);
        assert_eq!(got_smin, &[1.0, 2.0, 3.0, 4.0]);

        // Merge custom fields: fixed count 5, short C0 (`read=1, write=3` on len-2 tag -> returns 0), and invalid `-9`.
        let n_fix5 = c"CovFix5".as_ptr();
        let n_c0w = c"CovC0Short".as_ptr();
        let n_badc = c"CovBadCnt".as_ptr();
        let custom_infos = [
            TiffFieldInfo {
                field_tag: 65150,
                field_readcount: 5,
                field_writecount: 5,
                field_type: TiffDataTypeRaw(12), // DOUBLE
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: n_fix5,
            },
            TiffFieldInfo {
                field_tag: 65151,
                field_readcount: 1,
                field_writecount: 3,
                field_type: TiffDataTypeRaw(12), // DOUBLE
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: n_c0w,
            },
            TiffFieldInfo {
                field_tag: 65152,
                field_readcount: -9,
                field_writecount: -9,
                field_type: TiffDataTypeRaw(4),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: n_badc,
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(r, custom_infos.as_ptr(), 3), 0);
        TIFFClose(r);

        // Write raw IFD with SMinSampleValue=BYTE[1,2,3,4], SMaxSampleValue=SSHORT[-5], and tag 65150 & 65151.
        let w_c0 = TIFFOpen(c_c0.as_ptr(), c"w".as_ptr());
        assert!(!w_c0.is_null());
        let nm_pass = c"CovDblPass".as_ptr();
        let info_pass = [
            TiffFieldInfo {
                field_tag: 65150,
                field_readcount: 5,
                field_writecount: 5,
                field_type: TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: n_fix5,
            },
            TiffFieldInfo {
                field_tag: 65151,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(12),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: nm_pass,
            },
            TiffFieldInfo {
                field_tag: 65153,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(10),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CovSRat".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65154,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(16),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CovL8".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65155,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(17),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CovSL8".as_ptr(),
            },
            TiffFieldInfo {
                field_tag: 65156,
                field_readcount: 1,
                field_writecount: 1,
                field_type: TiffDataTypeRaw(18),
                field_bit: 65,
                field_oktochange: 1,
                field_passcount: 0,
                field_name: c"CovIfd8".as_ptr(),
            },
        ];
        assert_eq!(TIFFMergeFieldInfo(w_c0, info_pass.as_ptr(), 6), 0);
        let d5 = [1.0f64, 2.0, 3.0, 4.0, 5.0];
        let d2 = [9.0f64, 10.0];
        assert_eq!(setf(w_c0, 256, 2u32), 1);
        assert_eq!(setf(w_c0, 257, 1u32), 1);
        assert_eq!(setf(w_c0, 258, 8u32), 1);
        assert_eq!(setf(w_c0, 277, 1u32), 1);
        assert_eq!(setf(w_c0, 262, 1u32), 1);
        assert_eq!(setf(w_c0, 259, 1u32), 1);
        assert_eq!(setf(w_c0, 65150, d5.as_ptr()), 1);
        assert_eq!(setf(w_c0, 65151, 2u32, d2.as_ptr()), 1);
        assert_eq!(setf(w_c0, 65153, -1.5f64), 1);
        assert_eq!(setf(w_c0, 65154, 123u64), 1);
        assert_eq!(setf(w_c0, 65155, -45i64), 1);
        assert_eq!(setf(w_c0, 65156, 456u64), 1);
        assert_eq!(setf(w_c0, 282, 72.0f64), 1); // XRESOLUTION
        assert_eq!(setf(w_c0, 306, c"2026:11:30 00:00:00".as_ptr()), 1); // DATETIME
        assert_eq!(
            TIFFWriteScanline(w_c0, [1u8, 2].as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        TIFFClose(w_c0);

        let r_c0 = TIFFOpen(c_c0.as_ptr(), c"r".as_ptr());
        assert!(!r_c0.is_null());
        assert_eq!(TIFFMergeFieldInfo(r_c0, custom_infos.as_ptr(), 2), 0);
        let mut p_d5: *const f64 = ptr::null();
        assert_eq!(getf(r_c0, 65150, &raw mut p_d5), 1);
        assert_eq!(std::slice::from_raw_parts(p_d5, 5), &d5);
        let mut p_d3_short: *const f64 = ptr::null();
        assert_eq!(getf(r_c0, 65151, &raw mut p_d3_short), 0);
        assert!(p_d3_short.is_null());
        TIFFClose(r_c0);

        // Raw classic-LE IFD with BYTE SMinSampleValue (340) + SSHORT SMaxSampleValue (341).
        let entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 2),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, 256),
            (277, 3, 1, 3),
            (278, 4, 1, 1),
            (279, 4, 1, 6),
            (340, 1, 3, u32::from_le_bytes([1, 2, 3, 0])), // BYTE count=3 inline
            (341, 8, 1, 0xFFFB),                           // SSHORT(-5) inline u16
            (65123, 4, 1, 42),                             // Unknown tag -> promote & merge
        ];
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II*\0");
        raw.extend_from_slice(&8u32.to_le_bytes());
        raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
        for &(t, ty, cnt, val) in entries {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(&cnt.to_le_bytes());
            raw.extend_from_slice(&val.to_le_bytes());
        }
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.resize(264, 0);
        std::fs::write(&p_raw, &raw).unwrap();
        let rr = TIFFOpen(c_raw.as_ptr(), c"r".as_ptr());
        assert!(!rr.is_null());
        assert!(!TIFFFieldWithTag(rr, 65123).is_null());
        let nm_p1 = c"AnonPromoted".as_ptr();
        let nm_p2 = c"AnonRenamed".as_ptr();
        let p_info1 = [TiffFieldInfo {
            field_tag: 65123,
            field_readcount: 1,
            field_writecount: 1,
            field_type: TiffDataTypeRaw(4),
            field_bit: 65,
            field_oktochange: 1,
            field_passcount: 0,
            field_name: nm_p1,
        }];
        let p_info2 = [TiffFieldInfo {
            field_name: nm_p2,
            field_readcount: -1,
            ..p_info1[0]
        }];
        assert_eq!(TIFFMergeFieldInfo(rr, p_info1.as_ptr(), 1), 0);
        assert_eq!(TIFFMergeFieldInfo(rr, p_info2.as_ptr(), 1), 0);
        let mut got_pred = 0u16;
        assert_eq!(getf(rr, 317, &raw mut got_pred), 0); // PREDICTOR unset in HotScalarCache
        assert_eq!(setf(rr, 65563, 1u32), 1);
        let mut ps_min: *const f64 = ptr::null();
        assert_eq!(getf(rr, 340, &raw mut ps_min), 1);
        assert_eq!(std::slice::from_raw_parts(ps_min, 3), &[1.0, 2.0, 3.0]);
        let mut ps_max: *const f64 = ptr::null();
        assert_eq!(getf(rr, 341, &raw mut ps_max), 1);
        assert_eq!(std::slice::from_raw_parts(ps_max, 3), &[-5.0, -5.0, -5.0]);
        TIFFClose(rr);
    }

    TIFFSetErrorHandler(prev_err);
    for p in [p_ps, p_tight, p_raw, p_c0] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn w3b2_directory_rollback_and_raster_fast_paths_coverage() {
    use std::ffi::{CString, c_int};

    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    let mk = |tag: &str| {
        let p = std::env::temp_dir().join(format!("cabi_w3b2_dr_{tag}_{}.tif", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let c = CString::new(p.to_str().unwrap()).unwrap();
        (p, c)
    };
    let (p_multi, c_multi) = mk("multi");
    let (p_pb, c_pb) = mk("pb");
    let (p_pb_bad, c_pb_bad) = mk("pbbad");
    let (p_pred, c_pred) = mk("pred");
    let (p_tile, c_tile) = mk("tile");
    let (p_tile_pb, c_tile_pb) = mk("tilepb");
    let (p_fill, c_fill) = mk("fill");

    // Helper building multi-IFD classic-LE raw TIFF with IFD0 (valid 4x2 + EXIF), IFD1 (scanline overflow), IFD2 (zero width).
    let build_multi_raw = || {
        let push_ifd = |buf: &mut Vec<u8>, entries: &[(u16, u16, u32, u32)], next_off: u32| {
            buf.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in entries {
                buf.extend_from_slice(&t.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&next_off.to_le_bytes());
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(b"II*\0");
        raw.extend_from_slice(&8u32.to_le_bytes());
        let ifd0_off = 8u32;
        let ifd0_len = 2 + 10 * 12 + 4; // 126
        let ifd1_off = ifd0_off + ifd0_len; // 134
        let ifd1_len = 2 + 9 * 12 + 4; // 114
        let ifd2_off = ifd1_off + ifd1_len; // 248
        let ifd2_len = 2 + 9 * 12 + 4; // 114
        let exif_off = ifd2_off + ifd2_len; // 362
        let exif_len = 2 + 12 + 4; // 18
        let data_off = exif_off + exif_len; // 380

        let ifd0 = [
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, data_off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 8),
            (34665, 4, 1, exif_off),
        ];
        let ifd1 = [
            (256, 4, 1, 0x4000_0000),
            (257, 4, 1, 0x4000_0000),
            (258, 3, 1, 32),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, data_off),
            (277, 3, 1, 3),
            (278, 4, 1, 0x4000_0000),
            (279, 4, 1, 8),
        ];
        let ifd2 = [
            (256, 4, 1, 4),
            (257, 4, 1, 2),
            (258, 3, 1, 0),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, data_off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 1, 8),
        ];
        let exif_ifd = [(36864, 7, 4, u32::from_le_bytes(*b"0230"))];

        push_ifd(&mut raw, &ifd0, ifd1_off);
        push_ifd(&mut raw, &ifd1, ifd2_off);
        push_ifd(&mut raw, &ifd2, 0);
        push_ifd(&mut raw, &exif_ifd, 0);
        raw.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
        (raw, u64::from(ifd1_off), u64::from(exif_off))
    };

    let (multi_bytes, ifd1_off, exif_off) = build_multi_raw();
    std::fs::write(&p_multi, &multi_bytes).unwrap();

    // SAFETY: Valid C ABI calls and properly sized buffers.
    unsafe {
        let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
        let getf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFGetField);
        // 1. Directory rollback across Main and Exif domains + scanline_size64 error + TIFFReadEXIFDirectory(0).
        let tm = TIFFOpen(c_multi.as_ptr(), c"r".as_ptr());
        assert!(!tm.is_null());
        let mut w = 0u32;
        assert_eq!(getf(tm, 256, &raw mut w), 1);
        assert_eq!(w, 4);
        assert_eq!(TIFFReadDirectory(tm), 0); // IFD1 fails scanline_size64 -> rolls back to IFD0
        assert_eq!(getf(tm, 256, &raw mut w), 1);
        assert_eq!(w, 4);
        assert_eq!(TIFFSetDirectory(tm, 1), 0);
        assert_eq!(TIFFSetDirectory(tm, 2), 0); // IFD2 fails w == 0 -> rolls back to IFD0
        assert_eq!(TIFFSetSubDirectory(tm, ifd1_off), 0);
        assert_eq!(getf(tm, 256, &raw mut w), 1);
        assert_eq!(w, 4);
        let mut strip_ok = [0u8; 8];
        assert_eq!(
            TIFFReadEncodedStrip(tm, 0, strip_ok.as_mut_ptr().cast(), 8),
            8
        );
        assert_eq!(strip_ok, [10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(TIFFReadEXIFDirectory(tm, 0), 0);
        assert_eq!(TIFFReadEXIFDirectory(tm, exif_off), 1);
        assert_eq!(TIFFSetDirectory(tm, 1), 0); // rollback to Exif domain via set_sub_directory_in_domain
        let mut exif_ver: *const u8 = ptr::null();
        assert_eq!(getf(tm, 36864, &raw mut exif_ver), 1);
        assert_eq!(std::slice::from_raw_parts(exif_ver, 4), b"0230");
        TIFFClose(tm);

        // `r+` after `TIFFCreateDirectory` (`snap.sub_ifd_offset == None`) rolls back to `snap.dir_idx` (`135-143`).
        let trp = TIFFOpen(c_multi.as_ptr(), c"r+".as_ptr());
        assert!(!trp.is_null());
        assert_eq!(TIFFCreateDirectory(trp), 0);
        assert_eq!(TIFFSetDirectory(trp, 1), 0);
        TIFFCleanup(trp);

        // BigTIFF IFD1 with `scanline_size64()` u64 overflow (`directory.rs:23`).
        let (p_big, c_big) = mk("big_ovf");
        {
            let mut b = Vec::new();
            b.extend_from_slice(b"II+\0");
            b.extend_from_slice(&8u16.to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(&16u64.to_le_bytes());
            let push_bifd = |buf: &mut Vec<u8>, ents: &[(u16, u16, u64, u64)], next: u64| {
                buf.extend_from_slice(&u64::try_from(ents.len()).unwrap().to_le_bytes());
                for &(t, ty, cnt, val) in ents {
                    buf.extend_from_slice(&t.to_le_bytes());
                    buf.extend_from_slice(&ty.to_le_bytes());
                    buf.extend_from_slice(&cnt.to_le_bytes());
                    buf.extend_from_slice(&val.to_le_bytes());
                }
                buf.extend_from_slice(&next.to_le_bytes());
            };
            let ifd0_b_len = 8 + 9 * 20 + 8; // 196
            let ifd1_b_off = 16u64 + ifd0_b_len; // 212
            let ifd1_b_len = 8 + 9 * 20 + 8; // 196
            let b_data_off = ifd1_b_off + ifd1_b_len; // 408
            let b0 = [
                (256, 16, 1, 2),
                (257, 16, 1, 1),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 16, 1, b_data_off),
                (277, 3, 1, 1),
                (278, 16, 1, 1),
                (279, 16, 1, 2),
            ];
            let b1 = [
                (256, 16, 1, u64::MAX / 2),
                (257, 16, 1, 1),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 16, 1, b_data_off),
                (277, 3, 1, 1),
                (278, 16, 1, 1),
                (279, 16, 1, 2),
            ];
            push_bifd(&mut b, &b0, ifd1_b_off);
            push_bifd(&mut b, &b1, 0);
            b.extend_from_slice(&[7, 8]);
            std::fs::write(&p_big, &b).unwrap();
            let tb = TIFFOpen(c_big.as_ptr(), c"r".as_ptr());
            assert!(!tb.is_null());
            assert_eq!(TIFFReadDirectory(tb), 0);
            TIFFClose(tb);
            let _ = std::fs::remove_file(&p_big);
        }

        // 2. PackBits direct mmap strip read (full + partial) & raw strip size=0 + corrupted/ratio-bomb partial guards.
        let wpb = TIFFOpen(c_pb.as_ptr(), c"w".as_ptr());
        assert!(!wpb.is_null());
        assert_eq!(setf(wpb, 256, 8u32), 1);
        assert_eq!(setf(wpb, 257, 4u32), 1);
        assert_eq!(setf(wpb, 258, 8u32), 1);
        assert_eq!(setf(wpb, 277, 1u32), 1);
        assert_eq!(setf(wpb, 262, 1u32), 1);
        assert_eq!(setf(wpb, 259, 32773u32), 1);
        assert_eq!(setf(wpb, 278, 2u32), 1);
        let sdata = [0xAAu8; 16];
        assert_eq!(
            TIFFWriteEncodedStrip(wpb, 0, sdata.as_ptr().cast_mut().cast(), 16),
            16
        );
        assert_eq!(
            TIFFWriteEncodedStrip(wpb, 1, sdata.as_ptr().cast_mut().cast(), 16),
            16
        );
        TIFFClose(wpb);

        let rpb = TIFFOpen(c_pb.as_ptr(), c"r".as_ptr());
        assert!(!rpb.is_null());
        let mut out16 = [0u8; 16];
        assert_eq!(
            TIFFReadEncodedStrip(rpb, 0, out16.as_mut_ptr().cast(), -1),
            16
        );
        assert_eq!(out16, sdata);
        let mut out4 = [0u8; 4];
        assert_eq!(TIFFReadEncodedStrip(rpb, 1, out4.as_mut_ptr().cast(), 4), 4);
        assert_eq!(out4, [0xAA; 4]);
        assert_eq!(TIFFReadRawStrip(rpb, 0, out4.as_mut_ptr().cast(), 0), -1);
        assert_eq!(
            TIFFReadEncodedStrip(rpb, 99, out16.as_mut_ptr().cast(), -1),
            -1
        );
        assert_eq!(TIFFReadRawStrip(rpb, 99, out4.as_mut_ptr().cast(), 4), -1);
        TIFFClose(rpb);

        // Corrupted PackBits IFD with bc=0 on strip 0, truncated stream on strip 1, and ratio bomb on strip 2.
        let mut pb_raw = Vec::new();
        pb_raw.extend_from_slice(b"II*\0");
        pb_raw.extend_from_slice(&8u32.to_le_bytes());
        let p_ifd_end = 8u32 + 2 + 9 * 12 + 4; // 120
        let offs_off = p_ifd_end; // 120
        let bcs_off = offs_off + 12; // 132
        let pay_off = bcs_off + 12; // 144
        let pb_entries: &[(u16, u16, u32, u32)] = &[
            (256, 4, 1, 100),
            (257, 4, 1, 6),
            (258, 3, 1, 8),
            (259, 3, 1, 32773),
            (262, 3, 1, 1),
            (273, 4, 3, offs_off),
            (277, 3, 1, 1),
            (278, 4, 1, 2),
            (279, 4, 3, bcs_off),
        ];
        pb_raw.extend_from_slice(&u16::try_from(pb_entries.len()).unwrap().to_le_bytes());
        for &(t, ty, cnt, val) in pb_entries {
            pb_raw.extend_from_slice(&t.to_le_bytes());
            pb_raw.extend_from_slice(&ty.to_le_bytes());
            pb_raw.extend_from_slice(&cnt.to_le_bytes());
            pb_raw.extend_from_slice(&val.to_le_bytes());
        }
        pb_raw.extend_from_slice(&0u32.to_le_bytes());
        for o in [pay_off, pay_off, 9999] {
            pb_raw.extend_from_slice(&o.to_le_bytes());
        }
        for b in [0u32, 1u32, 4u32] {
            pb_raw.extend_from_slice(&b.to_le_bytes());
        }
        pb_raw.extend_from_slice(&[0x05u8, 0, 0, 0]);
        std::fs::write(&p_pb_bad, &pb_raw).unwrap();
        let rb = TIFFOpen(c_pb_bad.as_ptr(), c"r".as_ptr());
        assert!(!rb.is_null());
        let mut pbuf = [0u8; 4];
        assert_eq!(TIFFReadEncodedStrip(rb, 0, pbuf.as_mut_ptr().cast(), 2), -1); // bc==0
        assert_eq!(TIFFReadEncodedStrip(rb, 2, pbuf.as_mut_ptr().cast(), 2), -1); // OOB offset
        assert_eq!(TIFFReadEncodedStrip(rb, 1, pbuf.as_mut_ptr().cast(), 2), -1); // ratio exceeded / truncated
        TIFFClose(rb);

        // 3. Slow-path Predictor=2 TIFFReadEncodedStrip & TIFFCurrentRow synchronization.
        let wpr = TIFFOpen(c_pred.as_ptr(), c"w".as_ptr());
        assert!(!wpr.is_null());
        assert_eq!(setf(wpr, 256, 4u32), 1);
        assert_eq!(setf(wpr, 257, 4u32), 1);
        assert_eq!(setf(wpr, 258, 8u32), 1);
        assert_eq!(setf(wpr, 277, 1u32), 1);
        assert_eq!(setf(wpr, 262, 1u32), 1);
        assert_eq!(setf(wpr, 259, 8u32), 1); // deflate so predictor=2 runs
        assert_eq!(setf(wpr, 317, 2u32), 1);
        assert_eq!(setf(wpr, 278, 2u32), 1);
        let ps = [1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            TIFFWriteEncodedStrip(wpr, 0, ps.as_ptr().cast_mut().cast(), 8),
            8
        );
        assert_eq!(
            TIFFWriteEncodedStrip(wpr, 1, ps.as_ptr().cast_mut().cast(), 8),
            8
        );
        TIFFClose(wpr);

        let rpr = TIFFOpen(c_pred.as_ptr(), c"r".as_ptr());
        assert!(!rpr.is_null());
        let rpr = TIFFOpen(c_pred.as_ptr(), c"r".as_ptr());
        assert!(!rpr.is_null());
        assert_eq!(TIFFCurrentRow(rpr), u32::MAX);
        let mut pso = [0u8; 8];
        assert_eq!(TIFFReadEncodedStrip(rpr, 1, pso.as_mut_ptr().cast(), -1), 8);
        assert_eq!(pso, ps);
        assert_eq!(TIFFCurrentRow(rpr), u32::MAX);
        let mut r_row = [0u8; 4];
        assert_eq!(TIFFReadScanline(rpr, r_row.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(TIFFCurrentRow(rpr), 1);
        assert_eq!(TIFFReadEncodedStrip(rpr, 1, pso.as_mut_ptr().cast(), -1), 8);
        assert_eq!(TIFFCurrentRow(rpr), 1);
        let mut raw_slow = [0u8; 16];
        assert!(TIFFReadRawStrip(rpr, 0, raw_slow.as_mut_ptr().cast(), 16) > 0);
        TIFFClose(rpr);

        // 4. Tiled fast path (`TIFFReadEncodedTile`, `TIFFReadRawTile`, `TIFFCurrentTile`, `TIFFWriteTile`, PackBits tile fallback).
        let wt = TIFFOpen(c_tile.as_ptr(), c"w".as_ptr());
        assert!(!wt.is_null());
        assert_eq!(setf(wt, 256, 20u32), 1);
        assert_eq!(setf(wt, 257, 20u32), 1);
        assert_eq!(setf(wt, 258, 8u32), 1);
        assert_eq!(setf(wt, 277, 1u32), 1);
        assert_eq!(setf(wt, 262, 1u32), 1);
        assert_eq!(setf(wt, 259, 1u32), 1);
        assert_eq!(setf(wt, 322, 16u32), 1);
        assert_eq!(setf(wt, 323, 16u32), 1);
        let t0 = [1u8; 256];
        let t1 = [2u8; 256];
        let t2 = [3u8; 256];
        let t3 = [4u8; 256];
        assert_eq!(
            TIFFWriteTile(wt, t0.as_ptr().cast_mut().cast(), 0, 0, 0, 0),
            256
        );
        assert_eq!(
            TIFFWriteTile(wt, t1.as_ptr().cast_mut().cast(), 16, 0, 0, 0),
            256
        );
        assert_eq!(
            TIFFWriteTile(wt, t2.as_ptr().cast_mut().cast(), 0, 16, 0, 0),
            256
        );
        assert_eq!(
            TIFFWriteTile(wt, t3.as_ptr().cast_mut().cast(), 16, 16, 0, 0),
            256
        );
        TIFFClose(wt);

        let rt = TIFFOpen(c_tile.as_ptr(), c"r".as_ptr());
        assert!(!rt.is_null());
        let mut to0 = [0u8; 256];
        let mut to1 = [0u8; 8];
        assert_eq!(TIFFReadEncodedTile(rt, 0, to0.as_mut_ptr().cast(), -1), 256);
        assert_eq!(to0, t0);
        assert_eq!(TIFFReadEncodedTile(rt, 1, to1.as_mut_ptr().cast(), 8), 8);
        assert_eq!(to1, [2u8; 8]);
        assert_eq!(TIFFCurrentTile(rt), 1);
        assert_eq!(TIFFReadEncodedTile(rt, 0, to0.as_mut_ptr().cast(), 0), 0);
        assert_eq!(TIFFReadEncodedTile(rt, 99, to0.as_mut_ptr().cast(), -1), -1);
        assert_eq!(TIFFReadRawTile(rt, 2, to0.as_mut_ptr().cast(), -1), 256);
        assert_eq!(to0, t2);
        assert_eq!(TIFFReadRawTile(rt, 3, to1.as_mut_ptr().cast(), 8), 8);
        assert_eq!(to1, [4u8; 8]);
        assert_eq!(TIFFReadRawTile(rt, 0, to0.as_mut_ptr().cast(), 0), -1);
        assert_eq!(TIFFReadRawTile(rt, 99, to0.as_mut_ptr().cast(), -1), -1);
        assert_eq!(TIFFReadTile(rt, to0.as_mut_ptr().cast(), 0, 0, 0, 0), 256);
        assert_eq!(to0, t0);
        assert_eq!(
            TIFFReadTile(rt, to0.as_mut_ptr().cast(), 999, 999, 0, 0),
            -1
        );
        assert_eq!(TIFFReadTile(rt, to0.as_mut_ptr().cast(), 0, 0, 0, 99), 256);
        assert_eq!(TIFFReadTile(rt, ptr::null_mut(), 0, 0, 0, 0), -1);
        TIFFClose(rt);

        // Corrupt tiled PackBits file (`bc=0`, OOB offset, ratio bomb) exercises `TIFFReadTile` & partial `TIFFReadEncodedTile` error paths.
        let (p_tbad, c_tbad) = mk("tile_bad");
        {
            let mut traw = Vec::new();
            traw.extend_from_slice(b"II*\0");
            traw.extend_from_slice(&8u32.to_le_bytes());
            let t_ifd_end = 8u32 + 2 + 10 * 12 + 4; // 134
            let t_offs = t_ifd_end; // 134 (3 tiles = 12B)
            let t_bcs = t_offs + 12; // 146 (3 tiles = 12B)
            let t_pay = t_bcs + 12; // 158
            let te: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 768),
                (257, 4, 1, 256),
                (258, 3, 1, 8),
                (259, 3, 1, 32773),
                (262, 3, 1, 1),
                (277, 3, 1, 1),
                (322, 4, 1, 256),
                (323, 4, 1, 256),
                (324, 4, 3, t_offs),
                (325, 4, 3, t_bcs),
            ];
            traw.extend_from_slice(&u16::try_from(te.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in te {
                traw.extend_from_slice(&t.to_le_bytes());
                traw.extend_from_slice(&ty.to_le_bytes());
                traw.extend_from_slice(&cnt.to_le_bytes());
                traw.extend_from_slice(&val.to_le_bytes());
            }
            traw.extend_from_slice(&0u32.to_le_bytes());
            for o in [t_pay, 9999, t_pay] {
                traw.extend_from_slice(&o.to_le_bytes());
            }
            for b in [0u32, 4u32, 1u32] {
                traw.extend_from_slice(&b.to_le_bytes());
            }
            traw.extend_from_slice(&[0x05u8, 0, 0, 0]);
            std::fs::write(&p_tbad, &traw).unwrap();
            let rtb_bad = TIFFOpen(c_tbad.as_ptr(), c"r".as_ptr());
            if !rtb_bad.is_null() {
                let mut tb_buf = vec![0u8; 65536];
                assert_eq!(
                    TIFFReadEncodedTile(rtb_bad, 0, tb_buf.as_mut_ptr().cast(), 2),
                    -1
                );
                assert_eq!(
                    TIFFReadEncodedTile(rtb_bad, 1, tb_buf.as_mut_ptr().cast(), 2),
                    -1
                );
                assert_eq!(
                    TIFFReadEncodedTile(rtb_bad, 2, tb_buf.as_mut_ptr().cast(), 2),
                    -1
                );
                assert_eq!(
                    TIFFReadTile(rtb_bad, tb_buf.as_mut_ptr().cast(), 0, 0, 0, 0),
                    -1
                );
                assert_eq!(
                    TIFFReadTile(rtb_bad, tb_buf.as_mut_ptr().cast(), 256, 0, 0, 0),
                    -1
                );
                assert_eq!(
                    TIFFReadTile(rtb_bad, tb_buf.as_mut_ptr().cast(), 512, 0, 0, 0),
                    -1
                );
                TIFFClose(rtb_bad);
            }
            let _ = std::fs::remove_file(&p_tbad);
        }

        // `r+` write tile cache invalidation check
        let rtp = TIFFOpen(c_tile.as_ptr(), c"r+".as_ptr());
        assert!(!rtp.is_null());
        assert_eq!(
            TIFFReadEncodedTile(rtp, 0, to0.as_mut_ptr().cast(), -1),
            256
        );
        let t0_new = [41u8; 256];
        assert_eq!(
            TIFFWriteTile(rtp, t0_new.as_ptr().cast_mut().cast(), 0, 0, 0, 0),
            256
        );
        assert_eq!(
            TIFFReadEncodedTile(rtp, 0, to0.as_mut_ptr().cast(), -1),
            256
        );
        assert_eq!(to0, t0_new);
        TIFFClose(rtp);

        // PackBits tiled fallback (mmap all_raw_ok=true, all_none_ok=false).
        let wtpb = TIFFOpen(c_tile_pb.as_ptr(), c"w".as_ptr());
        assert!(!wtpb.is_null());
        assert_eq!(setf(wtpb, 256, 16u32), 1);
        assert_eq!(setf(wtpb, 257, 16u32), 1);
        assert_eq!(setf(wtpb, 258, 8u32), 1);
        assert_eq!(setf(wtpb, 277, 1u32), 1);
        assert_eq!(setf(wtpb, 262, 1u32), 1);
        assert_eq!(setf(wtpb, 259, 32773u32), 1);
        assert_eq!(setf(wtpb, 322, 16u32), 1);
        assert_eq!(setf(wtpb, 323, 16u32), 1);
        assert_eq!(
            TIFFWriteTile(wtpb, t0.as_ptr().cast_mut().cast(), 0, 0, 0, 0),
            256
        );
        TIFFClose(wtpb);

        let rtpb = TIFFOpen(c_tile_pb.as_ptr(), c"r".as_ptr());
        assert!(!rtpb.is_null());
        assert_eq!(
            TIFFReadEncodedTile(rtpb, 0, to0.as_mut_ptr().cast(), -1),
            256
        );
        assert_eq!(to0, t0);
        let mut rtb = [0u8; 512];
        assert!(TIFFReadRawTile(rtpb, 0, rtb.as_mut_ptr().cast(), 512) > 0);
        TIFFClose(rtpb);

        // 5. `'L'` / `'B'` / `'H'` host fill-order bit reversal across scanline, strip, tile.
        let wf = TIFFOpen(c_fill.as_ptr(), c"w".as_ptr());
        assert!(!wf.is_null());
        assert_eq!(setf(wf, 256, 8u32), 1);
        assert_eq!(setf(wf, 257, 1u32), 1);
        assert_eq!(setf(wf, 258, 1u32), 1);
        assert_eq!(setf(wf, 277, 1u32), 1);
        assert_eq!(setf(wf, 262, 1u32), 1);
        assert_eq!(setf(wf, 259, 1u32), 1);
        assert_eq!(setf(wf, 278, 1u32), 1);
        let bit_row = [0x80u8];
        assert_eq!(
            TIFFWriteScanline(wf, bit_row.as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        TIFFClose(wf);

        for mode in [c"rL", c"rB", c"rH"] {
            let rf = TIFFOpen(c_fill.as_ptr(), mode.as_ptr());
            assert!(!rf.is_null());
            let mut got = [0u8; 1];
            assert_eq!(TIFFReadScanline(rf, got.as_mut_ptr().cast(), 0, 0), 1);
            let mut got_s = [0u8; 1];
            assert_eq!(TIFFReadEncodedStrip(rf, 0, got_s.as_mut_ptr().cast(), 1), 1);
            assert_eq!(got, got_s);
            let expected = if mode == c"rL" { 0x01u8 } else { 0x80u8 };
            assert_eq!(got[0], expected);
            TIFFClose(rf);
        }

        // Compressed `'wL'` -> `'rL'` slow-path scanline & tiled `'wL'` -> `'rL'` fill-order reversal.
        let (p_fill_pb, c_fill_pb) = mk("fill_pb");
        let wfp = TIFFOpen(c_fill_pb.as_ptr(), c"wL".as_ptr());
        assert!(!wfp.is_null());
        assert_eq!(setf(wfp, 256, 8u32), 1);
        assert_eq!(setf(wfp, 257, 1u32), 1);
        assert_eq!(setf(wfp, 258, 1u32), 1);
        assert_eq!(setf(wfp, 277, 1u32), 1);
        assert_eq!(setf(wfp, 262, 1u32), 1);
        assert_eq!(setf(wfp, 259, 32773u32), 1);
        assert_eq!(setf(wfp, 278, 1u32), 1);
        assert_eq!(
            TIFFWriteScanline(wfp, bit_row.as_ptr().cast_mut().cast(), 0, 0),
            1
        );
        TIFFClose(wfp);
        let rfp = TIFFOpen(c_fill_pb.as_ptr(), c"rL".as_ptr());
        let mut got_fp = [0u8; 1];
        assert_eq!(TIFFReadScanline(rfp, got_fp.as_mut_ptr().cast(), 0, 0), 1);
        assert_eq!(got_fp[0], 0x80);
        assert_eq!(
            TIFFReadTile(rfp, got_fp.as_mut_ptr().cast(), 0, 0, 0, 0),
            -1
        );
        TIFFClose(rfp);
        let _ = std::fs::remove_file(&p_fill_pb);

        // 6. Multi-SubIFD + nested SubIFD chaining via `TIFFWriteDirectory` (`directory.rs:322, 327, 336`).
        let (p_sub, c_sub) = mk("subchain");
        let wsub = TIFFOpen(c_sub.as_ptr(), c"w".as_ptr());
        assert!(!wsub.is_null());
        let prep_min = |t: *mut Tiff| {
            assert_eq!(setf(t, 256, 2u32), 1);
            assert_eq!(setf(t, 257, 1u32), 1);
            assert_eq!(setf(t, 258, 8u32), 1);
            assert_eq!(setf(t, 277, 1u32), 1);
            assert_eq!(setf(t, 262, 1u32), 1);
            assert_eq!(setf(t, 259, 1u32), 1);
            let px = [1u8, 2];
            assert_eq!(
                TIFFWriteEncodedStrip(t, 0, px.as_ptr().cast_mut().cast(), 2),
                2
            );
        };
        prep_min(wsub);
        let offs2 = [0u64, 0u64];
        assert_eq!(setf(wsub, 330, 2u32, offs2.as_ptr()), 1);
        assert_eq!(TIFFWriteDirectory(wsub), 1); // main with 2 subifds (`336`)
        prep_min(wsub);
        let offs1 = [0u64];
        assert_eq!(setf(wsub, 330, 1u32, offs1.as_ptr()), 1);
        assert_eq!(TIFFWriteDirectory(wsub), 1); // subifd 0 with nested child (`322, 327`)
        prep_min(wsub);
        assert_eq!(TIFFWriteDirectory(wsub), 1); // nested child subifd -> resumes subifd 1 (`327`)
        prep_min(wsub);
        assert_eq!(TIFFWriteDirectory(wsub), 1); // subifd 1 -> finishes pending_subifds
        TIFFClose(wsub);
        let _ = std::fs::remove_file(&p_sub);

        let (p_fill_t, c_fill_t) = mk("fill_t");
        let wft = TIFFOpen(c_fill_t.as_ptr(), c"w".as_ptr());
        assert!(!wft.is_null());
        assert_eq!(setf(wft, 256, 16u32), 1);
        assert_eq!(setf(wft, 257, 16u32), 1);
        assert_eq!(setf(wft, 258, 1u32), 1);
        assert_eq!(setf(wft, 277, 1u32), 1);
        assert_eq!(setf(wft, 262, 1u32), 1);
        assert_eq!(setf(wft, 259, 1u32), 1);
        assert_eq!(setf(wft, 322, 16u32), 1);
        assert_eq!(setf(wft, 323, 16u32), 1);
        let tb1 = [0x80u8; 32];
        assert_eq!(
            TIFFWriteTile(wft, tb1.as_ptr().cast_mut().cast(), 0, 0, 0, 0),
            32
        );
        TIFFClose(wft);
        let rft = TIFFOpen(c_fill_t.as_ptr(), c"rL".as_ptr());
        let mut tbo = [0u8; 32];
        assert_eq!(TIFFReadTile(rft, tbo.as_mut_ptr().cast(), 0, 0, 0, 0), 32);
        assert_eq!(tbo[0], 0x01);
        TIFFClose(rft);
        let _ = std::fs::remove_file(&p_fill_t);
    }

    TIFFSetErrorHandler(prev_err);
    for p in [p_multi, p_pb, p_pb_bad, p_pred, p_tile, p_tile_pb, p_fill] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn w3b2_rgba_cmyk_alpha_and_custom_put_coverage() {
    use std::ffi::{CString, c_int};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static CONTIG_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_FIRST_CH0: AtomicUsize = AtomicUsize::new(0);
    static SEP_CALLS: AtomicUsize = AtomicUsize::new(0);
    static SEP_ALPHA_WAS_NULL: AtomicBool = AtomicBool::new(false);

    // SAFETY: Valid C ABI `put.contig` callback inspecting pixel stride bytes safely.
    unsafe extern "C" fn capture_contig(
        _img: *mut TiffRgbaImage,
        raster: *mut u32,
        _x: u32,
        _y: u32,
        w: u32,
        h: u32,
        _fs: i32,
        toskew: i32,
        cp: *mut u8,
    ) {
        CONTIG_CALLS.fetch_add(1, Ordering::Relaxed);
        if !cp.is_null() && !raster.is_null() && w > 0 && h > 0 {
            // SAFETY: First byte of `cp` and first `u32` of `raster` are valid.
            unsafe {
                LAST_FIRST_CH0.store(usize::from(*cp), Ordering::Relaxed);
                *raster = u32::from(*cp) | 0xFF00_0000;
                let _ = toskew;
            }
        }
    }

    // SAFETY: Valid C ABI `put.separate` callback checking null/non-null alpha pointer.
    unsafe extern "C" fn capture_separate(
        _img: *mut TiffRgbaImage,
        raster: *mut u32,
        _x: u32,
        _y: u32,
        width: u32,
        height: u32,
        _fs: i32,
        _toskew: i32,
        red: *mut u8,
        green: *mut u8,
        blue: *mut u8,
        alpha: *mut u8,
    ) {
        SEP_CALLS.fetch_add(1, Ordering::Relaxed);
        SEP_ALPHA_WAS_NULL.store(alpha.is_null(), Ordering::Relaxed);
        if !raster.is_null()
            && !red.is_null()
            && !green.is_null()
            && !blue.is_null()
            && width > 0
            && height > 0
        {
            // SAFETY: Valid first pixel of each channel and destination raster.
            unsafe {
                let av = if alpha.is_null() { 0xFF } else { *alpha };
                *raster = u32::from(*red)
                    | (u32::from(*green) << 8)
                    | (u32::from(*blue) << 16)
                    | (u32::from(av) << 24);
            }
        }
    }

    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    let mk = |tag: &str| {
        let p =
            std::env::temp_dir().join(format!("cabi_w3b2_rgba_{tag}_{}.tif", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let c = CString::new(p.to_str().unwrap()).unwrap();
        (p, c)
    };
    let (p_cmyk3, c_cmyk3) = mk("cmyk3");
    let (p_cmyk11, c_cmyk11) = mk("cmyk11");
    let (p_cmyk5, c_cmyk5) = mk("cmyk5");
    let (p_rgb4, c_rgb4) = mk("rgb4");
    let (p_rgb4u, c_rgb4u) = mk("rgb4u");
    let (p_rgb3, c_rgb3) = mk("rgb3");
    let (p_200, c_200) = mk("spp200");
    let (p_tile3, c_tile3) = mk("tile3");
    let (p_bad_t, c_bad_t) = mk("badtile");
    let (p_bad_s, c_bad_s) = mk("badstrip");
    let (p_mono1, c_mono1) = mk("mono1");
    let (p_sep3, c_sep3) = mk("sep3");
    let (p_rgba4, c_rgba4) = mk("rgba4");

    // Helper writing basic uncompressed contiguous stripped image.
    let write_contig_strip = |cpath: &CString,
                              w: u32,
                              h: u32,
                              spp: u16,
                              bps: u16,
                              ph: u16,
                              extra: Option<&[u16]>,
                              data: &[u8]| {
        // SAFETY: Valid C ABI file creation & scanline writes.
        unsafe {
            let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
                std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
            let t = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
            assert!(!t.is_null());
            assert_eq!(setf(t, 256, w), 1);
            assert_eq!(setf(t, 257, h), 1);
            assert_eq!(setf(t, 258, u32::from(bps)), 1);
            assert_eq!(setf(t, 277, u32::from(spp)), 1);
            assert_eq!(setf(t, 262, u32::from(ph)), 1);
            assert_eq!(setf(t, 284, 1u32), 1);
            assert_eq!(setf(t, 259, 1u32), 1);
            assert_eq!(setf(t, 278, h), 1);
            if let Some(ex) = extra {
                assert_eq!(
                    setf(t, 338, u32::try_from(ex.len()).unwrap(), ex.as_ptr()),
                    1
                );
            }
            let rb = data.len() / (h as usize);
            for row in 0..(h as usize) {
                let ptr = data[row * rb..(row + 1) * rb].as_ptr().cast_mut().cast();
                assert_eq!(TIFFWriteScanline(t, ptr, u32::try_from(row).unwrap(), 0), 1);
            }
            TIFFClose(t);
        }
    };

    // SAFETY: All pointers & TIFF handles are managed safely across each sub-test.
    unsafe {
        let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> c_int =
            std::mem::transmute::<unsafe extern "C" fn() -> c_int, _>(TIFFSetField);
        // 1. Direct CMYK8: pure scalar w=3 AND AVX2+tail w=11 (TopLeft & BotLeft), plus 5-ch CMYK fallback.
        let px_cmyk3 = [0u8, 255, 255, 0, 255, 0, 255, 0, 255, 255, 0, 0];
        let mut d3 = Vec::with_capacity(24);
        d3.extend_from_slice(&px_cmyk3);
        d3.extend_from_slice(&px_cmyk3);
        write_contig_strip(&c_cmyk3, 3, 2, 4, 8, 5, None, &d3);
        let r3 = TIFFOpen(c_cmyk3.as_ptr(), c"r".as_ptr());
        let mut rbuf3 = [0u32; 6];
        assert_eq!(
            TIFFReadRGBAImageOriented(r3, 3, 2, rbuf3.as_mut_ptr(), 1, 0),
            1
        );
        assert_eq!(rbuf3[0], 0xFF00_00FF);
        assert_eq!(
            TIFFReadRGBAImageOriented(r3, 3, 2, rbuf3.as_mut_ptr(), 4, 0),
            1
        );
        assert_eq!(rbuf3[3], 0xFF00_00FF);
        TIFFClose(r3);

        let mut d11 = vec![0u8; 11 * 2 * 4];
        d11[0..4].copy_from_slice(&[0, 255, 255, 0]);
        d11[40..44].copy_from_slice(&[255, 0, 255, 0]); // pixel 10 in scalar tail
        write_contig_strip(&c_cmyk11, 11, 2, 4, 8, 5, None, &d11);
        let r11 = TIFFOpen(c_cmyk11.as_ptr(), c"r".as_ptr());
        let mut rbuf11 = [0u32; 22];
        assert_eq!(
            TIFFReadRGBAImageOriented(r11, 11, 2, rbuf11.as_mut_ptr(), 1, 0),
            1
        );
        assert_eq!(rbuf11[0], 0xFF00_00FF);
        assert_eq!(rbuf11[10], 0xFF00_FF00);
        assert_eq!(
            TIFFReadRGBAImageOriented(r11, 11, 2, rbuf11.as_mut_ptr(), 4, 0),
            1
        );
        assert_eq!(rbuf11[11], 0xFF00_00FF);
        TIFFClose(r11);

        let d5 = [0u8, 255, 255, 0, 0x80].repeat(8);
        write_contig_strip(&c_cmyk5, 4, 2, 5, 8, 5, Some(&[1]), &d5);
        let r5 = TIFFOpen(c_cmyk5.as_ptr(), c"r".as_ptr());
        let mut rbuf5 = [0u32; 8];
        assert_eq!(
            TIFFReadRGBAImageOriented(r5, 4, 2, rbuf5.as_mut_ptr(), 1, 0),
            1
        );
        assert_eq!(rbuf5[0], 0xFF00_00FF);
        TIFFClose(r5);

        // 2. `S1-T22-CONF-W3B2-005`: 4-ch RGB with no ExtraSamples OR Unspecified -> img.alpha == 1.
        write_contig_strip(&c_rgb4, 2, 2, 4, 8, 2, None, &[10, 20, 30, 128].repeat(4));
        write_contig_strip(
            &c_rgb4u,
            2,
            2,
            4,
            8,
            2,
            Some(&[0]),
            &[10, 20, 30, 128].repeat(4),
        );
        for cp in [&c_rgb4, &c_rgb4u] {
            let rh = TIFFOpen(cp.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0i8; 256];
            assert_eq!(
                TIFFRGBAImageBegin(&raw mut img, rh, 0, emsg.as_mut_ptr()),
                1
            );
            assert_eq!(img.alpha, 1);
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(rh);
        }

        // 3. Custom `put.contig`: 3-ch RGB (TopLeft, TopRight flip_x, BotLeft flip_y), 200-ch safe stride.
        let rgb3_data = [
            11u8, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43, 51, 52, 53, 61, 62, 63, 71, 72, 73,
            81, 82, 83,
        ];
        write_contig_strip(&c_rgb3, 4, 2, 3, 8, 2, None, &rgb3_data);
        let rr3 = TIFFOpen(c_rgb3.as_ptr(), c"r".as_ptr());
        let mut img3 = TiffRgbaImage::default();
        let mut emsg = [0i8; 256];
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut img3, rr3, 0, emsg.as_mut_ptr()),
            1
        );
        img3.put.contig = Some(capture_contig);
        img3.req_orientation = 2; // TopRight -> flip_x!
        let mut dst3 = [0u32; 8];
        CONTIG_CALLS.store(0, Ordering::Relaxed);
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 4, 2), 1);
        assert_eq!(CONTIG_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(LAST_FIRST_CH0.load(Ordering::Relaxed), 41);
        img3.req_orientation = 1; // TopLeft -> !flip_x, !flip_y
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 4, 2), 1);
        assert_eq!(LAST_FIRST_CH0.load(Ordering::Relaxed), 11);
        img3.row_offset = 100; // complete out-of-window clip on raw Contig path (line 1106)
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 4, 2), 1);
        img3.row_offset = 0;
        img3.req_orientation = 5; // non-TopLeft/TopRight/BotLeft/BotRight -> read_raw_contig_for_put Ok(None)
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 4, 2), 1);
        img3.row_offset = 100; // out-of-window clip on `decode_rgba_for_get` path (`1170`)
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 4, 2), 1);
        assert_eq!(TIFFRGBAImageGet(&raw mut img3, dst3.as_mut_ptr(), 0, 2), 0);
        TIFFRGBAImageEnd(&raw mut img3);
        let mut s_ras = [0u32; 8];
        assert_eq!(TIFFReadRGBAStrip(rr3, 0, s_ras.as_mut_ptr()), 1);
        assert_eq!(TIFFReadRGBAStripExt(rr3, 0, ptr::null_mut(), 0), 0);
        TIFFClose(rr3);

        // 200-channel MinIsBlack custom put.contig (eliminates spp=200/2000 heap over-read).
        let ex200 = vec![0u16; 199];
        let mut d200 = vec![0u8; 4 * 200];
        d200[0] = 77;
        write_contig_strip(&c_200, 2, 2, 200, 8, 1, Some(&ex200), &d200);
        let r200 = TIFFOpen(c_200.as_ptr(), c"r".as_ptr());
        let mut img200 = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut img200, r200, 0, emsg.as_mut_ptr()),
            1
        );
        img200.put.contig = Some(capture_contig);
        let mut dst200 = [0u32; 4];
        assert_eq!(
            TIFFRGBAImageGet(&raw mut img200, dst200.as_mut_ptr(), 2, 2),
            1
        );
        TIFFRGBAImageEnd(&raw mut img200);
        TIFFClose(r200);

        // 4. Custom `put.contig` tiled (TopRight) + corrupted tile & strip (`stoponerr = 0` & `1`).
        let wt3 = TIFFOpen(c_tile3.as_ptr(), c"w".as_ptr());
        assert_eq!(setf(wt3, 256, 20u32), 1);
        assert_eq!(setf(wt3, 257, 20u32), 1);
        assert_eq!(setf(wt3, 258, 8u32), 1);
        assert_eq!(setf(wt3, 277, 3u32), 1);
        assert_eq!(setf(wt3, 262, 2u32), 1);
        assert_eq!(setf(wt3, 284, 1u32), 1);
        assert_eq!(setf(wt3, 259, 1u32), 1);
        assert_eq!(setf(wt3, 322, 16u32), 1);
        assert_eq!(setf(wt3, 323, 16u32), 1);
        let tp = [10u8; 16 * 16 * 3];
        let ts = isize::try_from(tp.len()).unwrap();
        assert_eq!(
            TIFFWriteTile(wt3, tp.as_ptr().cast_mut().cast(), 0, 0, 0, 0),
            ts
        );
        assert_eq!(
            TIFFWriteTile(wt3, tp.as_ptr().cast_mut().cast(), 16, 0, 0, 0),
            ts
        );
        assert_eq!(
            TIFFWriteTile(wt3, tp.as_ptr().cast_mut().cast(), 0, 16, 0, 0),
            ts
        );
        assert_eq!(
            TIFFWriteTile(wt3, tp.as_ptr().cast_mut().cast(), 16, 16, 0, 0),
            ts
        );
        TIFFClose(wt3);

        let rt3 = TIFFOpen(c_tile3.as_ptr(), c"r".as_ptr());
        let mut img_t = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut img_t, rt3, 0, emsg.as_mut_ptr()),
            1
        );
        img_t.put.contig = Some(capture_contig);
        img_t.req_orientation = 2;
        let mut dst_t = [0u32; 400];
        assert_eq!(
            TIFFRGBAImageGet(&raw mut img_t, dst_t.as_mut_ptr(), 20, 20),
            1
        );
        img_t.req_orientation = 4;
        assert_eq!(
            TIFFRGBAImageGet(&raw mut img_t, dst_t.as_mut_ptr(), 20, 20),
            1
        );
        TIFFRGBAImageEnd(&raw mut img_t);
        TIFFClose(rt3);

        // Corrupt tile & strip raw IFDs (bad bytecount / OOB offset -> tile/strip error under stoponerr=0 and 1).
        let write_bad_raw = |p: &std::path::PathBuf, tiled: bool| {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            let entries: &[(u16, u16, u32, u32)] = if tiled {
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 2),
                    (277, 3, 1, 3),
                    (322, 4, 1, 2),
                    (323, 4, 1, 2),
                    (324, 4, 1, 9999),
                    (325, 4, 1, 4),
                ]
            } else {
                &[
                    (256, 4, 1, 2),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 32773),
                    (262, 3, 1, 2),
                    (273, 4, 1, 9999),
                    (277, 3, 1, 3),
                    (278, 4, 1, 2),
                    (279, 4, 1, 4),
                ]
            };
            raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in entries {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            std::fs::write(p, &raw).unwrap();
        };
        write_bad_raw(&p_bad_t, true);
        write_bad_raw(&p_bad_s, false);
        for cp in [&c_bad_t, &c_bad_s] {
            let rb = TIFFOpen(cp.as_ptr(), c"r".as_ptr());
            let mut img_b = TiffRgbaImage::default();
            assert_eq!(
                TIFFRGBAImageBegin(&raw mut img_b, rb, 0, emsg.as_mut_ptr()),
                1
            );
            img_b.put.contig = Some(capture_contig);
            let mut dst_b = [0u32; 4];
            img_b.stoponerr = 0;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img_b, dst_b.as_mut_ptr(), 2, 2),
                1
            );
            img_b.stoponerr = 1;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img_b, dst_b.as_mut_ptr(), 2, 2),
                0
            );
            TIFFRGBAImageEnd(&raw mut img_b);
            TIFFClose(rb);
        }

        // 5. Fallback `put.contig` (1-bit MinIsWhite -> `read_raw_contig_for_put` returns None -> repacks for cb_spp 1/2/4/16-bit & 2000-ch + OOM)
        // plus custom `put.separate` (3-ch NULL alpha, 4-ch non-NULL alpha, row_offset/col_offset clipping & OOM).
        write_contig_strip(&c_mono1, 4, 2, 1, 1, 0, None, &[0xF0, 0x00]);
        let rm1 = TIFFOpen(c_mono1.as_ptr(), c"r".as_ptr());
        let mut im1 = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut im1, rm1, 0, emsg.as_mut_ptr()),
            1
        );
        im1.put.contig = Some(capture_contig);
        let mut dm1 = [0u32; 8];
        for (spp, bps) in [(1u16, 8u16), (2, 8), (4, 8), (2, 16), (4, 16), (2000, 8)] {
            im1.samplesperpixel = spp;
            im1.bitspersample = bps;
            assert_eq!(TIFFRGBAImageGet(&raw mut im1, dm1.as_mut_ptr(), 4, 2), 1);
        }
        // Complete out-of-window clip returns 1 cleanly without drawing.
        im1.row_offset = 100;
        assert_eq!(TIFFRGBAImageGet(&raw mut im1, dm1.as_mut_ptr(), 4, 2), 1);
        TIFFRGBAImageEnd(&raw mut im1);
        TIFFClose(rm1);

        // Fallback `put.contig` and `put.separate` tight AllocTracker rejection.
        let opts_oom = TIFFOpenOptionsAlloc();
        TIFFOpenOptionsSetMaxSingleMemAlloc(opts_oom, 4096);
        let r_oom = TIFFOpenExt(c_mono1.as_ptr(), c"r".as_ptr(), opts_oom);
        let mut im_o = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut im_o, r_oom, 0, emsg.as_mut_ptr()),
            1
        );
        im_o.samplesperpixel = 2000;
        im_o.put.contig = Some(capture_contig);
        assert_eq!(TIFFRGBAImageGet(&raw mut im_o, dm1.as_mut_ptr(), 4, 2), 0);
        TIFFRGBAImageEnd(&raw mut im_o);
        TIFFClose(r_oom);
        TIFFOpenOptionsFree(opts_oom);

        // Cover `cabi_default_put_contig` 16-bit & Palette branches, `tag_to_f32s` Doubles/SRationals,
        // and `DirectStripCache` OJPEG & short-offset guards in `cabi_unit`.
        let (p_16, c_16) = mk("put16");
        write_contig_strip(
            &c_16,
            2,
            1,
            3,
            16,
            2,
            None,
            &[0u8, 0xFF, 0, 0x80, 0, 0x40, 0, 0x10, 0, 0x20, 0, 0x30],
        );
        let r16 = TIFFOpen(c_16.as_ptr(), c"r".as_ptr());
        let mut im16 = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut im16, r16, 0, emsg.as_mut_ptr()),
            1
        );
        let put16 = im16.put.contig.unwrap();
        let mut out16 = [0u32; 2];
        let mut px16 = [0u8, 0xFF, 0, 0x80, 0, 0x40, 0, 0x10, 0, 0x20, 0, 0x30];
        put16(
            &raw mut im16,
            out16.as_mut_ptr(),
            0,
            0,
            2,
            1,
            0,
            0,
            px16.as_mut_ptr(),
        );
        im16.photometric = 0; // MinIsWhite
        im16.alpha = 1; // premul alpha branch
        im16.samplesperpixel = 4;
        let mut px16a = [
            0u8, 0x80, 0, 0x80, 0, 0x80, 0, 0x80, 0, 0x40, 0, 0x40, 0, 0x40, 0, 0x80,
        ];
        put16(
            &raw mut im16,
            out16.as_mut_ptr(),
            0,
            0,
            2,
            1,
            0,
            0,
            px16a.as_mut_ptr(),
        );
        TIFFRGBAImageEnd(&raw mut im16);
        TIFFClose(r16);
        let _ = std::fs::remove_file(&p_16);

        let (p_pal, c_pal) = mk("putpal");
        let wpal = TIFFOpen(c_pal.as_ptr(), c"w".as_ptr());
        assert_eq!(setf(wpal, 256, 2u32), 1);
        assert_eq!(setf(wpal, 257, 1u32), 1);
        assert_eq!(setf(wpal, 258, 8u32), 1);
        assert_eq!(setf(wpal, 277, 1u32), 1);
        assert_eq!(setf(wpal, 262, 3u32), 1);
        let mut cmap = [0u16; 256];
        cmap[1] = 0xFFFF;
        assert_eq!(
            setf(wpal, 320, cmap.as_ptr(), cmap.as_ptr(), cmap.as_ptr()),
            1
        );
        let mut pal_px = [0u8, 1u8];
        assert_eq!(
            TIFFWriteEncodedStrip(wpal, 0, pal_px.as_mut_ptr().cast(), 2),
            2
        );
        TIFFClose(wpal);
        let rpal = TIFFOpen(c_pal.as_ptr(), c"r".as_ptr());
        let mut imp = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut imp, rpal, 0, emsg.as_mut_ptr()),
            1
        );
        let putp = imp.put.contig.unwrap();
        let mut outp = [0u32; 2];
        putp(
            &raw mut imp,
            outp.as_mut_ptr(),
            0,
            0,
            2,
            1,
            0,
            0,
            pal_px.as_mut_ptr(),
        );
        TIFFRGBAImageEnd(&raw mut imp);
        TIFFClose(rpal);
        let _ = std::fs::remove_file(&p_pal);

        let (p_sr, c_sr) = mk("sr_wp");
        {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            let wp_off = 8u32 + 2 + 11 * 12 + 4; // 146
            let rbw_off = wp_off + 16; // 162
            let pix_off = rbw_off + 48; // 210
            let ent: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 2),
                (257, 4, 1, 1),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 2),
                (273, 4, 1, pix_off),
                (277, 3, 1, 3),
                (278, 4, 1, 1),
                (279, 4, 1, 6),
                (318, 12, 2, wp_off),  // WhitePoint DOUBLE
                (532, 10, 6, rbw_off), // ReferenceBlackWhite SRATIONAL
            ];
            raw.extend_from_slice(&u16::try_from(ent.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            for d in [0.3127f64, 0.3290f64] {
                raw.extend_from_slice(&d.to_le_bytes());
            }
            for sr in [0i32, 1, 255, 1, 0, 1, 255, 1, 0, 1, 255, 1] {
                raw.extend_from_slice(&sr.to_le_bytes());
            }
            raw.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
            std::fs::write(&p_sr, &raw).unwrap();
            let rsr = TIFFOpen(c_sr.as_ptr(), c"r".as_ptr());
            let mut out_sr = [0u32; 2];
            assert_eq!(
                TIFFReadRGBAImageOriented(rsr, 2, 1, out_sr.as_mut_ptr(), 1, 1),
                1
            );
            TIFFClose(rsr);
            let _ = std::fs::remove_file(&p_sr);
        }

        let (p_oj, c_oj) = mk("ojpeg");
        {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            let pay = 8u32 + 2 + 9 * 12 + 4;
            let ent: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 2),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 6), // OJPEG
                (262, 3, 1, 1),
                (273, 4, 1, pay),
                (277, 3, 1, 1),
                (278, 4, 1, 1), // 2 strips -> short StripOffsets count=1 triggers 540..543 too if comp!=6
                (279, 4, 1, 4),
            ];
            raw.extend_from_slice(&u16::try_from(ent.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            raw.resize(pay as usize + 8, 0);
            std::fs::write(&p_oj, &raw).unwrap();
            let roj = TIFFOpen(c_oj.as_ptr(), c"r".as_ptr());
            let mut ob = [0u8; 4];
            assert_eq!(TIFFReadRawStrip(roj, 0, ob.as_mut_ptr().cast(), 4), 4);
            TIFFClose(roj);

            // Change comp -> 1 while keeping 2 strips with 1 offset -> hits `off_err || bc_err` (`540..543`).
            raw[10 + 3 * 12 + 8] = 1;
            std::fs::write(&p_oj, &raw).unwrap();
            let rsh = TIFFOpen(c_oj.as_ptr(), c"r".as_ptr());
            assert_eq!(TIFFReadRawStrip(rsh, 0, ob.as_mut_ptr().cast(), 4), 4);
            TIFFClose(rsh);
            let _ = std::fs::remove_file(&p_oj);
        }

        let write_sep_strip =
            |cpath: &CString, w: u32, h: u32, planes: &[&[u8]], extra: Option<&[u16]>| {
                let t = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
                assert!(!t.is_null());
                assert_eq!(setf(t, 256, w), 1);
                assert_eq!(setf(t, 257, h), 1);
                assert_eq!(setf(t, 258, 8u32), 1);
                assert_eq!(setf(t, 277, u32::try_from(planes.len()).unwrap()), 1);
                assert_eq!(setf(t, 262, 2u32), 1);
                assert_eq!(setf(t, 284, 2u32), 1); // PlanarConfig = Separate
                assert_eq!(setf(t, 259, 1u32), 1);
                assert_eq!(setf(t, 278, h), 1);
                if let Some(ex) = extra {
                    assert_eq!(
                        setf(t, 338, u32::try_from(ex.len()).unwrap(), ex.as_ptr()),
                        1
                    );
                }
                for (strip_idx, plane) in planes.iter().enumerate() {
                    assert_eq!(
                        TIFFWriteEncodedStrip(
                            t,
                            u32::try_from(strip_idx).unwrap(),
                            plane.as_ptr().cast_mut().cast(),
                            isize::try_from(plane.len()).unwrap(),
                        ),
                        isize::try_from(plane.len()).unwrap()
                    );
                }
                TIFFClose(t);
            };

        write_sep_strip(&c_sep3, 4, 2, &[&[11u8; 8], &[22u8; 8], &[33u8; 8]], None);
        let r_sep3 = TIFFOpen(c_sep3.as_ptr(), c"r".as_ptr());
        let mut is3 = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut is3, r_sep3, 0, emsg.as_mut_ptr()),
            1
        );
        assert_eq!(is3.is_contig, 0);
        assert_eq!(is3.alpha, 0);
        is3.put.separate = Some(capture_separate);
        let mut ds3 = [0u32; 8];
        SEP_CALLS.store(0, Ordering::Relaxed);
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ds3.as_mut_ptr(), 4, 2), 1);
        assert_eq!(SEP_CALLS.load(Ordering::Relaxed), 1);
        assert!(SEP_ALPHA_WAS_NULL.load(Ordering::Relaxed));

        // Partial clip (`row_offset=1, col_offset=1` and negative offsets) on custom `put.separate`.
        is3.row_offset = 1;
        is3.col_offset = 1;
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ds3.as_mut_ptr(), 4, 2), 1);
        is3.row_offset = -1;
        is3.col_offset = -1;
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ds3.as_mut_ptr(), 4, 2), 0);
        is3.put.separate = None;
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ds3.as_mut_ptr(), 4, 2), 0);
        is3.row_offset = 0;
        is3.col_offset = 0;
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ds3.as_mut_ptr(), 4, 2), 1);
        assert_eq!(TIFFRGBAImageGet(&raw mut is3, ptr::null_mut(), 4, 2), 0);
        TIFFRGBAImageEnd(&raw mut is3);
        TIFFClose(r_sep3);

        write_sep_strip(
            &c_rgba4,
            32,
            32,
            &[&[10u8; 1024], &[20u8; 1024], &[30u8; 1024], &[0x77u8; 1024]],
            Some(&[1]),
        );
        let r_sep4 = TIFFOpen(c_rgba4.as_ptr(), c"r".as_ptr());
        let mut is4 = TiffRgbaImage::default();
        assert_eq!(
            TIFFRGBAImageBegin(&raw mut is4, r_sep4, 0, emsg.as_mut_ptr()),
            1
        );
        assert_eq!(is4.is_contig, 0);
        assert_eq!(is4.alpha, 1);
        is4.put.separate = Some(capture_separate);
        let mut ds4 = [0u32; 1024];
        assert_eq!(TIFFRGBAImageGet(&raw mut is4, ds4.as_mut_ptr(), 32, 32), 1);
        assert!(!SEP_ALPHA_WAS_NULL.load(Ordering::Relaxed));
        assert_eq!((ds4[0] >> 24) & 0xFF, 0x77);
        TIFFRGBAImageEnd(&raw mut is4);
        TIFFClose(r_sep4);

        let (p_sep1, c_sep1) = mk("sep1_oom");
        write_contig_strip(&c_sep1, 32, 32, 1, 1, 1, None, &[0u8; 4 * 32]);

        let mut hit_sep_oom = false;
        for max_cum in (4096isize..=16384).rev().step_by(256) {
            let opts_soom = TIFFOpenOptionsAlloc();
            TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts_soom, max_cum);
            let r_soom = TIFFOpenExt(c_sep1.as_ptr(), c"r".as_ptr(), opts_soom);
            TIFFOpenOptionsFree(opts_soom);
            if r_soom.is_null() {
                continue;
            }
            let mut is_o = TiffRgbaImage::default();
            if TIFFRGBAImageBegin(&raw mut is_o, r_soom, 0, emsg.as_mut_ptr()) == 1 {
                is_o.is_contig = 0;
                is_o.alpha = 1;
                is_o.put.separate = Some(capture_separate);
                if TIFFRGBAImageGet(&raw mut is_o, ds4.as_mut_ptr(), 32, 32) == 0 {
                    hit_sep_oom = true;
                }
                TIFFRGBAImageEnd(&raw mut is_o);
            }
            TIFFClose(r_soom);
            if hit_sep_oom {
                break;
            }
        }
        assert!(hit_sep_oom);
        let _ = std::fs::remove_file(&p_sep1);
    }

    TIFFSetErrorHandler(prev_err);
    for p in [
        p_cmyk3, p_cmyk11, p_cmyk5, p_rgb4, p_rgb4u, p_rgb3, p_200, p_tile3, p_bad_t, p_bad_s,
        p_mono1, p_sep3, p_rgba4,
    ] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn w3b3_remediation_round3_regressions() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    type FaxFillFn = unsafe extern "C" fn(*mut u8, *mut u32, *mut u32, u32);
    static CAPTURED_ALPHA: AtomicUsize = AtomicUsize::new(0);
    static SGI_PUT_CALLED: AtomicBool = AtomicBool::new(false);

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn raw_sep_probe(
        img: *mut TiffRgbaImage,
        raster: *mut u32,
        _x: u32,
        _y: u32,
        width: u32,
        height: u32,
        fromskew: i32,
        toskew: i32,
        mut red: *mut u8,
        mut green: *mut u8,
        mut blue: *mut u8,
        mut alpha: *mut u8,
    ) {
        unsafe {
            CAPTURED_ALPHA.store(
                usize::try_from((*img).alpha).unwrap_or(0),
                Ordering::Relaxed,
            );
            let mut dst = raster;
            let width_i = isize::try_from(width).unwrap_or(0);
            for row in 0..height {
                for col in 0..width as usize {
                    let av = if alpha.is_null() {
                        0xFF
                    } else {
                        *alpha.add(col)
                    };
                    let px = u32::from(*red.add(col))
                        | (u32::from(*green.add(col)) << 8)
                        | (u32::from(*blue.add(col)) << 16)
                        | (u32::from(av) << 24);
                    *dst.add(col) = px;
                }
                if row + 1 < height {
                    let sstep = width_i + fromskew as isize;
                    let dstep = width_i + toskew as isize;
                    red = red.offset(sstep);
                    green = green.offset(sstep);
                    blue = blue.offset(sstep);
                    if !alpha.is_null() {
                        alpha = alpha.offset(sstep);
                    }
                    dst = dst.offset(dstep);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn sgi_put_cb(
        _img: *mut TiffRgbaImage,
        raster: *mut u32,
        _x: u32,
        _y: u32,
        width: u32,
        height: u32,
        _fs: i32,
        _ts: i32,
        cp: *mut u8,
    ) {
        SGI_PUT_CALLED.store(true, Ordering::Relaxed);
        if !cp.is_null() && !raster.is_null() && width > 0 && height > 0 {
            unsafe { *raster = 0xFF00_0000 | u32::from(*cp) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn custom_clip_contig(
        _img: *mut TiffRgbaImage,
        raster: *mut u32,
        _x: u32,
        _y: u32,
        width: u32,
        height: u32,
        fromskew: i32,
        toskew: i32,
        mut cp: *mut u8,
    ) {
        unsafe {
            let mut dst = raster;
            let width_i = isize::try_from(width).unwrap_or(0);
            for row in 0..height {
                for col in 0..width as usize {
                    let p = cp.add(col * 3);
                    *dst.add(col) = u32::from(*p)
                        | (u32::from(*p.add(1)) << 8)
                        | (u32::from(*p.add(2)) << 16)
                        | 0xFF00_0000;
                }
                if row + 1 < height {
                    cp = cp.offset((width_i + fromskew as isize) * 3);
                    dst = dst.offset(width_i + toskew as isize);
                }
            }
        }
    }

    let _guard = lock_hooks();
    let prev_err = TIFFSetErrorHandler(Some(test_err_cb));
    let setf = set_field_fn();
    let getf = get_field_fn();
    let mk = |tag: &str| temp_tif(&format!("w3b3_r3_{tag}"));

    // SAFETY: All TIFF handles, varargs, and pixel buffers are scoped and bounds-checked.
    unsafe {
        // 1. SAFE-S1T22-W3R3-001 + 006: stale dir_cache invalidation across SAMPLESPERPIXEL,
        // BITSPERSAMPLE, EXTRASAMPLES, TIFFMergeFieldInfo, tight try_pad_vec_to_spp, and FAXFILLFUNC.
        {
            let (p_dc, c_dc) = mk("dircache");
            let w = TIFFOpen(c_dc.as_ptr(), c"w".as_ptr());
            assert!(!w.is_null());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 2u32), 1);
            assert_eq!(setf(w, 258, 4u32), 1);
            assert_eq!(setf(w, 277, 1u32), 1);
            assert_eq!(setf(w, 262, 3u32), 1);
            assert_eq!(setf(w, 340, 0.25f64), 1); // SMINSAMPLEVALUE (len=1 while spp=1)
            assert_eq!(setf(w, 341, 0.75f64), 1); // SMAXSAMPLEVALUE
            assert_eq!(setf(w, 65563, 1u32), 1); // PERSAMPLE_MULTI (stays len=1 in TagStore since spp=1)

            let mut smin_p: *const f64 = ptr::null();
            let mut smax_p: *const f64 = ptr::null();
            assert_eq!(getf(w, 340, &raw mut smin_p), 1);
            assert_eq!(getf(w, 341, &raw mut smax_p), 1);
            assert!((*smin_p - 0.25).abs() < 1e-12);
            assert!((*smax_p - 0.75).abs() < 1e-12);

            // Increasing SAMPLESPERPIXEL from 1 -> 4 must invalidate SMINSAMPLEVALUE/SMAXSAMPLEVALUE
            // and rebuild 4-element arrays via `try_pad_vec_to_spp`.
            assert_eq!(setf(w, 277, 4u32), 1);
            assert_eq!(getf(w, 340, &raw mut smin_p), 1);
            assert_eq!(getf(w, 341, &raw mut smax_p), 1);
            for i in 0..4 {
                assert!((*smin_p.add(i) - 0.25).abs() < 1e-12);
                assert!((*smax_p.add(i) - 0.75).abs() < 1e-12);
            }

            // If SMINSAMPLEVALUE has 2 elements cached for spp=2 and spp increases to 5,
            // stale 2-element cache must be invalidated and short vector rejected (`0`, no OOB read).
            assert_eq!(setf(w, 277, 2u32), 1);
            let two_mins = [0.1f64, 0.2f64];
            assert_eq!(setf(w, 340, two_mins.as_ptr()), 1);
            assert_eq!(getf(w, 340, &raw mut smin_p), 1);
            assert_eq!(setf(w, 277, 5u32), 1);
            assert_eq!(getf(w, 340, &raw mut smin_p), 0);
            assert_eq!(setf(w, 277, 4u32), 1);

            // COLORMAP & TRANSFERFUNCTION under BITSPERSAMPLE = 4 -> 8 (invalidate + split_u16_bufs rebuild).
            let mut cmap256_r = [0u16; 256];
            let mut cmap256_g = [0u16; 256];
            let mut cmap256_b = [0u16; 256];
            for i in 0..256 {
                cmap256_r[i] = (i as u16) * 10;
                cmap256_g[i] = (i as u16) * 20;
                cmap256_b[i] = (i as u16) * 30;
            }
            // Write 256-entry tables while bps=4 (initially caches 16-entry slices), then bump bps=8 -> must rebuild 256!
            let mut tf256_r = [1u16; 256];
            let mut tf256_g = [2u16; 256];
            let mut tf256_b = [3u16; 256];
            tf256_r[255] = 0xBEEF;
            tf256_g[255] = 0xCAFE;
            tf256_b[255] = 0xBABE;
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(
                setf(
                    w,
                    320,
                    cmap256_r.as_ptr(),
                    cmap256_g.as_ptr(),
                    cmap256_b.as_ptr()
                ),
                1
            );
            assert_eq!(
                setf(w, 301, tf256_r.as_ptr(), tf256_g.as_ptr(), tf256_b.as_ptr()),
                1
            );
            // Temporarily switch bps=4 (path 1) -> caches 16-entry slice in split_u16_bufs.
            assert_eq!(setf(w, 258, 4u32), 1);
            let (mut r_cm, mut g_cm, mut b_cm): (*const u16, *const u16, *const u16) =
                (ptr::null(), ptr::null(), ptr::null());
            assert_eq!(getf(w, 320, &raw mut r_cm, &raw mut g_cm, &raw mut b_cm), 1);
            assert_eq!(*r_cm.add(15), 150);
            // Switch bps back to 8 (path 1) -> must invalidate & rebuild 256-entry slices.
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(getf(w, 320, &raw mut r_cm, &raw mut g_cm, &raw mut b_cm), 1);
            assert_eq!(*r_cm.add(255), 2550);
            assert_eq!(*g_cm.add(255), 5100);
            assert_eq!(*b_cm.add(255), 7650);

            // Path 2 (`is_scalar` with `has_custom_override = true`) + Path 3 (EXTRASAMPLES) + TIFFMergeFieldInfo cache invalidation.
            let nm_c = c"W3R3Custom".as_ptr().cast_mut();
            let mut fi_u8 = TiffFieldInfo {
                field_tag: 65355,
                field_readcount: -1,
                field_writecount: -1,
                field_type: TiffDataTypeRaw(1), // BYTE
                field_bit: 100,
                field_oktochange: 1,
                field_passcount: 1,
                field_name: nm_c,
            };
            assert_eq!(TIFFMergeFieldInfo(w, &raw const fi_u8, 1), 0);
            let raw_b = [1u8, 2, 3, 4];
            assert_eq!(setf(w, 65355, 4u32, raw_b.as_ptr()), 1);
            let mut cnt_out: u16 = 0;
            let mut ptr_out: *const c_void = ptr::null();
            assert_eq!(getf(w, 65355, &raw mut cnt_out, &raw mut ptr_out), 1);
            assert_eq!(cnt_out, 4);
            // Re-merge custom tag as SHORT -> must invalidate cached u8_bufs in dir_cache!
            fi_u8.field_type = TiffDataTypeRaw(3); // SHORT
            assert_eq!(TIFFMergeFieldInfo(w, &raw const fi_u8, 1), 0);
            let raw_s = [0x1122u16, 0x3344];
            assert_eq!(setf(w, 65355, 2u32, raw_s.as_ptr()), 1);
            assert_eq!(getf(w, 65355, &raw mut cnt_out, &raw mut ptr_out), 1);
            assert_eq!(cnt_out, 2);
            assert_eq!(*(ptr_out.cast::<u16>()), 0x1122);

            // Now `has_custom_override` is true, so scalar writes hit `is_scalar` (path 2).
            assert_eq!(setf(w, 258, 4u32), 1);
            let (mut t0, mut t1, mut t2): (*const u16, *const u16, *const u16) =
                (ptr::null(), ptr::null(), ptr::null());
            assert_eq!(getf(w, 301, &raw mut t0, &raw mut t1, &raw mut t2), 1);
            assert_eq!(*t0.add(15), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(getf(w, 301, &raw mut t0, &raw mut t1, &raw mut t2), 1);
            assert_eq!(*t0.add(255), 0xBEEF);
            assert_eq!(*t1.add(255), 0xCAFE);
            assert_eq!(*t2.add(255), 0xBABE);

            // Path 3: EXTRASAMPLES invalidates TRANSFERFUNCTION.
            let ex1 = [0u16];
            assert_eq!(setf(w, 338, 1u32, ex1.as_ptr()), 1);
            assert_eq!(getf(w, 301, &raw mut t0, &raw mut t1, &raw mut t2), 1);
            assert_eq!(*t0.add(255), 0xBEEF);

            // FAXFILLFUNC (65540) default callback retrieval & invocation.
            assert_eq!(setf(w, 259, 3u32), 1); // COMPRESSION_CCITTFAX3 enables TIFFTAG_FAXFILLFUNC
            let mut fax_fn_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(getf(w, 65540, &raw mut fax_fn_ptr), 1);
            assert!(!fax_fn_ptr.is_null());
            let fax_fn: FaxFillFn = std::mem::transmute(fax_fn_ptr);
            let mut fax_buf = [0u8; 2];
            let mut runs = [0u32, 8u32, 0u32];
            fax_fn(
                fax_buf.as_mut_ptr(),
                runs.as_mut_ptr(),
                runs.as_mut_ptr().add(2),
                8,
            );
            assert_eq!(fax_buf[0], 0xFF);
            // Null/empty bounds return cleanly without panicking.
            fax_fn(ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), 8);

            TIFFCleanup(w);
            let _ = std::fs::remove_file(&p_dc);
        }

        // Tight memory limit rejection on `try_pad_vec_to_spp` via `SMINSAMPLEVALUE` + `PERSAMPLE_MULTI`.
        {
            let (p_pad_oom, c_pad_oom) = mk("pad_oom");
            let opts = TIFFOpenOptionsAlloc();
            TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 16); // < 4 * 8 = 32 bytes
            let w = TIFFOpenExt(c_pad_oom.as_ptr(), c"w".as_ptr(), opts);
            TIFFOpenOptionsFree(opts);
            assert!(!w.is_null());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 1u32), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(setf(w, 277, 1u32), 1);
            assert_eq!(setf(w, 262, 2u32), 1);
            assert_eq!(setf(w, 340, 0.5f64), 1);
            assert_eq!(setf(w, 65563, 1u32), 1); // PERSAMPLE_MULTI succeeds with spp=1 (8 <= 16)
            assert_eq!(setf(w, 277, 4u32), 1); // Bump spp=4 -> try_pad_vec_to_spp(32 > 16) rejects!
            let mut smin_p: *const f64 = ptr::null();
            assert_eq!(getf(w, 340, &raw mut smin_p), 0);
            TIFFCleanup(w);
            let _ = std::fs::remove_file(&p_pad_oom);
        }

        // 2 & 4. S1-T22-CONF-W3B3-001 + SAFE-S1T22-W3R3-002:
        // - Exact `bitdepth_16_to_8` and `ua_to_aa` in `cabi_default_put_contig` / `cabi_default_put_separate`.
        // - Custom `put.separate`: un-premultiplied raw planes + preserved `img.alpha`, 16-bit separate RGB,
        //   MinIsWhite/MinIsBlack separate, tiled separate, `!stop_on_err` error reporting, and YCbCr fallback.
        {
            // Direct `cabi_default_put_contig` 16-bit & UNASSALPHA precision check.
            let (p_16u, c_16u) = mk("contig_16_ua");
            let w = TIFFOpen(c_16u.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 2u32), 1);
            assert_eq!(setf(w, 258, 16u32), 1);
            assert_eq!(setf(w, 277, 4u32), 1);
            assert_eq!(setf(w, 262, 2u32), 1);
            let ex_ua = [2u16]; // UNASSALPHA
            assert_eq!(setf(w, 338, 1u32, ex_ua.as_ptr()), 1);
            // Value 0x00FF -> bitdepth_16_to_8 = 1 (whereas >> 8 gave 0).
            // Value 0x7FFF -> bitdepth_16_to_8 = 128 (whereas >> 8 gave 127).
            // With alpha = 0x8080 -> 128: ua_to_aa(1, 128) = (128+127)/255 = 1 (old div255 gave 0!).
            let px0 = [0x00FFu16, 0x7FFFu16, 0xFFFFu16, 0x8080u16];
            let row: Vec<u16> = px0.iter().copied().chain(px0).collect();
            assert_eq!(
                TIFFWriteScanline(w, row.as_ptr().cast_mut().cast(), 0, 0),
                1
            );
            assert_eq!(
                TIFFWriteScanline(w, row.as_ptr().cast_mut().cast(), 1, 0),
                1
            );
            TIFFClose(w);

            let r = TIFFOpen(c_16u.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0 as c_char; 1024];
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);
            assert_eq!(img.alpha, 2);
            let mut out = [0u32; 4];
            let put_c = img.put.contig.unwrap();
            let mut raw_row = [
                0x00FFu16, 0x7FFFu16, 0xFFFFu16, 0x8080u16, 0x00FFu16, 0x7FFFu16, 0xFFFFu16,
                0x8080u16,
            ];
            // Invoke on 2x2 with skews (fromskew=0, toskew=0) -> exercises row+1 < height guard & ua_to_aa.
            put_c(
                &raw mut img,
                out.as_mut_ptr(),
                0,
                0,
                2,
                1,
                1,
                1,
                raw_row.as_mut_ptr().cast(),
            );
            let [rv, gv, bv, av] = out[0].to_le_bytes();
            assert_eq!((rv, gv, bv, av), (1, 64, 128, 128));
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_16u);
        }

        {
            // Direct `cabi_default_put_separate` ua_to_aa(1, 128) == 1 check.
            let (p_spu, c_spu) = mk("sep_ua");
            let w = TIFFOpen(c_spu.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 2u32), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(setf(w, 277, 4u32), 1);
            assert_eq!(setf(w, 262, 2u32), 1);
            assert_eq!(setf(w, 284, 2u32), 1); // Separate
            assert_eq!(setf(w, 278, 2u32), 1);
            let ex_ua = [2u16];
            assert_eq!(setf(w, 338, 1u32, ex_ua.as_ptr()), 1);
            // Pixel values: R=1, G=255, B=100, A=128 (distinct per pixel).
            let mut pl_r = [1u8, 2, 3, 4];
            let mut pl_g = [255u8, 200, 150, 100];
            let mut pl_b = [100u8, 80, 60, 40];
            let mut pl_a = [128u8, 128, 255, 128];
            for (s, pl) in [&mut pl_r, &mut pl_g, &mut pl_b, &mut pl_a]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    TIFFWriteEncodedStrip(w, s as u32, pl.as_mut_ptr().cast(), 4),
                    4
                );
            }
            TIFFClose(w);

            // First check default `put.separate` ua_to_aa(1, 128) == 1.
            let r = TIFFOpen(c_spu.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0 as c_char; 1024];
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);
            assert_eq!(img.alpha, 2);
            let put_s = img.put.separate.unwrap();
            let mut out = [0u32; 4];
            put_s(
                &raw mut img,
                out.as_mut_ptr(),
                0,
                0,
                2,
                2,
                0,
                0,
                pl_r.as_mut_ptr(),
                pl_g.as_mut_ptr(),
                pl_b.as_mut_ptr(),
                pl_a.as_mut_ptr(),
            );
            assert_eq!(out[0].to_le_bytes(), [1, 128, 50, 128]);

            // Now install custom `put.separate` and verify it receives RAW un-premultiplied planes
            // AND `img.alpha` remains 2!
            CAPTURED_ALPHA.store(0, Ordering::Relaxed);
            img.put.separate = Some(raw_sep_probe);
            img.req_orientation = 1; // TopLeft -> pixel 0 is (1, 255, 100, 128) unpremultiplied!
            let mut got_raw = [0u32; 4];
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, got_raw.as_mut_ptr(), 2, 2),
                1
            );
            assert_eq!(CAPTURED_ALPHA.load(Ordering::Relaxed), 2);
            assert_eq!(img.alpha, 2);
            assert_eq!(got_raw[0].to_le_bytes(), [1, 255, 100, 128]);
            assert_eq!(got_raw[1].to_le_bytes(), [2, 200, 80, 128]);
            assert_eq!(got_raw[2].to_le_bytes(), [3, 150, 60, 255]);
            assert_eq!(got_raw[3].to_le_bytes(), [4, 100, 40, 128]);

            // Also test BotLeft (flip_y) + TopRight (flip_x) on raw separate.
            img.req_orientation = 4; // BotLeft: row 0 becomes source row 1 -> (3, 150, 60, 255)
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, got_raw.as_mut_ptr(), 2, 2),
                1
            );
            assert_eq!(got_raw[0].to_le_bytes(), [3, 150, 60, 255]);
            img.req_orientation = 2; // TopRight: col 0 becomes source col 1 -> (2, 200, 80, 128)
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, got_raw.as_mut_ptr(), 2, 2),
                1
            );
            assert_eq!(got_raw[0].to_le_bytes(), [2, 200, 80, 128]);

            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_spu);
        }

        {
            // 16-bit Separate RGB + Tiled Separate + MinIsWhite Separate (with & without alpha) + !stop_on_err.
            let (p_s16, c_s16) = mk("sep16_tile");
            let w = TIFFOpen(c_s16.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 2u32), 1);
            assert_eq!(setf(w, 258, 16u32), 1);
            assert_eq!(setf(w, 277, 3u32), 1);
            assert_eq!(setf(w, 262, 2u32), 1);
            assert_eq!(setf(w, 284, 2u32), 1);
            assert_eq!(setf(w, 322, 16u32), 1);
            assert_eq!(setf(w, 323, 16u32), 1);
            let mut tile_r = [0u16; 256];
            let mut tile_g = [0u16; 256];
            let mut tile_b = [0u16; 256];
            tile_r[0] = 0x00FF; // bitdepth_16_to_8 -> 1 (>> 8 was 0)
            tile_g[0] = 0xFF00; // bitdepth_16_to_8 -> 254 (>> 8 was 255)
            tile_b[0] = 0xFFFF; // -> 255
            for (ti, tp) in [&mut tile_r, &mut tile_g, &mut tile_b]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    TIFFWriteEncodedTile(w, ti as u32, tp.as_mut_ptr().cast(), 512),
                    512
                );
            }
            TIFFClose(w);

            let r = TIFFOpen(c_s16.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0 as c_char; 1024];
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);
            img.put.separate = Some(raw_sep_probe);
            img.req_orientation = 1;
            let mut out = [0u32; 4];
            assert_eq!(TIFFRGBAImageGet(&raw mut img, out.as_mut_ptr(), 2, 2), 1);
            assert_eq!(out[0].to_le_bytes(), [1, 254, 255, 255]);
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_s16);

            // MinIsWhite separate with alpha (spp=2, UNASSALPHA): sample 0 inverted, sample 1 NOT inverted.
            let (p_mw, c_mw) = mk("sep_miniswhite");
            let w = TIFFOpen(c_mw.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 1u32), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(setf(w, 277, 2u32), 1);
            assert_eq!(setf(w, 262, 0u32), 1); // MinIsWhite
            assert_eq!(setf(w, 284, 2u32), 1);
            let ex = [2u16];
            assert_eq!(setf(w, 338, 1u32, ex.as_ptr()), 1);
            let mut p0 = [10u8, 255];
            let mut p1 = [128u8, 200];
            assert_eq!(TIFFWriteEncodedStrip(w, 0, p0.as_mut_ptr().cast(), 2), 2);
            assert_eq!(TIFFWriteEncodedStrip(w, 1, p1.as_mut_ptr().cast(), 2), 2);
            TIFFClose(w);

            let r = TIFFOpen(c_mw.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);
            assert_eq!(img.alpha, 2);
            img.put.separate = Some(raw_sep_probe);
            img.req_orientation = 1;
            let mut out2 = [0u32; 2];
            assert_eq!(TIFFRGBAImageGet(&raw mut img, out2.as_mut_ptr(), 2, 1), 1);
            assert_eq!(out2[0].to_le_bytes(), [245, 245, 245, 128]);
            assert_eq!(out2[1].to_le_bytes(), [0, 0, 0, 200]);
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_mw);

            // Corrupt separate strip & tile under `stoponerr = 0` and `stoponerr = 1`.
            for is_tiled in [false, true] {
                let (p_sb, c_sb) = mk(if is_tiled {
                    "sep_bad_tile"
                } else {
                    "sep_bad_strip"
                });
                let mut raw = Vec::new();
                raw.extend_from_slice(b"II*\0");
                raw.extend_from_slice(&8u32.to_le_bytes());
                let pay = 8u32 + 2 + 10 * 12 + 4;
                let ent: &[(u16, u16, u32, u32)] = if is_tiled {
                    &[
                        (256, 4, 1, 2),
                        (257, 4, 1, 2),
                        (258, 3, 1, 8),
                        (259, 3, 1, 32773),
                        (262, 3, 1, 2),
                        (277, 3, 1, 3),
                        (284, 3, 1, 2), // Separate
                        (322, 4, 1, 2),
                        (323, 4, 1, 2),
                        (324, 4, 3, pay),
                    ]
                } else {
                    &[
                        (256, 4, 1, 2),
                        (257, 4, 1, 2),
                        (258, 3, 1, 8),
                        (259, 3, 1, 32773),
                        (262, 3, 1, 2),
                        (273, 4, 3, pay),
                        (277, 3, 1, 3),
                        (278, 4, 1, 2),
                        (279, 4, 3, pay + 12),
                        (284, 3, 1, 2), // Separate
                    ]
                };
                raw.extend_from_slice(&u16::try_from(ent.len()).unwrap().to_le_bytes());
                for &(t, ty, cnt, val) in ent {
                    raw.extend_from_slice(&t.to_le_bytes());
                    raw.extend_from_slice(&ty.to_le_bytes());
                    raw.extend_from_slice(&cnt.to_le_bytes());
                    raw.extend_from_slice(&val.to_le_bytes());
                }
                raw.extend_from_slice(&0u32.to_le_bytes());
                // Append OOB offsets & bytecounts (for tiled, tag 325 needed too -> overwrite properly).
                if is_tiled {
                    raw.clear();
                    raw.extend_from_slice(b"II*\0");
                    raw.extend_from_slice(&8u32.to_le_bytes());
                    let pay_t = 8u32 + 2 + 11 * 12 + 4;
                    let ent_t: &[(u16, u16, u32, u32)] = &[
                        (256, 4, 1, 2),
                        (257, 4, 1, 2),
                        (258, 3, 1, 8),
                        (259, 3, 1, 32773),
                        (262, 3, 1, 2),
                        (277, 3, 1, 3),
                        (284, 3, 1, 2),
                        (322, 4, 1, 2),
                        (323, 4, 1, 2),
                        (324, 4, 3, pay_t),
                        (325, 4, 3, pay_t + 12),
                    ];
                    raw.extend_from_slice(&u16::try_from(ent_t.len()).unwrap().to_le_bytes());
                    for &(t, ty, cnt, val) in ent_t {
                        raw.extend_from_slice(&t.to_le_bytes());
                        raw.extend_from_slice(&ty.to_le_bytes());
                        raw.extend_from_slice(&cnt.to_le_bytes());
                        raw.extend_from_slice(&val.to_le_bytes());
                    }
                    raw.extend_from_slice(&0u32.to_le_bytes());
                }
                for _ in 0..3 {
                    raw.extend_from_slice(&9999u32.to_le_bytes());
                }
                for _ in 0..3 {
                    raw.extend_from_slice(&4u32.to_le_bytes());
                }
                std::fs::write(&p_sb, &raw).unwrap();

                let rsb = TIFFOpen(c_sb.as_ptr(), c"r".as_ptr());
                let mut img = TiffRgbaImage::default();
                assert_eq!(
                    TIFFRGBAImageBegin(&raw mut img, rsb, 0, emsg.as_mut_ptr()),
                    1
                );
                img.put.separate = Some(raw_sep_probe);
                let mut out_b = [0u32; 4];
                let prev_hits = ERR_HITS.load(Ordering::Relaxed);
                img.stoponerr = 0;
                assert_eq!(TIFFRGBAImageGet(&raw mut img, out_b.as_mut_ptr(), 2, 2), 1);
                assert!(ERR_HITS.load(Ordering::Relaxed) > prev_hits);
                img.stoponerr = 1;
                assert_eq!(TIFFRGBAImageGet(&raw mut img, out_b.as_mut_ptr(), 2, 2), 0);
                TIFFRGBAImageEnd(&raw mut img);
                TIFFClose(rsb);
                let _ = std::fs::remove_file(&p_sb);
            }

            // Separate CMYK (Photometric=5) fallback through `decode_rgba_for_get` with custom `put.separate`.
            let (p_cmyk_s, c_cmyk_s) = mk("sep_cmyk_fb");
            let wl = TIFFOpen(c_cmyk_s.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(wl, 256, 2u32), 1);
            assert_eq!(setf(wl, 257, 1u32), 1);
            assert_eq!(setf(wl, 258, 8u32), 1);
            assert_eq!(setf(wl, 277, 4u32), 1);
            assert_eq!(setf(wl, 262, 5u32), 1); // PHOTOMETRIC_SEPARATED (CMYK)
            assert_eq!(setf(wl, 284, 2u32), 1); // Separate
            let mut c_pl = [0u8, 0];
            let mut m_pl = [255u8, 255];
            let mut y_pl = [255u8, 255];
            let mut k_pl = [0u8, 0];
            assert_eq!(TIFFWriteEncodedStrip(wl, 0, c_pl.as_mut_ptr().cast(), 2), 2);
            assert_eq!(TIFFWriteEncodedStrip(wl, 1, m_pl.as_mut_ptr().cast(), 2), 2);
            assert_eq!(TIFFWriteEncodedStrip(wl, 2, y_pl.as_mut_ptr().cast(), 2), 2);
            assert_eq!(TIFFWriteEncodedStrip(wl, 3, k_pl.as_mut_ptr().cast(), 2), 2);
            TIFFClose(wl);

            let rl = TIFFOpen(c_cmyk_s.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            assert_eq!(
                TIFFRGBAImageBegin(&raw mut img, rl, 0, emsg.as_mut_ptr()),
                1
            );
            img.put.separate = Some(raw_sep_probe);
            let mut out_cmyk = [0u32; 2];
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, out_cmyk.as_mut_ptr(), 2, 1),
                1
            );
            assert_eq!(out_cmyk[0].to_le_bytes(), [255, 0, 0, 255]);
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(rl);
            let _ = std::fs::remove_file(&p_cmyk_s);
        }

        // 3. SAFE-S1T22-W3R3-003: LogLuv + SGILOGDATAFMT_8BIT with custom `put.contig` falls back cleanly.
        {
            let (p_sgi, c_sgi) = mk("logluv_put");
            let w = TIFFOpen(c_sgi.as_ptr(), c"w".as_ptr());
            assert!(!w.is_null());
            assert_eq!(setf(w, 256, 2u32), 1);
            assert_eq!(setf(w, 257, 2u32), 1);
            assert_eq!(setf(w, 258, 16u32), 1);
            assert_eq!(setf(w, 277, 3u32), 1);
            assert_eq!(setf(w, 262, 32845u32), 1); // PHOTOMETRIC_LOGLUV
            assert_eq!(setf(w, 259, 34676u32), 1); // COMPRESSION_SGILOG
            assert_eq!(setf(w, 65560, 1i32), 1); // SGILOGDATAFMT_16BIT
            let mut sgi_px = [100i16; 12];
            assert_eq!(
                TIFFWriteEncodedStrip(w, 0, sgi_px.as_mut_ptr().cast(), 24),
                24
            );
            TIFFClose(w);

            let r = TIFFOpen(c_sgi.as_ptr(), c"r".as_ptr());
            assert_eq!(setf(r, 65560, 3i32), 1); // SGILOGDATAFMT_8BIT
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0 as c_char; 1024];
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);
            img.put.contig = Some(sgi_put_cb);
            let mut out = [0u32; 4];
            SGI_PUT_CALLED.store(false, Ordering::Relaxed);
            assert_eq!(TIFFRGBAImageGet(&raw mut img, out.as_mut_ptr(), 2, 2), 1);
            assert!(SGI_PUT_CALLED.load(Ordering::Relaxed));
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_sgi);
        }

        // 5. S1-T22-CONF-W3B3-002: `row_offset` / `col_offset` orientation-aware clipping & negative rejection.
        {
            let (p_off, c_off) = mk("clip_orient");
            let w = TIFFOpen(c_off.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(w, 256, 4u32), 1);
            assert_eq!(setf(w, 257, 4u32), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(setf(w, 277, 3u32), 1);
            assert_eq!(setf(w, 262, 2u32), 1);
            assert_eq!(setf(w, 274, 1u32), 1); // ORIENTATION_TOPLEFT
            for y in 0..4u8 {
                let mut row = [0u8; 12];
                for x in 0..4u8 {
                    row[x as usize * 3] = y * 10 + x + 1;
                    row[x as usize * 3 + 1] = 0;
                    row[x as usize * 3 + 2] = 0;
                }
                assert_eq!(
                    TIFFWriteScanline(w, row.as_mut_ptr().cast(), u32::from(y), 0),
                    1
                );
            }
            TIFFClose(w);

            let r = TIFFOpen(c_off.as_ptr(), c"r".as_ptr());
            let mut img = TiffRgbaImage::default();
            let mut emsg = [0 as c_char; 1024];
            assert_eq!(TIFFRGBAImageBegin(&raw mut img, r, 0, emsg.as_mut_ptr()), 1);

            // Negative row_offset / col_offset must return 0.
            let mut dst4 = [0u32; 16];
            img.row_offset = -1;
            img.col_offset = 0;
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst4.as_mut_ptr(), 4, 4), 0);
            img.row_offset = 0;
            img.col_offset = -1;
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst4.as_mut_ptr(), 4, 4), 0);

            // TL->BL ro=1 co=0 on 4x3 -> rows [31, 21, 11].
            img.req_orientation = 4; // BotLeft
            img.row_offset = 1;
            img.col_offset = 0;
            let mut dst3 = [0u32; 12];
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst3.as_mut_ptr(), 4, 3), 1);
            assert_eq!(
                [dst3[0] & 0xFF, dst3[4] & 0xFF, dst3[8] & 0xFF],
                [31, 21, 11]
            );

            // TL->BL ro=1 co=0 on 4x4 -> dst[0] untouched zeroed, dst[1..4] has [31, 21, 11].
            dst4.fill(0);
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst4.as_mut_ptr(), 4, 4), 1);
            assert_eq!(
                [
                    dst4[0] & 0xFF,
                    dst4[4] & 0xFF,
                    dst4[8] & 0xFF,
                    dst4[12] & 0xFF
                ],
                [0, 31, 21, 11]
            );

            // TL->TL ro=1 co=0 on 4x3 -> [11, 21, 31]; on 4x4 -> [11, 21, 31, 0].
            img.req_orientation = 1; // TopLeft
            dst3.fill(0);
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst3.as_mut_ptr(), 4, 3), 1);
            assert_eq!(
                [dst3[0] & 0xFF, dst3[4] & 0xFF, dst3[8] & 0xFF],
                [11, 21, 31]
            );
            dst4.fill(0);
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst4.as_mut_ptr(), 4, 4), 1);
            assert_eq!(
                [
                    dst4[0] & 0xFF,
                    dst4[4] & 0xFF,
                    dst4[8] & 0xFF,
                    dst4[12] & 0xFF
                ],
                [11, 21, 31, 0]
            );

            // Also verify `TL->TR` `ro=0, co=1` on 3x4 -> row 0 cols [4, 3, 2].
            img.req_orientation = 2; // TopRight
            img.row_offset = 0;
            img.col_offset = 1;
            let mut dst_tr = [0u32; 12];
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst_tr.as_mut_ptr(), 3, 4), 1);
            assert_eq!(
                [dst_tr[0] & 0xFF, dst_tr[1] & 0xFF, dst_tr[2] & 0xFF],
                [4, 3, 2]
            );

            // Also verify custom `put.contig` produces identical TL->BL ro=1 co=0 results.
            img.row_offset = 1;
            img.col_offset = 0;
            img.put.contig = Some(custom_clip_contig);
            img.req_orientation = 4;
            dst4.fill(0);
            assert_eq!(TIFFRGBAImageGet(&raw mut img, dst4.as_mut_ptr(), 4, 4), 1);
            assert_eq!(
                [
                    dst4[0] & 0xFF,
                    dst4[4] & 0xFF,
                    dst4[8] & 0xFF,
                    dst4[12] & 0xFF
                ],
                [0, 31, 21, 11]
            );

            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(r);
            let _ = std::fs::remove_file(&p_off);
        }

        // 6. S1-T22-CONF-W3B3-003: `TIFFIsMSB2LSB` always reflects `host_fill_order`.
        {
            let (p_fo, c_fo) = mk("fill_msb2lsb");
            let wl = TIFFOpen(c_fo.as_ptr(), c"wL".as_ptr());
            assert_eq!(TIFFIsMSB2LSB(wl), 0);
            assert_eq!(setf(wl, 256, 2u32), 1);
            assert_eq!(setf(wl, 257, 1u32), 1);
            assert_eq!(setf(wl, 258, 8u32), 1);
            assert_eq!(setf(wl, 277, 1u32), 1);
            assert_eq!(setf(wl, 262, 1u32), 1);
            assert_eq!(setf(wl, 266, 1u32), 1); // FILLORDER = MSB2LSB on IFD
            assert_eq!(TIFFIsMSB2LSB(wl), 0); // Still Lsb2Msb host order!
            let mut row = [1u8, 2];
            assert_eq!(TIFFWriteScanline(wl, row.as_mut_ptr().cast(), 0, 0), 1);
            TIFFClose(wl);

            let rb = TIFFOpen(c_fo.as_ptr(), c"rB".as_ptr());
            assert_eq!(TIFFIsMSB2LSB(rb), 1);
            TIFFClose(rb);
            let rl = TIFFOpen(c_fo.as_ptr(), c"rL".as_ptr());
            assert_eq!(TIFFIsMSB2LSB(rl), 0);
            TIFFClose(rl);
            let _ = std::fs::remove_file(&p_fo);
        }

        // 7 & 8. S1-T22-CONF-W3B3-004 + W3B3-005:
        // - `TIFFWriteEncodedTile` / `TIFFWriteRawTile` clear `hot_set_eligible`.
        // - OOB `TIFFReadScanline` / `TIFFReadEncodedStrip` / `TIFFReadEncodedTile` preserve `TIFFCurrentRow/Strip/Tile`.
        {
            let (p_tile, c_tile) = mk("tile_hot_cur");
            for use_raw in [false, true] {
                let wt = TIFFOpen(c_tile.as_ptr(), c"w".as_ptr());
                assert_eq!(setf(wt, 256, 16u32), 1);
                assert_eq!(setf(wt, 257, 16u32), 1);
                assert_eq!(setf(wt, 258, 8u32), 1);
                assert_eq!(setf(wt, 277, 1u32), 1);
                assert_eq!(setf(wt, 262, 1u32), 1);
                assert_eq!(setf(wt, 259, 1u32), 1);
                assert_eq!(setf(wt, 322, 16u32), 1);
                assert_eq!(setf(wt, 323, 16u32), 1);
                let mut tdata = [0x5Au8; 256];
                if use_raw {
                    assert_eq!(TIFFWriteRawTile(wt, 0, tdata.as_mut_ptr().cast(), 256), 256);
                } else {
                    assert_eq!(
                        TIFFWriteEncodedTile(wt, 0, tdata.as_mut_ptr().cast(), 256),
                        256
                    );
                }
                // After writing starts, `hot_set_eligible` is cleared so setting TILEWIDTH to same value
                // goes through `file.set_field_u32` (which rejects changing TILEWIDTH after writing started!).
                assert_eq!(setf(wt, 322, 16u32), 0);
                TIFFClose(wt);
            }

            // Valid tile read via direct mmap path sets `cur_tile_override`, OOB tile read preserves it.
            let rt = TIFFOpen(c_tile.as_ptr(), c"r".as_ptr());
            let mut tbuf = [0u8; 256];
            assert_eq!(
                TIFFReadEncodedTile(rt, 0, tbuf.as_mut_ptr().cast(), 256),
                256
            );
            assert_eq!(TIFFCurrentTile(rt), 0);
            assert_eq!(
                TIFFReadEncodedTile(rt, 99, tbuf.as_mut_ptr().cast(), 256),
                -1
            );
            assert_eq!(TIFFCurrentTile(rt), 0);
            TIFFClose(rt);
            let _ = std::fs::remove_file(&p_tile);

            // Stripped mmap scanline & strip read preserving `TIFFCurrentRow` / `TIFFCurrentStrip` on OOB error.
            let (p_sc, c_sc) = mk("oob_cur_row");
            let ws = TIFFOpen(c_sc.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(ws, 256, 4u32), 1);
            assert_eq!(setf(ws, 257, 4u32), 1);
            assert_eq!(setf(ws, 258, 8u32), 1);
            assert_eq!(setf(ws, 277, 1u32), 1);
            assert_eq!(setf(ws, 262, 1u32), 1);
            assert_eq!(setf(ws, 259, 1u32), 1);
            assert_eq!(setf(ws, 278, 2u32), 1);
            for y in 0..4u32 {
                let mut rdata = [y as u8 + 10; 4];
                assert_eq!(TIFFWriteScanline(ws, rdata.as_mut_ptr().cast(), y, 0), 1);
            }
            TIFFClose(ws);

            let rs = TIFFOpen(c_sc.as_ptr(), c"r".as_ptr());
            let mut srow = [0u8; 4];
            assert_eq!(TIFFReadScanline(rs, srow.as_mut_ptr().cast(), 0, 0), 1);
            assert_eq!(TIFFCurrentRow(rs), 1);
            assert_eq!(TIFFCurrentStrip(rs), 0);
            assert_eq!(TIFFReadScanline(rs, srow.as_mut_ptr().cast(), 999, 0), -1);
            assert_eq!(TIFFCurrentRow(rs), 1);
            assert_eq!(TIFFCurrentStrip(rs), 0);

            let mut sstrip = [0u8; 8];
            assert_eq!(
                TIFFReadEncodedStrip(rs, 1, sstrip.as_mut_ptr().cast(), 8),
                8
            );
            assert_eq!(TIFFCurrentStrip(rs), 1);
            assert_eq!(
                TIFFReadEncodedStrip(rs, 99, sstrip.as_mut_ptr().cast(), 8),
                -1
            );
            assert_eq!(TIFFCurrentStrip(rs), 1);
            TIFFClose(rs);
            let _ = std::fs::remove_file(&p_sc);
        }

        // 9. SAFE-S1T22-W3R3-004: partial strile read NONE truncation rejection, DEFLATE bomb rejection,
        // and valid short last strip partial read.
        {
            // (a) Valid short last strip partial read: 5 rows, rps=4, row_bytes=8 -> strip 1 has 1 row = 8 bytes.
            let (p_short, c_short) = mk("short_last_strip");
            let ws = TIFFOpen(c_short.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(ws, 256, 8u32), 1);
            assert_eq!(setf(ws, 257, 5u32), 1);
            assert_eq!(setf(ws, 258, 8u32), 1);
            assert_eq!(setf(ws, 277, 1u32), 1);
            assert_eq!(setf(ws, 262, 1u32), 1);
            assert_eq!(setf(ws, 259, 1u32), 1);
            assert_eq!(setf(ws, 278, 4u32), 1);
            for y in 0..5u32 {
                let mut row = [0x10u8 + y as u8; 8];
                assert_eq!(TIFFWriteScanline(ws, row.as_mut_ptr().cast(), y, 0), 1);
            }
            TIFFClose(ws);

            let rs = TIFFOpen(c_short.as_ptr(), c"r".as_ptr());
            let mut partial = [0u8; 4];
            assert_eq!(
                TIFFReadEncodedStrip(rs, 1, partial.as_mut_ptr().cast(), 4),
                4
            );
            assert_eq!(partial, [0x14u8; 4]);
            TIFFClose(rs);
            let _ = std::fs::remove_file(&p_short);

            // (b) Truncated NONE strip on partial read (`bc = 2 < expected_len = 16`): rejected before alloc.
            let (p_trunc, c_trunc) = mk("none_trunc");
            let pay_off = 8u32 + 2 + 9 * 12 + 4;
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            let ent: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 16),
                (257, 4, 1, 1),
                (258, 3, 1, 8),
                (259, 3, 1, 1), // NONE
                (262, 3, 1, 1),
                (273, 4, 1, pay_off),
                (277, 3, 1, 1),
                (278, 4, 1, 1),
                (279, 4, 1, 2), // truncated: 2 < 16
            ];
            raw.extend_from_slice(&u16::try_from(ent.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            raw.extend_from_slice(&[0xAA, 0xBB]);
            std::fs::write(&p_trunc, &raw).unwrap();

            let rt = TIFFOpen(c_trunc.as_ptr(), c"r".as_ptr());
            assert!(!rt.is_null());
            let mut out1 = [0u8; 1];
            assert_eq!(TIFFReadEncodedStrip(rt, 0, out1.as_mut_ptr().cast(), 1), -1);
            TIFFClose(rt);
            let _ = std::fs::remove_file(&p_trunc);

            // (c) DEFLATE bomb on partial read WITHOUT max_compression_ratio set: rejected before alloc!
            let (p_bomb, c_bomb) = mk("deflate_bomb");
            let mut raw_b = Vec::new();
            raw_b.extend_from_slice(b"II*\0");
            raw_b.extend_from_slice(&8u32.to_le_bytes());
            let ent_b: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 1024),
                (257, 4, 1, 4096), // 4 MiB expected strip
                (258, 3, 1, 8),
                (259, 3, 1, 8), // ADOBE_DEFLATE (max_ratio = 1032)
                (262, 3, 1, 1),
                (273, 4, 1, pay_off),
                (277, 3, 1, 1),
                (278, 4, 1, 4096),
                (279, 4, 1, 16), // 16 * 1032 + 4096 = 20608 << 4 MiB
            ];
            raw_b.extend_from_slice(&u16::try_from(ent_b.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent_b {
                raw_b.extend_from_slice(&t.to_le_bytes());
                raw_b.extend_from_slice(&ty.to_le_bytes());
                raw_b.extend_from_slice(&cnt.to_le_bytes());
                raw_b.extend_from_slice(&val.to_le_bytes());
            }
            raw_b.extend_from_slice(&0u32.to_le_bytes());
            raw_b.extend_from_slice(&[0x78u8, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01].repeat(2));
            std::fs::write(&p_bomb, &raw_b).unwrap();

            let rb = TIFFOpen(c_bomb.as_ptr(), c"r".as_ptr());
            assert!(!rb.is_null());
            let mut out_b = [0u8; 1];
            assert_eq!(
                TIFFReadEncodedStrip(rb, 0, out_b.as_mut_ptr().cast(), 1),
                -1
            );
            TIFFClose(rb);
            let _ = std::fs::remove_file(&p_bomb);

            // (d) G4 (`comp == 4`) bomb, unknown codec (>64 MiB), and `scratch_buf` reuse path
            let (p_g4b, c_g4b) = mk("g4_bomb");
            let mut raw_g4 = Vec::new();
            raw_g4.extend_from_slice(b"II*\0");
            raw_g4.extend_from_slice(&8u32.to_le_bytes());
            let ent_g4: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 16),
                (257, 4, 1, 1_000_000),
                (258, 3, 1, 1),
                (259, 3, 1, 4), // CCITTFAX4
                (262, 3, 1, 0),
                (273, 4, 1, pay_off),
                (277, 3, 1, 1),
                (278, 4, 1, 1_000_000),
                (279, 4, 1, 8),
            ];
            raw_g4.extend_from_slice(&u16::try_from(ent_g4.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent_g4 {
                raw_g4.extend_from_slice(&t.to_le_bytes());
                raw_g4.extend_from_slice(&ty.to_le_bytes());
                raw_g4.extend_from_slice(&cnt.to_le_bytes());
                raw_g4.extend_from_slice(&val.to_le_bytes());
            }
            raw_g4.extend_from_slice(&0u32.to_le_bytes());
            raw_g4.extend_from_slice(&[0u8; 8]);
            std::fs::write(&p_g4b, &raw_g4).unwrap();
            let rg4 = TIFFOpen(c_g4b.as_ptr(), c"r".as_ptr());
            assert_eq!(
                TIFFReadEncodedStrip(rg4, 0, out_b.as_mut_ptr().cast(), 1),
                -1
            );
            TIFFClose(rg4);
            let _ = std::fs::remove_file(&p_g4b);

            let (p_unk, c_unk) = mk("unk_bomb");
            let mut raw_u = Vec::new();
            raw_u.extend_from_slice(b"II*\0");
            raw_u.extend_from_slice(&8u32.to_le_bytes());
            let ent_u: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 1024),
                (257, 4, 1, 70_000), // ~71.7 MB > 64 MiB
                (258, 3, 1, 8),
                (259, 3, 1, 32908), // max_ratio == 0
                (262, 3, 1, 1),
                (273, 4, 1, pay_off),
                (277, 3, 1, 1),
                (278, 4, 1, 70_000),
                (279, 4, 1, 8),
            ];
            raw_u.extend_from_slice(&u16::try_from(ent_u.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in ent_u {
                raw_u.extend_from_slice(&t.to_le_bytes());
                raw_u.extend_from_slice(&ty.to_le_bytes());
                raw_u.extend_from_slice(&cnt.to_le_bytes());
                raw_u.extend_from_slice(&val.to_le_bytes());
            }
            raw_u.extend_from_slice(&0u32.to_le_bytes());
            raw_u.extend_from_slice(&[0u8; 8]);
            std::fs::write(&p_unk, &raw_u).unwrap();
            let runk = TIFFOpen(c_unk.as_ptr(), c"r".as_ptr());
            assert_eq!(
                TIFFReadEncodedStrip(runk, 0, out_b.as_mut_ptr().cast(), 1),
                -1
            );
            TIFFClose(runk);
            let _ = std::fs::remove_file(&p_unk);
        }

        // 10. Coverage closure for `read_raw_separate_for_put` (tiled/stripped/MinIsWhite/clip/errors)
        //     and `compute_clip_window` empty-clip + `scratch_buf` reuse on multi-strip partial read.
        {
            use std::sync::atomic::{AtomicU32, Ordering};
            type PutSeparateFn = unsafe extern "C" fn(
                *mut TiffRgbaImage,
                *mut u32,
                u32,
                u32,
                u32,
                u32,
                i32,
                i32,
                *mut u8,
                *mut u8,
                *mut u8,
                *mut u8,
            );
            static SEP_CALLS: AtomicU32 = AtomicU32::new(0);
            static mut SEP_ORIG: Option<PutSeparateFn> = None;
            unsafe extern "C" fn sep_wrap(
                img: *mut TiffRgbaImage,
                raster: *mut u32,
                px: u32,
                py: u32,
                width: u32,
                height: u32,
                fromskew: i32,
                toskew: i32,
                red: *mut u8,
                green: *mut u8,
                blue: *mut u8,
                alpha: *mut u8,
            ) {
                // SAFETY: `SEP_ORIG` set before `TIFFRGBAImageGet`.
                unsafe {
                    SEP_CALLS.fetch_add(1, Ordering::Relaxed);
                    if let Some(orig) = SEP_ORIG {
                        orig(
                            img, raster, px, py, width, height, fromskew, toskew, red, green, blue,
                            alpha,
                        );
                    }
                }
            }

            // (a) Tiled Separate 16-bit RGB with TOPRIGHT orientation (`flip_x`), partial edge 18x18 w/ 16x16 tiles
            let (p_ts, c_ts) = mk("tiled_sep16");
            let wt = TIFFOpen(c_ts.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(wt, 256, 18u32), 1);
            assert_eq!(setf(wt, 257, 18u32), 1);
            assert_eq!(setf(wt, 258, 16u32), 1);
            assert_eq!(setf(wt, 277, 3u32), 1);
            assert_eq!(setf(wt, 262, 2u32), 1);
            assert_eq!(setf(wt, 284, 2u32), 1);
            assert_eq!(setf(wt, 274, 2u32), 1); // TOPRIGHT (flip_x)
            assert_eq!(setf(wt, 322, 16u32), 1);
            assert_eq!(setf(wt, 323, 16u32), 1);
            let tile_vals = [0x8000u16; 16 * 16];
            for t in 0..TIFFNumberOfTiles(wt) {
                assert_eq!(
                    TIFFWriteEncodedTile(wt, t, tile_vals.as_ptr().cast_mut().cast(), 16 * 16 * 2),
                    16 * 16 * 2
                );
            }
            TIFFClose(wt);

            let rt = TIFFOpen(c_ts.as_ptr(), c"r".as_ptr());
            let mut img = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
            let mut emsg = [0i8; 1024];
            assert_eq!(
                TIFFRGBAImageBegin(img.as_mut_ptr(), rt, 0, emsg.as_mut_ptr()),
                1
            );
            let mut img = img.assume_init();
            SEP_ORIG = img.put.separate;
            img.put.separate = Some(sep_wrap);
            img.req_orientation = 1; // TOPLEFT -> flip_x = true
            img.alpha = 1; // force 0xFF alpha fill on 3-ch separate
            let mut out_px = vec![0u32; 18 * 18];
            SEP_CALLS.store(0, Ordering::Relaxed);
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, out_px.as_mut_ptr(), 18, 18),
                1
            );
            assert!(SEP_CALLS.load(Ordering::Relaxed) >= 1);
            // BotLeft (`flip_y = true`) on tiled Separate 16-bit RGB + LeftTop fallback (`req_orientation = 5`)
            img.req_orientation = 4;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, out_px.as_mut_ptr(), 18, 18),
                1
            );
            img.req_orientation = 5;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, out_px.as_mut_ptr(), 18, 18),
                1
            );
            // Empty clip window (`row_offset >= height`)
            img.row_offset = 99;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img, out_px.as_mut_ptr(), 18, 18),
                1
            );
            TIFFRGBAImageEnd(&raw mut img);
            TIFFClose(rt);
            let _ = std::fs::remove_file(&p_ts);

            // (b) Stripped Separate MinIsWhite `spp=2` UNASSALPHA (inverts + alpha) + multi-strip `scratch_buf` reuse
            let (p_mw, c_mw) = mk("sep_mw");
            let wm = TIFFOpen(c_mw.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(wm, 256, 4u32), 1);
            assert_eq!(setf(wm, 257, 4u32), 1);
            assert_eq!(setf(wm, 258, 8u32), 1);
            assert_eq!(setf(wm, 277, 2u32), 1);
            assert_eq!(setf(wm, 262, 0u32), 1); // MinIsWhite
            assert_eq!(setf(wm, 284, 2u32), 1);
            assert_eq!(setf(wm, 278, 2u32), 1);
            let extra = [2u16]; // EXTRASAMPLE_UNASSALPHA
            assert_eq!(setf(wm, 338, 1u32, extra.as_ptr()), 1);
            for s in 0..4u32 {
                let b = [10u8; 8];
                assert_eq!(
                    TIFFWriteEncodedStrip(wm, s, b.as_ptr().cast_mut().cast(), 8),
                    8
                );
            }
            TIFFClose(wm);

            let rm = TIFFOpen(c_mw.as_ptr(), c"r".as_ptr());
            let mut part1 = [0u8; 4];
            // Calling TIFFReadRawStrip with size=0 + TIFFReadEncodedStrip twice (`scratch_buf` reuse).
            assert_eq!(TIFFReadRawStrip(rm, 0, part1.as_mut_ptr().cast(), 0), -1);
            assert_eq!(TIFFReadEncodedStrip(rm, 0, part1.as_mut_ptr().cast(), 4), 4);
            assert_eq!(TIFFReadEncodedStrip(rm, 1, part1.as_mut_ptr().cast(), 4), 4);
            let mut img2 = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
            assert_eq!(
                TIFFRGBAImageBegin(img2.as_mut_ptr(), rm, 0, emsg.as_mut_ptr()),
                1
            );
            let mut img2 = img2.assume_init();
            img2.put.separate = Some(sep_wrap);
            let mut out2 = [0u32; 16];
            assert_eq!(TIFFRGBAImageGet(&raw mut img2, out2.as_mut_ptr(), 4, 4), 1);
            img2.alpha = 0;
            assert_eq!(TIFFRGBAImageGet(&raw mut img2, out2.as_mut_ptr(), 4, 4), 1);
            TIFFRGBAImageEnd(&raw mut img2);
            // Default get with empty clip (`row_offset >= height`)
            let mut img3 = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
            assert_eq!(
                TIFFRGBAImageBegin(img3.as_mut_ptr(), rm, 0, emsg.as_mut_ptr()),
                1
            );
            let mut img3 = img3.assume_init();
            img3.row_offset = 99;
            assert_eq!(TIFFRGBAImageGet(&raw mut img3, out2.as_mut_ptr(), 4, 4), 1);
            TIFFRGBAImageEnd(&raw mut img3);
            TIFFClose(rm);
            let _ = std::fs::remove_file(&p_mw);

            // (c) 4-channel RGBA Separate (`spp=4`, ASSOCALPHA, `height=4`, `img.alpha = 1`)
            let (p_s4, c_s4) = mk("sep_rgba4_h4");
            let ws4 = TIFFOpen(c_s4.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(ws4, 256, 4u32), 1);
            assert_eq!(setf(ws4, 257, 4u32), 1);
            assert_eq!(setf(ws4, 258, 8u32), 1);
            assert_eq!(setf(ws4, 277, 4u32), 1);
            assert_eq!(setf(ws4, 262, 2u32), 1);
            assert_eq!(setf(ws4, 284, 2u32), 1);
            assert_eq!(setf(ws4, 278, 4u32), 1);
            let assoc = [1u16]; // EXTRASAMPLE_ASSOCALPHA
            assert_eq!(setf(ws4, 338, 1u32, assoc.as_ptr()), 1);
            let plane = [200u8; 16];
            for s in 0..4u32 {
                assert_eq!(
                    TIFFWriteEncodedStrip(ws4, s, plane.as_ptr().cast_mut().cast(), 16),
                    16
                );
            }
            TIFFClose(ws4);

            let rs4 = TIFFOpen(c_s4.as_ptr(), c"r".as_ptr());
            let mut img4 = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
            assert_eq!(
                TIFFRGBAImageBegin(img4.as_mut_ptr(), rs4, 0, emsg.as_mut_ptr()),
                1
            );
            let mut img4 = img4.assume_init();
            SEP_ORIG = img4.put.separate;
            img4.put.separate = Some(sep_wrap);
            img4.alpha = 1;
            let mut out4 = [0u32; 16];
            SEP_CALLS.store(0, Ordering::Relaxed);
            assert_eq!(TIFFRGBAImageGet(&raw mut img4, out4.as_mut_ptr(), 4, 4), 1);
            assert!(SEP_CALLS.load(Ordering::Relaxed) >= 1);
            img4.alpha = 0;
            assert_eq!(TIFFRGBAImageGet(&raw mut img4, out4.as_mut_ptr(), 4, 4), 1);
            img4.row_offset = 99;
            assert_eq!(TIFFRGBAImageGet(&raw mut img4, out4.as_mut_ptr(), 4, 4), 1);
            TIFFRGBAImageEnd(&raw mut img4);
            TIFFClose(rs4);
            let _ = std::fs::remove_file(&p_s4);

            // (d) Corrupt Separate tiled AND stripped LZW under `stoponerr=0/1`
            for (tag_lbl, tiled_lzw) in [("sep_bad_lzw_s", false), ("sep_bad_lzw_t", true)] {
                let (p_bl, c_bl) = mk(tag_lbl);
                let mut raw = Vec::new();
                raw.extend_from_slice(b"II*\0");
                raw.extend_from_slice(&8u32.to_le_bytes());
                let pay = if tiled_lzw {
                    8u32 + 2 + 11 * 12 + 4
                } else {
                    8u32 + 2 + 10 * 12 + 4
                };
                if tiled_lzw {
                    let ent: [(u16, u16, u32, u32); 11] = [
                        (256, 4, 1, 2),
                        (257, 4, 1, 2),
                        (258, 3, 1, 8),
                        (259, 3, 1, 5), // COMPRESSION_LZW
                        (262, 3, 1, 2),
                        (277, 3, 1, 3),
                        (284, 3, 1, 2),
                        (322, 4, 1, 2),
                        (323, 4, 1, 2),
                        (324, 4, 3, pay),
                        (325, 4, 3, pay + 12),
                    ];
                    raw.extend_from_slice(&11u16.to_le_bytes());
                    for (t, ty, cnt, val) in ent {
                        raw.extend_from_slice(&t.to_le_bytes());
                        raw.extend_from_slice(&ty.to_le_bytes());
                        raw.extend_from_slice(&cnt.to_le_bytes());
                        raw.extend_from_slice(&val.to_le_bytes());
                    }
                } else {
                    let ent: [(u16, u16, u32, u32); 10] = [
                        (256, 4, 1, 2),
                        (257, 4, 1, 2),
                        (258, 3, 1, 8),
                        (259, 3, 1, 5), // COMPRESSION_LZW
                        (262, 3, 1, 2),
                        (273, 4, 3, pay),
                        (277, 3, 1, 3),
                        (278, 4, 1, 2),
                        (279, 4, 3, pay + 12),
                        (284, 3, 1, 2),
                    ];
                    raw.extend_from_slice(&10u16.to_le_bytes());
                    for (t, ty, cnt, val) in ent {
                        raw.extend_from_slice(&t.to_le_bytes());
                        raw.extend_from_slice(&ty.to_le_bytes());
                        raw.extend_from_slice(&cnt.to_le_bytes());
                        raw.extend_from_slice(&val.to_le_bytes());
                    }
                }
                raw.extend_from_slice(&0u32.to_le_bytes());
                let data_off = pay + 24;
                for _ in 0..3 {
                    raw.extend_from_slice(&data_off.to_le_bytes());
                }
                for _ in 0..3 {
                    raw.extend_from_slice(&8u32.to_le_bytes());
                }
                raw.extend_from_slice(&[0xFFu8; 8]); // invalid LZW stream (not CLEAR=256)
                std::fs::write(&p_bl, &raw).unwrap();

                let rbl = TIFFOpen(c_bl.as_ptr(), c"r".as_ptr());
                let mut img_bl = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                assert_eq!(
                    TIFFRGBAImageBegin(img_bl.as_mut_ptr(), rbl, 0, emsg.as_mut_ptr()),
                    1
                );
                let mut img_bl = img_bl.assume_init();
                SEP_ORIG = None;
                img_bl.put.separate = Some(sep_wrap);
                let mut out_bl = [0u32; 4];
                img_bl.stoponerr = 0;
                assert_eq!(
                    TIFFRGBAImageGet(&raw mut img_bl, out_bl.as_mut_ptr(), 2, 2),
                    1
                );
                img_bl.stoponerr = 1;
                assert_eq!(
                    TIFFRGBAImageGet(&raw mut img_bl, out_bl.as_mut_ptr(), 2, 2),
                    0
                );
                TIFFRGBAImageEnd(&raw mut img_bl);
                TIFFClose(rbl);
                let _ = std::fs::remove_file(&p_bl);
            }

            // (e) `CustomPut::Separate` `alloc_sep_planes` OOM fallback (`rgba_cabi.rs:1588-1590`)
            let (p_sp_oom, c_sp_oom) = mk("sep_put_oom");
            let wpo = TIFFOpen(c_sp_oom.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(wpo, 256, 64u32), 1);
            assert_eq!(setf(wpo, 257, 64u32), 1);
            assert_eq!(setf(wpo, 258, 1u32), 1);
            assert_eq!(setf(wpo, 277, 1u32), 1);
            assert_eq!(setf(wpo, 262, 1u32), 1);
            assert_eq!(setf(wpo, 278, 64u32), 1);
            let mono_strip = [0u8; 8 * 64];
            assert_eq!(
                TIFFWriteEncodedStrip(wpo, 0, mono_strip.as_ptr().cast_mut().cast(), 512),
                512
            );
            TIFFClose(wpo);

            let mut saw_ok = false;
            let mut hit_custom_sep_oom = false;
            for max_cum in (16384isize..=65536).rev().step_by(2048) {
                let opts_o = TIFFOpenOptionsAlloc();
                TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts_o, max_cum);
                let ro = TIFFOpenExt(c_sp_oom.as_ptr(), c"r".as_ptr(), opts_o);
                TIFFOpenOptionsFree(opts_o);
                if ro.is_null() {
                    continue;
                }
                let mut imgo = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                if TIFFRGBAImageBegin(imgo.as_mut_ptr(), ro, 0, emsg.as_mut_ptr()) == 1 {
                    let mut imgo = imgo.assume_init();
                    SEP_ORIG = None;
                    imgo.is_contig = 0;
                    imgo.alpha = 1;
                    imgo.put.separate = Some(sep_wrap);
                    let mut outo = vec![0u32; 64 * 64];
                    let rc = TIFFRGBAImageGet(&raw mut imgo, outo.as_mut_ptr(), 64, 64);
                    TIFFRGBAImageEnd(&raw mut imgo);
                    if rc == 1 {
                        saw_ok = true;
                    } else if saw_ok {
                        hit_custom_sep_oom = true;
                    }
                }
                TIFFClose(ro);
                if hit_custom_sep_oom {
                    break;
                }
            }
            assert!(hit_custom_sep_oom);
            let _ = std::fs::remove_file(&p_sp_oom);

            // (f) C0 & pass_count repeated cache hits + null ptrs + LeftTop contig & 4-bit separate fallbacks
            let mut out_cf = [0u32; 4];
            {
                unsafe extern "C" fn noop_contig(
                    _img: *mut TiffRgbaImage,
                    _dst: *mut u32,
                    _px: u32,
                    _py: u32,
                    _width: u32,
                    _height: u32,
                    _from_skew: i32,
                    _to_skew: i32,
                    _src_cp: *mut u8,
                ) {
                }
                let (p_cf, c_cf) = mk("cache_and_orient");
                let wcf = TIFFOpen(c_cf.as_ptr(), c"w".as_ptr());
                assert_eq!(setf(wcf, 256, 2u32), 1);
                assert_eq!(setf(wcf, 257, 2u32), 1);
                assert_eq!(setf(wcf, 258, 8u32), 1);
                assert_eq!(setf(wcf, 277, 4u32), 1);
                assert_eq!(setf(wcf, 262, 2u32), 1);
                assert_eq!(setf(wcf, 284, 1u32), 1);
                let assoc4 = [1u16];
                assert_eq!(setf(wcf, 338, 1u32, assoc4.as_ptr()), 1);
                let wp = [0.3127f32, 0.3290f32];
                assert_eq!(setf(wcf, 318, wp.as_ptr()), 1);
                // Exercise C0 array cache hit + null out_ptr AND pass_count cache hit + null ptrs
                let mut wp_ptr: *const f32 = ptr::null();
                assert_eq!(getf(wcf, 318, &raw mut wp_ptr), 1);
                assert_eq!(getf(wcf, 318, &raw mut wp_ptr), 1);
                assert_eq!(getf(wcf, 318, ptr::null_mut::<*const f32>()), 1);
                let mut ex_cnt: u16 = 0;
                let mut ex_ptr: *const u16 = ptr::null();
                assert_eq!(getf(wcf, 338, &raw mut ex_cnt, &raw mut ex_ptr), 1);
                assert_eq!(getf(wcf, 338, &raw mut ex_cnt, &raw mut ex_ptr), 1);
                assert_eq!(
                    getf(
                        wcf,
                        338,
                        ptr::null_mut::<u16>(),
                        ptr::null_mut::<*const u16>()
                    ),
                    1
                );
                let rgba_px = [120u8; 16];
                assert_eq!(
                    TIFFWriteEncodedStrip(wcf, 0, rgba_px.as_ptr().cast_mut().cast(), 16),
                    16
                );
                TIFFClose(wcf);

                let rcf = TIFFOpen(c_cf.as_ptr(), c"r".as_ptr());
                let mut img_cf = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                assert_eq!(
                    TIFFRGBAImageBegin(img_cf.as_mut_ptr(), rcf, 0, emsg.as_mut_ptr()),
                    1
                );
                let mut img_cf = img_cf.assume_init();
                img_cf.put.contig = Some(noop_contig);
                img_cf.req_orientation = 5; // LeftTop -> hits `!matches!(req_orient, TopLeft..BotLeft)` in `read_raw_contig_for_put`
                assert_eq!(
                    TIFFRGBAImageGet(&raw mut img_cf, out_cf.as_mut_ptr(), 2, 2),
                    1
                );
                TIFFRGBAImageEnd(&raw mut img_cf);
                TIFFClose(rcf);
                let _ = std::fs::remove_file(&p_cf);
            }

            // (g) Separate 4-bit Grayscale (`bps = 4`) with custom `put.separate` -> `read_raw_separate_for_put` fallback
            let (p_s4b, c_s4b) = mk("sep_4bit");
            let ws4b = TIFFOpen(c_s4b.as_ptr(), c"w".as_ptr());
            assert_eq!(setf(ws4b, 256, 2u32), 1);
            assert_eq!(setf(ws4b, 257, 2u32), 1);
            assert_eq!(setf(ws4b, 258, 4u32), 1);
            assert_eq!(setf(ws4b, 277, 1u32), 1);
            assert_eq!(setf(ws4b, 262, 1u32), 1);
            assert_eq!(setf(ws4b, 284, 2u32), 1);
            let s4b_data = [0x88u8; 2];
            assert_eq!(
                TIFFWriteEncodedStrip(ws4b, 0, s4b_data.as_ptr().cast_mut().cast(), 2),
                2
            );
            TIFFClose(ws4b);

            let rs4b = TIFFOpen(c_s4b.as_ptr(), c"r".as_ptr());
            let mut img4b = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
            assert_eq!(
                TIFFRGBAImageBegin(img4b.as_mut_ptr(), rs4b, 0, emsg.as_mut_ptr()),
                1
            );
            let mut img4b = img4b.assume_init();
            SEP_ORIG = None;
            img4b.put.separate = Some(sep_wrap);
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img4b, out_cf.as_mut_ptr(), 2, 2),
                1
            );
            img4b.stoponerr = 1;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img4b, out_cf.as_mut_ptr(), 2, 2),
                1
            );
            img4b.row_offset = 99;
            assert_eq!(
                TIFFRGBAImageGet(&raw mut img4b, out_cf.as_mut_ptr(), 2, 2),
                1
            );
            TIFFRGBAImageEnd(&raw mut img4b);
            TIFFClose(rs4b);
            let _ = std::fs::remove_file(&p_s4b);

            // (h) Tight `max_cumulated_mem_alloc` OOM sweeps on 32x32 RGB contig/separate stripped/tiled
            // hitting both pixel/plane allocations and `alloc_unit_scratch` failure paths.
            {
                unsafe extern "C" fn noop_contig_oom(
                    _img: *mut TiffRgbaImage,
                    _dst: *mut u32,
                    _px: u32,
                    _py: u32,
                    _width: u32,
                    _height: u32,
                    _from_skew: i32,
                    _to_skew: i32,
                    _src_cp: *mut u8,
                ) {
                }
                for &(lbl, is_tiled, is_sep) in &[
                    ("oom_cs", false, false),
                    ("oom_ct", true, false),
                    ("oom_ss", false, true),
                    ("oom_st", true, true),
                ] {
                    let (p_om, c_om) = mk(lbl);
                    let wom = TIFFOpen(c_om.as_ptr(), c"w".as_ptr());
                    assert!(!wom.is_null());
                    assert_eq!(setf(wom, 256, 32u32), 1);
                    assert_eq!(setf(wom, 257, 32u32), 1);
                    assert_eq!(setf(wom, 258, 8u32), 1);
                    assert_eq!(setf(wom, 277, 3u32), 1);
                    assert_eq!(setf(wom, 262, 2u32), 1);
                    assert_eq!(setf(wom, 284, if is_sep { 2u32 } else { 1u32 }), 1);
                    if is_tiled {
                        assert_eq!(setf(wom, 322, 16u32), 1);
                        assert_eq!(setf(wom, 323, 16u32), 1);
                        let tsz = if is_sep { 256usize } else { 768usize };
                        let tbuf = vec![0x55u8; tsz];
                        for t in 0..TIFFNumberOfTiles(wom) {
                            assert_eq!(
                                TIFFWriteEncodedTile(
                                    wom,
                                    t,
                                    tbuf.as_ptr().cast_mut().cast(),
                                    tsz.cast_signed(),
                                ),
                                tsz.cast_signed()
                            );
                        }
                    } else {
                        assert_eq!(setf(wom, 278, 32u32), 1);
                        let ssz = if is_sep { 1024usize } else { 3072usize };
                        let sbuf = vec![0x55u8; ssz];
                        for s in 0..TIFFNumberOfStrips(wom) {
                            assert_eq!(
                                TIFFWriteEncodedStrip(
                                    wom,
                                    s,
                                    sbuf.as_ptr().cast_mut().cast(),
                                    ssz.cast_signed(),
                                ),
                                ssz.cast_signed()
                            );
                        }
                    }
                    TIFFClose(wom);

                    let mut saw_ok = false;
                    let mut saw_fail = false;
                    let mut out_om = vec![0u32; 32 * 32];
                    for max_cum in (512isize..=8192).rev().step_by(256) {
                        let opts = TIFFOpenOptionsAlloc();
                        TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts, max_cum);
                        let rom = TIFFOpenExt(c_om.as_ptr(), c"r".as_ptr(), opts);
                        TIFFOpenOptionsFree(opts);
                        if rom.is_null() {
                            continue;
                        }
                        let mut im = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                        if TIFFRGBAImageBegin(im.as_mut_ptr(), rom, 0, emsg.as_mut_ptr()) == 1 {
                            let mut im = im.assume_init();
                            SEP_ORIG = None;
                            if is_sep {
                                im.is_contig = 0;
                                im.put.separate = Some(sep_wrap);
                            } else {
                                im.is_contig = 1;
                                im.put.contig = Some(noop_contig_oom);
                            }
                            let rc = TIFFRGBAImageGet(&raw mut im, out_om.as_mut_ptr(), 32, 32);
                            TIFFRGBAImageEnd(&raw mut im);
                            if rc == 1 {
                                saw_ok = true;
                            } else {
                                saw_fail = true;
                            }
                        }
                        TIFFClose(rom);
                    }
                    assert!(saw_ok && saw_fail, "OOM sweep failed for {lbl}");
                    let _ = std::fs::remove_file(&p_om);
                }

                // 32x32 4-bit grayscale Separate (`bps=4` falls through `read_raw_separate_for_put`
                // into `decode_rgba_for_get` -> `CustomPut::Separate` `alloc_sep_planes` OOM).
                let (p_s4o, c_s4o) = mk("oom_s4_fallback");
                let ws4o = TIFFOpen(c_s4o.as_ptr(), c"w".as_ptr());
                assert!(!ws4o.is_null());
                assert_eq!(setf(ws4o, 256, 32u32), 1);
                assert_eq!(setf(ws4o, 257, 32u32), 1);
                assert_eq!(setf(ws4o, 258, 4u32), 1);
                assert_eq!(setf(ws4o, 277, 1u32), 1);
                assert_eq!(setf(ws4o, 262, 1u32), 1);
                assert_eq!(setf(ws4o, 284, 2u32), 1);
                assert_eq!(setf(ws4o, 278, 32u32), 1);
                let s4o_data = [0x88u8; 16 * 32];
                assert_eq!(
                    TIFFWriteEncodedStrip(
                        ws4o,
                        0,
                        s4o_data.as_ptr().cast_mut().cast(),
                        s4o_data.len().cast_signed(),
                    ),
                    s4o_data.len().cast_signed()
                );
                TIFFClose(ws4o);
                let mut saw_s4_ok = false;
                let mut saw_s4_fail = false;
                let mut out_s4o = vec![0u32; 32 * 32];
                for max_cum in (2048isize..=10240).rev().step_by(256) {
                    let opts = TIFFOpenOptionsAlloc();
                    TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts, max_cum);
                    let ros4 = TIFFOpenExt(c_s4o.as_ptr(), c"r".as_ptr(), opts);
                    TIFFOpenOptionsFree(opts);
                    if ros4.is_null() {
                        continue;
                    }
                    let mut im4 = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                    if TIFFRGBAImageBegin(im4.as_mut_ptr(), ros4, 0, emsg.as_mut_ptr()) == 1 {
                        let mut im4 = im4.assume_init();
                        SEP_ORIG = None;
                        im4.is_contig = 0;
                        im4.put.separate = Some(sep_wrap);
                        let rc = TIFFRGBAImageGet(&raw mut im4, out_s4o.as_mut_ptr(), 32, 32);
                        TIFFRGBAImageEnd(&raw mut im4);
                        if rc == 1 {
                            saw_s4_ok = true;
                        } else {
                            saw_s4_fail = true;
                        }
                    }
                    TIFFClose(ros4);
                }
                assert!(
                    saw_s4_ok && saw_s4_fail,
                    "OOM sweep failed for oom_s4_fallback"
                );
                let _ = std::fs::remove_file(&p_s4o);

                // Source `ORIENTATION = 5` (LeftTop) on Contig & Separate RGB falls through fast path.
                for (olbl, osep) in [("orient5_contig", false), ("orient5_sep", true)] {
                    let (po5, co5) = mk(olbl);
                    let wo5 = TIFFOpen(co5.as_ptr(), c"w".as_ptr());
                    assert_eq!(setf(wo5, 256, 2u32), 1);
                    assert_eq!(setf(wo5, 257, 2u32), 1);
                    assert_eq!(setf(wo5, 258, 8u32), 1);
                    assert_eq!(setf(wo5, 277, 3u32), 1);
                    assert_eq!(setf(wo5, 262, 2u32), 1);
                    assert_eq!(setf(wo5, 274, 5u32), 1);
                    assert_eq!(setf(wo5, 284, if osep { 2u32 } else { 1u32 }), 1);
                    if osep {
                        let pl = [0x40u8; 4];
                        for s in 0..3u32 {
                            assert_eq!(
                                TIFFWriteEncodedStrip(wo5, s, pl.as_ptr().cast_mut().cast(), 4),
                                4
                            );
                        }
                    } else {
                        let px = [0x40u8; 12];
                        assert_eq!(
                            TIFFWriteEncodedStrip(wo5, 0, px.as_ptr().cast_mut().cast(), 12),
                            12
                        );
                    }
                    TIFFClose(wo5);
                    let ro5 = TIFFOpen(co5.as_ptr(), c"r".as_ptr());
                    let mut imo5 = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
                    assert_eq!(
                        TIFFRGBAImageBegin(imo5.as_mut_ptr(), ro5, 0, emsg.as_mut_ptr()),
                        1
                    );
                    let mut imo5 = imo5.assume_init();
                    if osep {
                        SEP_ORIG = None;
                        imo5.put.separate = Some(sep_wrap);
                    } else {
                        imo5.put.contig = Some(noop_contig_oom);
                    }
                    let mut out5 = [0u32; 4];
                    assert_eq!(TIFFRGBAImageGet(&raw mut imo5, out5.as_mut_ptr(), 2, 2), 1);
                    TIFFRGBAImageEnd(&raw mut imo5);
                    TIFFClose(ro5);
                    let _ = std::fs::remove_file(&po5);
                }
            }

            // (i) Invalid YCbCrSubSampling `[3, 3]` triggers `validate_readable_main_ifd_dims` (`scanline_size64` Err).
            let (p_yc, c_yc) = mk("bad_ycbcr_sub");
            let pay_yc = 8u32 + 2 + 11 * 12 + 4;
            let ent_yc: [(u16, u16, u32, u32); 11] = [
                (256, 4, 1, 4),
                (257, 4, 1, 4),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 6), // PHOTOMETRIC_YCBCR
                (273, 4, 1, pay_yc),
                (277, 3, 1, 3),
                (278, 4, 1, 4),
                (279, 4, 1, 48),
                (284, 3, 1, 1),
                (530, 3, 2, 3u32 | (3u32 << 16)), // invalid YCbCrSubSampling [3, 3]
            ];
            let mut raw_yc = Vec::from(&b"II*\0"[..]);
            raw_yc.extend_from_slice(&8u32.to_le_bytes());
            raw_yc.extend_from_slice(&11u16.to_le_bytes());
            for (t, ty, cnt, val) in ent_yc {
                raw_yc.extend_from_slice(&t.to_le_bytes());
                raw_yc.extend_from_slice(&ty.to_le_bytes());
                raw_yc.extend_from_slice(&cnt.to_le_bytes());
                raw_yc.extend_from_slice(&val.to_le_bytes());
            }
            raw_yc.extend_from_slice(&0u32.to_le_bytes());
            raw_yc.extend_from_slice(&[0u8; 48]);
            std::fs::write(&p_yc, &raw_yc).unwrap();
            assert!(TIFFOpen(c_yc.as_ptr(), c"r".as_ptr()).is_null());
            let _ = std::fs::remove_file(&p_yc);
        }
    }

    TIFFSetErrorHandler(prev_err);
}

#[test]
fn slongs_codec_pseudotag_readout() {
    let setf = set_field_fn();
    let getf = get_field_fn();
    let getd = get_field_def_fn();

    let cases: &[(u32, u32, u32, u32)] = &[
        (34887, 65565, 4, 4),   // COMPRESSION_LERC -> LERC_VERSION
        (50001, 65568, 82, 82), // COMPRESSION_WEBP -> WEBP_LEVEL
        (50001, 65569, 1, 1),   // COMPRESSION_WEBP -> WEBP_LOSSLESS
        (8, 65557, 7, 7),       // COMPRESSION_ADOBE_DEFLATE -> ZIPQUALITY
        (50000, 65564, 5, 5),   // COMPRESSION_ZSTD -> ZSTD_LEVEL
        (7, 65537, 88, 88),     // COMPRESSION_JPEG -> JPEGQUALITY
        (7, 65538, 1, 1),       // COMPRESSION_JPEG -> JPEGCOLORMODE
    ];

    // SAFETY: Valid handles and matching variadic `(u32)` / `(*mut u32)` C ABI arguments.
    unsafe {
        let prev_err = TIFFSetErrorHandler(None);
        for (idx, &(comp, tag, set_val, expect_val)) in cases.iter().enumerate() {
            let (p, cpath) = temp_tif(&format!("slongs_pseudotag_{idx}"));
            let w = TIFFOpen(cpath.as_ptr(), c"w".as_ptr());
            assert!(!w.is_null());
            assert_eq!(setf(w, 256, 4u32), 1);
            assert_eq!(setf(w, 257, 4u32), 1);
            assert_eq!(setf(w, 258, 8u32), 1);
            assert_eq!(setf(w, 277, 1u32), 1);
            assert_eq!(setf(w, 262, 1u32), 1);
            assert_eq!(setf(w, 259, comp), 1);
            // Codec-backed default pseudo-tag query before explicit `TIFFSetField(tag, ...)`.
            let mut codec_default = 0u32;
            let _ = getf(w, tag, &raw mut codec_default);
            assert_eq!(setf(w, tag, set_val), 1);
            let mut got = 0u32;
            assert_eq!(getf(w, tag, &raw mut got), 1);
            assert_eq!(got, expect_val, "tag {tag} mismatch on get");
            let mut got_def = 0u32;
            assert_eq!(getd(w, tag, &raw mut got_def), 1);
            assert_eq!(got_def, expect_val, "tag {tag} mismatch on get_defaulted");
            TIFFClose(w);
            let _ = std::fs::remove_file(&p);
        }
        TIFFSetErrorHandler(prev_err);
    }
}
