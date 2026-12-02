// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `geo_normalize.h` C ABI implementation: `GTIFGetDefn`, EPSG info queries,
//! angle conversions, `MapSys` conversions, `PROJ` context binding, and `PROJ.4` helpers.

use core::ffi::{c_char, c_int, c_short, c_void};
use std::cell::RefCell;

use crate::abi_types::{CFile, GtifDefn, Gtiff, PjContext};
use crate::catch_ffi;
use crate::core_bridge::{
    abi_defn_to_norm, alloc_registered_proj_context, gtif_angle_string_to_dd,
    gtif_angle_string_to_dd_with_context, gtif_angle_to_dd, gtif_angle_to_dd_with_context,
    gtif_dec_to_dms, gtif_get_datum_info_ex, gtif_get_defn_with_context,
    gtif_get_ellipsoid_info_ex, gtif_get_gcs_info_ex, gtif_get_pcs_info_ex, gtif_get_pm_info_ex,
    gtif_get_proj_trf_info_ex, gtif_get_proj4_defn, gtif_get_uom_angle_info_ex,
    gtif_get_uom_length_info_ex, gtif_map_sys_to_pcs, gtif_map_sys_to_proj, gtif_pcs_to_map_sys,
    gtif_print_defn_with_context, gtif_proj_to_map_sys, gtif_proj4_from_latlong,
    gtif_proj4_to_latlong, gtif_set_from_proj4, norm_defn_to_abi, release_owned_proj_context,
    with_proj_context,
};
use crate::ffi_externs::{
    alloc_c_str, alloc_c_zeroed, c_free, cstr_bytes, cstr_to_string_lossy, write_c_str_bytes,
    write_c_stream,
};
use crate::geotiff::{flush_hot_scalars, gtif_state_mut, invalidate_hot_scalars, sync_abi_state};

thread_local! {
    static DEC_TO_DMS_BUF: RefCell<[u8; 128]> = const { RefCell::new([0; 128]) };
}

// SAFETY: When `out` is non-null, caller guarantees a valid writable `char **out` aligned for `out.write`.
unsafe fn write_opt_cstr(out: *mut *mut c_char, text: &str) {
    if !out.is_null() {
        // SAFETY: Caller guarantees non-null `char **out` writable slot.
        unsafe { out.write(alloc_c_str(text)) };
    }
}

// SAFETY: When `out` is non-null, caller guarantees a valid writable `short *out` aligned for `out.write`.
unsafe fn write_opt_short(out: *mut c_short, code: u16) {
    if !out.is_null() {
        // SAFETY: Caller guarantees non-null `short *out` writable slot.
        unsafe { out.write(i16::try_from(code).unwrap_or(32767)) };
    }
}

// SAFETY: When `out` is non-null, caller guarantees a valid writable `double *out` aligned for `out.write`.
unsafe fn write_opt_f64(out: *mut f64, val: f64) {
    if !out.is_null() {
        // SAFETY: Caller guarantees non-null `double *out` writable slot.
        unsafe { out.write(val) };
    }
}

// SAFETY: When `out` is non-null, caller guarantees a valid writable `int *out` aligned for `out.write`.
unsafe fn write_opt_int(out: *mut c_int, val: c_int) {
    if !out.is_null() {
        // SAFETY: Caller guarantees non-null `int *out` writable slot.
        unsafe { out.write(val) };
    }
}

/// Queries EPSG Projected CRS metadata with an explicit `PJ_CONTEXT *` (`GTIFGetPCSInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetPCSInfoEx(
    ctx: *mut c_void,
    pcs_code: c_int,
    epsg_name: *mut *mut c_char,
    proj_op: *mut c_short,
    uom_length_code: *mut c_short,
    geog_cs: *mut c_short,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(pcs_code) else {
            return 0;
        };
        let Ok(info) = with_proj_context(ctx, |proj_ctx| gtif_get_pcs_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are checked for null in helper functions.
        unsafe {
            write_opt_cstr(epsg_name, &info.pcs_name);
            write_opt_short(proj_op, info.proj_trf_code);
            write_opt_short(uom_length_code, info.uom_length_code);
            write_opt_short(geog_cs, info.gcs_code);
        }
        1
    })
}

/// Queries EPSG Projected CRS metadata using the default context (`GTIFGetPCSInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetPCSInfo(
    pcs_code: c_int,
    epsg_name: *mut *mut c_char,
    proj_op: *mut c_short,
    uom_length_code: *mut c_short,
    geog_cs: *mut c_short,
) -> c_int {
    GTIFGetPCSInfoEx(
        core::ptr::null_mut(),
        pcs_code,
        epsg_name,
        proj_op,
        uom_length_code,
        geog_cs,
    )
}

/// Queries EPSG Coordinate Conversion (`ProjTRF`) metadata with an explicit `PJ_CONTEXT *` (`GTIFGetProjTRFInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetProjTRFInfoEx(
    ctx: *mut c_void,
    proj_trf_code: c_int,
    proj_trf_name: *mut *mut c_char,
    proj_method: *mut c_short,
    proj_params: *mut f64,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(proj_trf_code) else {
            return 0;
        };
        let Ok(info) = with_proj_context(ctx, |proj_ctx| gtif_get_proj_trf_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked; `proj_params` holds 7 doubles if non-null.
        unsafe {
            write_opt_cstr(proj_trf_name, &info.proj_name);
            write_opt_short(proj_method, info.proj_method);
            if !proj_params.is_null() {
                core::ptr::copy_nonoverlapping(info.parms.as_ptr(), proj_params, 7);
            }
        }
        1
    })
}

/// Queries EPSG Coordinate Conversion metadata using the default context (`GTIFGetProjTRFInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetProjTRFInfo(
    proj_trf_code: c_int,
    proj_trf_name: *mut *mut c_char,
    proj_method: *mut c_short,
    proj_params: *mut f64,
) -> c_int {
    GTIFGetProjTRFInfoEx(
        core::ptr::null_mut(),
        proj_trf_code,
        proj_trf_name,
        proj_method,
        proj_params,
    )
}

/// Queries EPSG Geographic CRS metadata with an explicit `PJ_CONTEXT *` (`GTIFGetGCSInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetGCSInfoEx(
    ctx: *mut c_void,
    gcs_code: c_int,
    name: *mut *mut c_char,
    datum: *mut c_short,
    pm: *mut c_short,
    uom_angle: *mut c_short,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(gcs_code) else {
            return 0;
        };
        let Ok(info) = with_proj_context(ctx, |proj_ctx| gtif_get_gcs_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are checked for null before writes.
        unsafe {
            write_opt_cstr(name, &info.gcs_name);
            write_opt_short(datum, info.datum_code);
            write_opt_short(pm, info.pm_code);
            write_opt_short(uom_angle, info.uom_angle_code);
        }
        1
    })
}

/// Queries EPSG Geographic CRS metadata using the default context (`GTIFGetGCSInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetGCSInfo(
    gcs_code: c_int,
    name: *mut *mut c_char,
    datum: *mut c_short,
    pm: *mut c_short,
    uom_angle: *mut c_short,
) -> c_int {
    GTIFGetGCSInfoEx(core::ptr::null_mut(), gcs_code, name, datum, pm, uom_angle)
}

/// Queries EPSG Geodetic Datum metadata with an explicit `PJ_CONTEXT *` (`GTIFGetDatumInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetDatumInfoEx(
    ctx: *mut c_void,
    datum_code: c_int,
    name: *mut *mut c_char,
    ellipsoid: *mut c_short,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(datum_code) else {
            return 0;
        };
        let Ok(info) = with_proj_context(ctx, |proj_ctx| gtif_get_datum_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked.
        unsafe {
            write_opt_cstr(name, &info.datum_name);
            write_opt_short(ellipsoid, info.ellipsoid_code);
        }
        1
    })
}

/// Queries EPSG Geodetic Datum metadata using the default context (`GTIFGetDatumInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetDatumInfo(
    datum_code: c_int,
    name: *mut *mut c_char,
    ellipsoid: *mut c_short,
) -> c_int {
    GTIFGetDatumInfoEx(core::ptr::null_mut(), datum_code, name, ellipsoid)
}

/// Queries EPSG Ellipsoid parameters with an explicit `PJ_CONTEXT *` (`GTIFGetEllipsoidInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetEllipsoidInfoEx(
    ctx: *mut c_void,
    ellipse_code: c_int,
    name: *mut *mut c_char,
    semi_major: *mut f64,
    semi_minor: *mut f64,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(ellipse_code) else {
            return 0;
        };
        let Ok(info) =
            with_proj_context(ctx, |proj_ctx| gtif_get_ellipsoid_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked.
        unsafe {
            write_opt_cstr(name, &info.ellipsoid_name);
            write_opt_f64(semi_major, info.semi_major_m);
            write_opt_f64(semi_minor, info.semi_minor_m);
        }
        1
    })
}

/// Queries EPSG Ellipsoid parameters using the default context (`GTIFGetEllipsoidInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetEllipsoidInfo(
    ellipsoid: c_int,
    name: *mut *mut c_char,
    semi_major: *mut f64,
    semi_minor: *mut f64,
) -> c_int {
    GTIFGetEllipsoidInfoEx(
        core::ptr::null_mut(),
        ellipsoid,
        name,
        semi_major,
        semi_minor,
    )
}

/// Queries EPSG Prime Meridian metadata with an explicit `PJ_CONTEXT *` (`GTIFGetPMInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetPMInfoEx(
    ctx: *mut c_void,
    pm_code: c_int,
    name: *mut *mut c_char,
    offset: *mut f64,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(pm_code) else {
            return 0;
        };
        let Ok(info) = with_proj_context(ctx, |proj_ctx| gtif_get_pm_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked.
        unsafe {
            write_opt_cstr(name, &info.pm_name);
            write_opt_f64(offset, info.offset_deg);
        }
        1
    })
}

/// Queries EPSG Prime Meridian metadata using the default context (`GTIFGetPMInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetPMInfo(
    pm_code: c_int,
    name: *mut *mut c_char,
    long_to_greenwich: *mut f64,
) -> c_int {
    GTIFGetPMInfoEx(core::ptr::null_mut(), pm_code, name, long_to_greenwich)
}

/// Queries EPSG linear unit metadata with an explicit `PJ_CONTEXT *` (`GTIFGetUOMLengthInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetUOMLengthInfoEx(
    ctx: *mut c_void,
    uom_length_code: c_int,
    uom_name: *mut *mut c_char,
    in_meters: *mut f64,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(uom_length_code) else {
            return 0;
        };
        let Ok(info) =
            with_proj_context(ctx, |proj_ctx| gtif_get_uom_length_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked.
        unsafe {
            write_opt_cstr(uom_name, &info.uom_name);
            write_opt_f64(in_meters, info.in_meters);
        }
        1
    })
}

/// Queries EPSG linear unit metadata using the default context (`GTIFGetUOMLengthInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetUOMLengthInfo(
    uom_length_code: c_int,
    uom_name: *mut *mut c_char,
    in_meters: *mut f64,
) -> c_int {
    GTIFGetUOMLengthInfoEx(core::ptr::null_mut(), uom_length_code, uom_name, in_meters)
}

/// Queries EPSG angular unit metadata with an explicit `PJ_CONTEXT *` (`GTIFGetUOMAngleInfoEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetUOMAngleInfoEx(
    ctx: *mut c_void,
    uom_angle_code: c_int,
    uom_name: *mut *mut c_char,
    in_degrees: *mut f64,
) -> c_int {
    catch_ffi(0, || {
        let Ok(code) = u16::try_from(uom_angle_code) else {
            return 0;
        };
        let Ok(info) =
            with_proj_context(ctx, |proj_ctx| gtif_get_uom_angle_info_ex(proj_ctx, code))
        else {
            return 0;
        };
        // SAFETY: Optional out-pointers are null-checked.
        unsafe {
            write_opt_cstr(uom_name, &info.uom_name);
            write_opt_f64(in_degrees, info.in_degrees);
        }
        1
    })
}

/// Queries EPSG angular unit metadata using the default context (`GTIFGetUOMAngleInfo`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetUOMAngleInfo(
    uom_angle_code: c_int,
    uom_name: *mut *mut c_char,
    in_degrees: *mut f64,
) -> c_int {
    GTIFGetUOMAngleInfoEx(core::ptr::null_mut(), uom_angle_code, uom_name, in_degrees)
}

/// Converts an angle string into decimal degrees (`GTIFAngleStringToDD`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFAngleStringToDD(angle_str: *const c_char, uom_angle: c_int) -> f64 {
    catch_ffi(0.0, || {
        let Some(raw) = cstr_to_string_lossy(angle_str) else {
            return 0.0;
        };
        let _ = (
            gtif_angle_string_to_dd_with_context,
            gtif_angle_to_dd_with_context,
        );
        gtif_angle_string_to_dd(&raw, uom_angle)
    })
}

/// Converts an angle in `uom_angle` units to decimal degrees (`GTIFAngleToDD`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFAngleToDD(angle: f64, uom_angle: c_int) -> f64 {
    catch_ffi(angle, || gtif_angle_to_dd(angle, uom_angle))
}

/// Attaches an external `PJ_CONTEXT *` to `gtif`, releasing any previously owned context (`GTIFAttachPROJContext`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFAttachPROJContext(gtif: *mut Gtiff, pj_context: *mut c_void) {
    catch_ffi((), || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return;
        };
        if state.abi.own_pj_context != 0 {
            release_owned_proj_context(state.abi.pj_context);
        }
        state.abi.pj_context = pj_context.cast::<PjContext>();
        state.abi.own_pj_context = 0;
    });
}

/// Returns the `PJ_CONTEXT *` associated with `gtif`, optionally instantiating one (`GTIFGetPROJContext`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetPROJContext(
    gtif: *mut Gtiff,
    instantiate_if_needed: c_int,
    out_gtif_own_pj_context: *mut c_int,
) -> *mut c_void {
    catch_ffi(core::ptr::null_mut(), || {
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            // SAFETY: Optional out-pointer `out_gtif_own_pj_context` is checked for null.
            unsafe { write_opt_int(out_gtif_own_pj_context, 0) };
            return core::ptr::null_mut();
        };
        if state.abi.pj_context.is_null() && instantiate_if_needed != 0 {
            let ctx = alloc_registered_proj_context();
            state.abi.pj_context = ctx;
            state.abi.own_pj_context = i32::from(!ctx.is_null());
        }
        // SAFETY: Optional out-pointer `out_gtif_own_pj_context` is checked for null.
        unsafe { write_opt_int(out_gtif_own_pj_context, state.abi.own_pj_context) };
        state.abi.pj_context.cast::<c_void>()
    })
}

/// Normalizes `GeoKeys` from `gtif` into `*defn` (`GTIFGetDefn`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetDefn(gtif: *mut Gtiff, defn: *mut GtifDefn) -> c_int {
    catch_ffi(0, || {
        if defn.is_null() {
            return 0;
        }
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        flush_hot_scalars(state);
        let norm = with_proj_context(state.abi.pj_context.cast::<c_void>(), |ctx| {
            gtif_get_defn_with_context(&state.inner, ctx)
        });
        let abi = norm_defn_to_abi(&norm);
        // SAFETY: `defn` is a non-null writable `GTIFDefn *`.
        unsafe { defn.write(abi) };
        1
    })
}

/// Formats and prints `defn` to `fp` (`GTIFPrintDefn`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFPrintDefn(defn: *mut GtifDefn, fp: *mut CFile) {
    GTIFPrintDefnEx(core::ptr::null_mut(), defn, fp);
}

/// Formats and prints `defn` to `fp` with optional `GTIF *` context (`GTIFPrintDefnEx`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFPrintDefnEx(gtif: *mut Gtiff, defn: *mut GtifDefn, fp: *mut CFile) {
    catch_ffi((), || {
        if defn.is_null() || fp.is_null() {
            return;
        }
        // SAFETY: `gtif` is nullable; `defn` is non-null readable `GTIFDefn *`.
        let state = unsafe { gtif_state_mut(gtif) };
        let norm = abi_defn_to_norm(unsafe { &*defn });
        let ctx_ptr = state
            .as_deref()
            .map_or(core::ptr::null_mut(), |s| s.abi.pj_context.cast::<c_void>());
        let text = with_proj_context(ctx_ptr, |ctx| {
            gtif_print_defn_with_context(state.as_deref().map(|s| &s.inner), &norm, ctx)
        });
        let _ = write_c_stream(fp, text.as_bytes());
    });
}

/// Allocates a zero-initialized `GTIFDefn` (`GTIFAllocDefn`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFAllocDefn() -> *mut GtifDefn {
    catch_ffi(core::ptr::null_mut(), || {
        let ptr = alloc_c_zeroed(core::mem::size_of::<GtifDefn>()).cast::<GtifDefn>();
        if !ptr.is_null() {
            // SAFETY: `ptr` points to freshly zero-allocated `GtifDefn`.
            unsafe { ptr.write(GtifDefn::new_zeroed()) };
        }
        ptr
    })
}

/// Frees a `GTIFDefn *` allocated by `GTIFAllocDefn` (`GTIFFreeDefn`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFFreeDefn(defn: *mut GtifDefn) {
    catch_ffi((), || {
        c_free(defn.cast::<c_void>());
    });
}

/// Formats decimal degrees into DMS representation stored in a static buffer (`GTIFDecToDMS`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFDecToDMS(angle: f64, axis: *const c_char, precision: c_int) -> *const c_char {
    catch_ffi(core::ptr::null(), || {
        let axis_str = cstr_bytes(axis)
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("Long");
        let prec = usize::try_from(precision).unwrap_or(0);
        let formatted = gtif_dec_to_dms(angle, axis_str, prec);
        DEC_TO_DMS_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            write_c_str_bytes(&mut *buf, &formatted).cast_const()
        })
    })
}

/// Maps a `MapSys` + `Datum` + `Zone` into an EPSG PCS code (`GTIFMapSysToPCS`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFMapSysToPCS(map_sys: c_int, datum: c_int, zone: c_int) -> c_int {
    catch_ffi(crate::abi_types::KV_USER_DEFINED as c_int, || {
        gtif_map_sys_to_pcs(map_sys, datum, zone)
    })
}

/// Maps a `MapSys` + `Zone` into a `GeoTIFF` projection code (`GTIFMapSysToProj`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFMapSysToProj(map_sys: c_int, zone: c_int) -> c_int {
    catch_ffi(crate::abi_types::KV_USER_DEFINED as c_int, || {
        gtif_map_sys_to_proj(map_sys, zone)
    })
}

/// Extracts `(MapSys, Datum, Zone)` from an EPSG PCS code (`GTIFPCSToMapSys`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFPCSToMapSys(pcs_code: c_int, datum: *mut c_int, zone: *mut c_int) -> c_int {
    catch_ffi(crate::abi_types::KV_USER_DEFINED as c_int, || {
        let (ms, d, z) = gtif_pcs_to_map_sys(pcs_code);
        // SAFETY: Optional out-pointers are checked for null.
        unsafe {
            write_opt_int(datum, d);
            write_opt_int(zone, z);
        }
        ms
    })
}

/// Extracts `(MapSys, Zone)` from a `GeoTIFF` `ProjectionGeoKey` code (`GTIFProjToMapSys`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFProjToMapSys(proj_code: c_int, zone: *mut c_int) -> c_int {
    catch_ffi(crate::abi_types::KV_USER_DEFINED as c_int, || {
        let (ms, z) = gtif_proj_to_map_sys(proj_code);
        // SAFETY: Optional out-pointer `zone` is checked for null.
        unsafe { write_opt_int(zone, z) };
        ms
    })
}

/// Formats `defn` into a caller-freeable `PROJ.4` string (`GTIFGetProj4Defn`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFGetProj4Defn(defn: *mut GtifDefn) -> *mut c_char {
    catch_ffi(core::ptr::null_mut(), || {
        if defn.is_null() {
            return core::ptr::null_mut();
        }
        // SAFETY: `defn` is non-null readable `GTIFDefn *`.
        let norm = abi_defn_to_norm(unsafe { &*defn });
        alloc_c_str(&gtif_get_proj4_defn(&norm))
    })
}

fn proj4_batch(
    defn: *mut GtifDefn,
    n_points: c_int,
    x: *mut f64,
    y: *mut f64,
    forward_to_latlong: bool,
) -> c_int {
    if defn.is_null() || n_points < 0 {
        return 0;
    }
    if n_points == 0 {
        return 1;
    }
    if x.is_null() || y.is_null() {
        return 0;
    }
    let n = usize::try_from(n_points).unwrap_or(0);
    // SAFETY: `defn` is a non-null `GTIFDefn *`; reading `x`/`y` element-wise permits aliasing (`x == y`) and unaligned buffers.
    let norm = abi_defn_to_norm(unsafe { &*defn });
    let mut coords: Vec<(f64, f64)> = Vec::new();
    if coords.try_reserve_exact(n).is_err() {
        return 0;
    }
    for i in 0..n {
        // SAFETY: `x` and `y` each hold `n` readable `f64` elements.
        let (px, py) = unsafe { (x.add(i).read_unaligned(), y.add(i).read_unaligned()) };
        coords.push((px, py));
    }
    let res = if forward_to_latlong {
        gtif_proj4_to_latlong(&norm, &mut coords)
    } else {
        gtif_proj4_from_latlong(&norm, &mut coords)
    };
    if res.is_err() {
        return 0;
    }
    for (i, (nx, ny)) in coords.into_iter().enumerate() {
        // SAFETY: `x` and `y` each hold `n` writable `f64` elements.
        unsafe {
            x.add(i).write_unaligned(nx);
            y.add(i).write_unaligned(ny);
        }
    }
    1
}

/// Projects points in-place from PCS `(x, y)` to geographic `(lon, lat)` (`GTIFProj4ToLatLong`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFProj4ToLatLong(
    defn: *mut GtifDefn,
    n_points: c_int,
    x: *mut f64,
    y: *mut f64,
) -> c_int {
    catch_ffi(0, || proj4_batch(defn, n_points, x, y, true))
}

/// Projects points in-place from geographic `(lon, lat)` to PCS `(x, y)` (`GTIFProj4FromLatLong`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFProj4FromLatLong(
    defn: *mut GtifDefn,
    n_points: c_int,
    x: *mut f64,
    y: *mut f64,
) -> c_int {
    catch_ffi(0, || proj4_batch(defn, n_points, x, y, false))
}

/// Populates `GeoKeys` on `gtif` from a `PROJ.4` definition string (`GTIFSetFromProj4`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFSetFromProj4(gtif: *mut Gtiff, proj4: *const c_char) -> c_int {
    catch_ffi(0, || {
        let Some(proj4_str) = cstr_to_string_lossy(proj4) else {
            return 0;
        };
        // SAFETY: Caller passed `GTIF *`.
        let Some(state) = (unsafe { gtif_state_mut(gtif) }) else {
            return 0;
        };
        flush_hot_scalars(state);
        invalidate_hot_scalars(state);
        if gtif_set_from_proj4(&mut state.inner, &proj4_str).is_ok() {
            state.abi.gt_flags |= crate::abi_types::GtiffFlags::FileModified as c_int;
            sync_abi_state(state);
            1
        } else {
            sync_abi_state(state);
            0
        }
    })
}

/// Closes cached CSV table handles (no-op in pure-Rust `proj-lite-rs` backend) (`GTIFDeaccessCSV`).
#[unsafe(no_mangle)]
pub extern "C" fn GTIFDeaccessCSV() {
    catch_ffi((), || {});
}
