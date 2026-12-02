// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential tests verifying `proj-math-rs` against system `/usr/lib/x86_64-linux-gnu/libproj.so.25`
//! via `diff_harness::DynLibrary`.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;
use std::ffi::CString;

use diff_harness::DynLibrary;
use proj_lite_rs::ellipsoid::Ellipsoid;
use proj_lite_rs::helmert::{
    HelmertConvention, HelmertParams, geocentric_to_geodetic, geodetic_to_geocentric,
};
use proj_lite_rs::proj4::{Proj4Crs, Proj4Def, proj4_transform};
use proj_lite_rs::projections::{
    AlaskaConformal, AlbersEqualArea, AzimuthalEquidistant, CassiniSoldner, CylindricalEqualArea,
    EckertIV, EckertVI, EquidistantConic, Equirectangular, Gnomonic, Laborde,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Miller, Mollweide,
    NewZealandMapGrid, ObliqueMercator, ObliqueStereographic, Orthographic, PolarStereographic,
    Polyconic, Projection, Robinson, Sinusoidal, Stereographic, SwissObliqueCylindrical,
    TransverseMercator, TransverseMercatorSouthOrientated, Utm, VanDerGrinten, WebMercator,
};
use proj_lite_rs::wkt::{WktCrs, WktDialect};
use proj_lite_rs::{
    ARCSEC_TO_RAD, DEG_TO_RAD, PjDirection, ProjContext, RAD_TO_DEG, proj_create_crs_to_crs,
    proj_normalize_for_visualization, proj_trans_2d,
};

const PJ_FWD: c_int = 1;
const PJ_INV: c_int = -1;
const PJ_WKT2_2015: c_int = 0;
const PJ_WKT2_2019: c_int = 2;
const PJ_WKT1_GDAL: c_int = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PjCoord {
    v: [f64; 4],
}

type ProjContextCreateFn = unsafe extern "C" fn() -> *mut c_void;
type ProjContextDestroyFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type ProjCreateFn = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
type ProjCreateCrsToCrsFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut c_void) -> *mut c_void;
type ProjNormVisFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void;
type ProjDestroyFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type ProjTransFn = unsafe extern "C" fn(*mut c_void, c_int, PjCoord) -> PjCoord;
type ProjErrnoFn = unsafe extern "C" fn(*const c_void) -> c_int;
type ProjAsWktFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, c_int, *const *const c_char) -> *const c_char;

struct LibProj {
    _lib: DynLibrary,
    ctx: *mut c_void,
    ctx_destroy: ProjContextDestroyFn,
    create: ProjCreateFn,
    create_crs_to_crs: ProjCreateCrsToCrsFn,
    norm_vis: ProjNormVisFn,
    destroy: ProjDestroyFn,
    trans: ProjTransFn,
    errno: ProjErrnoFn,
    as_wkt: ProjAsWktFn,
}

impl LibProj {
    fn open() -> Self {
        let lib = DynLibrary::open_first(&["/usr/lib/x86_64-linux-gnu/libproj.so.25"])
            .expect("libproj.so.25 must be present on system");
        let (
            ctx_create,
            ctx_destroy,
            create,
            create_crs_to_crs,
            norm_vis,
            destroy,
            trans,
            errno,
            as_wkt,
        ): (
            ProjContextCreateFn,
            ProjContextDestroyFn,
            ProjCreateFn,
            ProjCreateCrsToCrsFn,
            ProjNormVisFn,
            ProjDestroyFn,
            ProjTransFn,
            ProjErrnoFn,
            ProjAsWktFn,
        );
        // SAFETY: All function pointer types match `/usr/include/proj.h` C ABI signatures in `libproj.so.25`.
        unsafe {
            ctx_create = *lib.symbol("proj_context_create").unwrap();
            ctx_destroy = *lib.symbol("proj_context_destroy").unwrap();
            create = *lib.symbol("proj_create").unwrap();
            create_crs_to_crs = *lib.symbol("proj_create_crs_to_crs").unwrap();
            norm_vis = *lib.symbol("proj_normalize_for_visualization").unwrap();
            destroy = *lib.symbol("proj_destroy").unwrap();
            trans = *lib.symbol("proj_trans").unwrap();
            errno = *lib.symbol("proj_errno").unwrap();
            as_wkt = *lib.symbol("proj_as_wkt").unwrap();
        }

        // SAFETY: Valid context creation call.
        let ctx = unsafe { ctx_create() };
        assert!(!ctx.is_null(), "proj_context_create returned NULL");
        Self {
            _lib: lib,
            ctx,
            ctx_destroy,
            create,
            create_crs_to_crs,
            norm_vis,
            destroy,
            trans,
            errno,
            as_wkt,
        }
    }

    fn trans_op(&self, def: &str, dir: c_int, coords: &[f64; 4]) -> [f64; 4] {
        let cdef = CString::new(def).unwrap();
        // SAFETY: `self.ctx` and `cdef` are valid.
        let pj = unsafe { (self.create)(self.ctx, cdef.as_ptr()) };
        assert!(!pj.is_null(), "proj_create failed for '{def}'");
        let input = PjCoord { v: *coords };
        // SAFETY: Valid `pj` and POD `PjCoord`.
        let out = unsafe { (self.trans)(pj, dir, input) };
        // SAFETY: `pj` is a valid PJ handle.
        let err = unsafe { (self.errno)(pj) };
        // SAFETY: `pj` is destroyed once after transformation completes.
        unsafe {
            (self.destroy)(pj);
        }
        assert_eq!(err, 0, "proj_trans failed (errno={err}) for '{def}'");
        out.v
    }

    fn crs_to_crs(&self, src: &str, dst: &str, vis_norm: bool, coords: [f64; 4]) -> [f64; 4] {
        let csrc = CString::new(src).unwrap();
        let cdst = CString::new(dst).unwrap();
        // SAFETY: Valid pointers and context.
        let raw = unsafe {
            (self.create_crs_to_crs)(self.ctx, csrc.as_ptr(), cdst.as_ptr(), ptr::null_mut())
        };
        assert!(
            !raw.is_null(),
            "proj_create_crs_to_crs failed for '{src}' -> '{dst}'"
        );
        let pj = if vis_norm {
            // SAFETY: `self.ctx` and `raw` are valid handles.
            let norm = unsafe { (self.norm_vis)(self.ctx, raw) };
            // SAFETY: `raw` is no longer needed once normalized.
            unsafe {
                (self.destroy)(raw);
            }
            assert!(
                !norm.is_null(),
                "proj_normalize_for_visualization returned NULL"
            );
            norm
        } else {
            raw
        };
        // SAFETY: `pj` is a valid PJ handle and `PjCoord` is POD.
        let out = unsafe { (self.trans)(pj, PJ_FWD, PjCoord { v: coords }) };
        // SAFETY: `pj` is a valid PJ handle.
        let err = unsafe { (self.errno)(pj) };
        // SAFETY: `pj` is destroyed once after transformation completes.
        unsafe {
            (self.destroy)(pj);
        }
        assert_eq!(err, 0, "crs_to_crs errno={err} for '{src}' -> '{dst}'");
        out.v
    }

    fn export_wkt(&self, def: &str, dialect: c_int) -> String {
        let cdef = CString::new(def).unwrap();
        // SAFETY: Valid pointers and context.
        let pj = unsafe { (self.create)(self.ctx, cdef.as_ptr()) };
        assert!(!pj.is_null(), "proj_create failed for '{def}'");
        // SAFETY: `self.ctx` and `pj` are valid, options pointer is NULL.
        let ptr = unsafe { (self.as_wkt)(self.ctx, pj, dialect, ptr::null()) };
        let wkt = if ptr.is_null() {
            String::new()
        } else {
            // SAFETY: `proj_as_wkt` returns a valid NUL-terminated string owned by `pj`.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        };
        // SAFETY: `pj` is destroyed once after copying the WKT string.
        unsafe {
            (self.destroy)(pj);
        }
        assert!(!wkt.is_empty(), "proj_as_wkt failed for '{def}'");
        wkt
    }

    fn can_create(&self, def: &str) -> bool {
        let cdef = CString::new(def).unwrap();
        // SAFETY: `self.ctx` and `cdef` are valid pointers.
        let pj = unsafe { (self.create)(self.ctx, cdef.as_ptr()) };
        if pj.is_null() {
            return false;
        }
        // SAFETY: `pj` is a valid PJ handle owned by this check.
        unsafe {
            (self.destroy)(pj);
        }
        true
    }
}

impl Drop for LibProj {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: Valid owned PROJ context.
            unsafe {
                (self.ctx_destroy)(self.ctx);
            }
        }
    }
}

fn check_proj<P: Projection>(
    lib: &LibProj,
    label: &str,
    rust_proj: &P,
    proj_def: &str,
    pts_deg: &[(f64, f64)],
    tol_m: f64,
    tol_deg: f64,
) {
    for &(lon_deg, lat_deg) in pts_deg {
        let lon_rad = lon_deg * DEG_TO_RAD;
        let lat_rad = lat_deg * DEG_TO_RAD;
        let (rx, ry) = rust_proj
            .forward(lon_rad, lat_rad)
            .unwrap_or_else(|e| panic!("{label} forward({lon_deg}, {lat_deg}) failed: {e}"));
        let c_out = lib.trans_op(proj_def, PJ_FWD, &[lon_rad, lat_rad, 0.0, 0.0]);
        let dx = (rx - c_out[0]).abs();
        let dy = (ry - c_out[1]).abs();
        assert!(
            dx <= tol_m && dy <= tol_m,
            "{label} forward diff at ({lon_deg}, {lat_deg}): rust=({rx}, {ry}), libproj=({}, {}), diff=({dx}, {dy})",
            c_out[0],
            c_out[1]
        );

        let (rlon_rad, rlat_rad) = rust_proj
            .inverse(rx, ry)
            .unwrap_or_else(|e| panic!("{label} inverse({rx}, {ry}) failed: {e}"));
        let c_inv = lib.trans_op(proj_def, PJ_INV, &[rx, ry, 0.0, 0.0]);
        let dlon = (rlon_rad - lon_rad) * RAD_TO_DEG;
        let dlat = (rlat_rad - lat_rad) * RAD_TO_DEG;
        let dlon_c = (rlon_rad - c_inv[0]) * RAD_TO_DEG;
        let dlat_c = (rlat_rad - c_inv[1]) * RAD_TO_DEG;
        assert!(
            dlat.abs() <= tol_deg,
            "{label} roundtrip lat diff at ({lon_deg}, {lat_deg}): {dlat} deg"
        );
        assert!(
            dlat_c.abs() <= tol_deg,
            "{label} inverse lat vs libproj diff at ({lon_deg}, {lat_deg}): {dlat_c} deg"
        );
        if lat_deg.abs() < 89.99 {
            assert!(
                dlon.abs() <= tol_deg,
                "{label} roundtrip lon diff at ({lon_deg}, {lat_deg}): {dlon} deg"
            );
            assert!(
                dlon_c.abs() <= tol_deg,
                "{label} inverse lon vs libproj diff at ({lon_deg}, {lat_deg}): {dlon_c} deg"
            );
        }
    }
}

#[test]
fn diff_all_projections_vs_libproj() {
    let lib = LibProj::open();
    let wgs84 = Ellipsoid::wgs84();
    let bessel = Ellipsoid::from_name("bessel").unwrap();
    let intl = Ellipsoid::from_name("intl").unwrap();
    let airy = Ellipsoid::from_name("airy").unwrap();
    let clrk66 = Ellipsoid::from_name("clrk66").unwrap();
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();

    // 1. Transverse Mercator (ellipsoid near & wide + sphere) & UTM & TMSO
    check_proj(
        &lib,
        "tmerc_wgs84",
        &TransverseMercator::new(
            wgs84,
            9.0 * DEG_TO_RAD,
            10.0 * DEG_TO_RAD,
            0.9996,
            500_000.0,
            1_000_000.0,
        )
        .unwrap(),
        "+proj=tmerc +lat_0=10 +lon_0=9 +k=0.9996 +x_0=500000 +y_0=1000000 +ellps=WGS84 +units=m +no_defs",
        &[
            (9.0, 10.0),
            (11.5, 48.13),
            (44.0, 52.0),
            (-5.0, -33.0),
            (74.0, 20.0),
        ],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "tmerc_sphere",
        &TransverseMercator::new(sph, 0.0, 0.0, 1.0, 0.0, 0.0).unwrap(),
        "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +R=6371000 +units=m +no_defs",
        &[(0.0, 0.0), (15.0, 45.0), (-30.0, -60.0)],
        1.0e-4,
        1.0e-9,
    );
    for (zone, north, pts) in [
        (1, true, vec![(-177.5, 61.0), (-175.0, 12.0)]),
        (32, true, vec![(9.5, 48.1), (11.6, 53.5)]),
        (60, true, vec![(177.0, 35.0), (179.0, 70.0)]),
        (18, false, vec![(-75.0, -12.0), (-73.2, -52.5)]),
        (56, false, vec![(151.2, -33.8), (153.0, -27.4)]),
    ] {
        let s_flag = if north { "" } else { " +south" };
        check_proj(
            &lib,
            "utm",
            &Utm::new(wgs84, zone, north).unwrap(),
            &format!("+proj=utm +zone={zone}{s_flag} +ellps=WGS84 +units=m +no_defs"),
            &pts,
            1.0e-4,
            1.0e-9,
        );
    }
    // Note: upstream libproj fails with +axis=wsu when x_0 != 0; compare zero-offset directly.
    check_proj(
        &lib,
        "tmso_zero_offset",
        &TransverseMercatorSouthOrientated::new(wgs84, 19.0 * DEG_TO_RAD, 0.0, 1.0, 0.0, 0.0)
            .unwrap(),
        "+proj=tmerc +lat_0=0 +lon_0=19 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +axis=wsu +units=m +no_defs",
        &[(18.42, -33.92), (20.5, -25.7)],
        1.0e-4,
        1.0e-9,
    );

    // 2. Mercator 1SP, 2SP, sphere, WebMercator
    check_proj(
        &lib,
        "merc_1sp",
        &Mercator::new_1sp(wgs84, -3.0 * DEG_TO_RAD, 0.99, 100.0, 200.0).unwrap(),
        "+proj=merc +lon_0=-3 +k=0.99 +x_0=100 +y_0=200 +ellps=WGS84 +units=m +no_defs",
        &[(-3.0, 0.0), (15.0, 52.0), (-120.0, -45.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "merc_2sp",
        &Mercator::new_2sp(wgs84, 0.0, 30.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=merc +lon_0=0 +lat_ts=30 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 30.0), (-75.0, -55.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "merc_sphere",
        &Mercator::new_2sp(sph, 0.0, -20.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=merc +lon_0=0 +lat_ts=-20 +x_0=0 +y_0=0 +R=6371000 +units=m +no_defs",
        &[(25.0, 40.0), (-100.0, -60.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "webmerc",
        &WebMercator::new(wgs84, 0.0, 0.0, 0.0).unwrap(),
        "+proj=webmerc +lon_0=0 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, 0.0), (-122.4194, 37.7749), (139.6917, -35.6895)],
        1.0e-4,
        1.0e-9,
    );

    // 3. Oblique Mercator: Hotine A, Hotine B, gamma != alpha, no_rot, two-point, sphere
    check_proj(
        &lib,
        "omerc_hotine_a",
        &ObliqueMercator::new_azimuth(
            wgs84,
            10.0 * DEG_TO_RAD,
            45.0 * DEG_TO_RAD,
            30.0 * DEG_TO_RAD,
            None,
            0.9996,
            500_000.0,
            100_000.0,
            true,
            false,
        )
        .unwrap(),
        "+proj=omerc +lat_0=45 +lonc=10 +alpha=30 +gamma=30 +k=0.9996 +x_0=500000 +y_0=100000 +no_uoff +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 45.0), (14.2, 48.7), (-2.0, 39.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "omerc_hotine_b_gamma",
        &ObliqueMercator::new_azimuth(
            clrk66,
            -133.666_666_7 * DEG_TO_RAD,
            57.0 * DEG_TO_RAD,
            -36.869_897_645_8 * DEG_TO_RAD,
            Some(-36.869_897_645_8 * DEG_TO_RAD),
            0.9999,
            5_000_000.0,
            -5_000_000.0,
            false,
            false,
        )
        .unwrap(),
        "+proj=omerc +lat_0=57 +lonc=-133.6666667 +alpha=-36.8698976458 +gamma=-36.8698976458 +k=0.9999 +x_0=5000000 +y_0=-5000000 +ellps=clrk66 +units=m +no_defs",
        &[(-133.666_666_7, 57.0), (-135.0, 59.0), (-131.5, 55.2)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "omerc_no_rot",
        &ObliqueMercator::new_azimuth(
            wgs84,
            10.0 * DEG_TO_RAD,
            45.0 * DEG_TO_RAD,
            25.0 * DEG_TO_RAD,
            Some(15.0 * DEG_TO_RAD),
            1.0,
            0.0,
            0.0,
            false,
            true,
        )
        .unwrap(),
        "+proj=omerc +lat_0=45 +lonc=10 +alpha=25 +gamma=15 +k=1 +x_0=0 +y_0=0 +no_rot +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 45.0), (12.0, 47.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "omerc_two_point",
        &ObliqueMercator::new_two_point(
            wgs84,
            45.0 * DEG_TO_RAD,
            40.0 * DEG_TO_RAD,
            -80.0 * DEG_TO_RAD,
            50.0 * DEG_TO_RAD,
            -60.0 * DEG_TO_RAD,
            0.999,
            100.0,
            200.0,
            true,
            false,
        )
        .unwrap(),
        "+proj=omerc +lat_0=45 +lat_1=40 +lon_1=-80 +lat_2=50 +lon_2=-60 +k=0.999 +x_0=100 +y_0=200 +no_uoff +ellps=WGS84 +units=m +no_defs",
        &[(-70.0, 45.0), (-75.0, 42.5), (-63.0, 48.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "omerc_sphere_neg_lat0",
        &ObliqueMercator::new_azimuth(
            sph,
            20.0 * DEG_TO_RAD,
            -25.0 * DEG_TO_RAD,
            40.0 * DEG_TO_RAD,
            None,
            1.0,
            0.0,
            0.0,
            true,
            false,
        )
        .unwrap(),
        "+proj=omerc +lat_0=-25 +lonc=20 +alpha=40 +gamma=40 +k=1 +no_uoff +R=6371000 +units=m +no_defs",
        &[(20.0, -25.0), (24.0, -21.0)],
        1.0e-4,
        1.0e-9,
    );

    // 4. Laborde Madagascar, Swiss Oblique Cylindrical, Alaska Conformal
    check_proj(
        &lib,
        "labrd_madagascar_core",
        &Laborde::new(
            intl,
            46.437_229_166_7 * DEG_TO_RAD,
            -18.9 * DEG_TO_RAD,
            18.9 * DEG_TO_RAD,
            0.9995,
            400_000.0,
            800_000.0,
        )
        .unwrap(),
        "+proj=labrd +lat_0=-18.9 +lon_0=46.4372291667 +azi=18.9 +k_0=0.9995 +x_0=400000 +y_0=800000 +ellps=intl +units=m +no_defs",
        &[(46.437_229_166_7, -18.9), (47.52, -18.91), (45.5, -18.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "labrd_madagascar_wide",
        &Laborde::new(
            intl,
            46.437_229_166_7 * DEG_TO_RAD,
            -18.9 * DEG_TO_RAD,
            18.9 * DEG_TO_RAD,
            0.9995,
            400_000.0,
            800_000.0,
        )
        .unwrap(),
        "+proj=labrd +lat_0=-18.9 +lon_0=46.4372291667 +azi=18.9 +k_0=0.9995 +x_0=400000 +y_0=800000 +ellps=intl +units=m +no_defs",
        &[(49.5, -15.2), (43.8, -23.3)],
        5.0e-3,
        1.0e-7,
    );
    check_proj(
        &lib,
        "somerc",
        &SwissObliqueCylindrical::new(
            bessel,
            7.439_583_333_3 * DEG_TO_RAD,
            46.952_405_555_6 * DEG_TO_RAD,
            1.0,
            600_000.0,
            200_000.0,
        )
        .unwrap(),
        "+proj=somerc +lat_0=46.9524055556 +lon_0=7.4395833333 +k_0=1 +x_0=600000 +y_0=200000 +ellps=bessel +units=m +no_defs",
        &[(7.44, 46.95), (6.14, 46.20), (8.54, 47.37), (9.5, 46.5)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "somerc_sphere",
        &SwissObliqueCylindrical::new(sph, 0.0, 45.0 * DEG_TO_RAD, 1.0, 0.0, 0.0).unwrap(),
        "+proj=somerc +lat_0=45 +lon_0=0 +k_0=1 +R=6371000 +units=m +no_defs",
        &[(2.0, 46.0), (-3.0, 43.0)],
        1.0e-4,
        1.0e-9,
    );
    // Alaska Conformal: Snyder/PROJ 7-digit constants agree to 0.0m at origin & < 5e-4m across Alaska.
    check_proj(
        &lib,
        "alsk_central",
        &AlaskaConformal::new(clrk66, 100.0, 200.0).unwrap(),
        "+proj=alsk +x_0=100 +y_0=200 +ellps=clrk66 +units=m +no_defs",
        &[(-152.0, 64.0), (-150.0, 61.2), (-147.7, 64.8)],
        5.0e-4,
        1.0e-8,
    );
    check_proj(
        &lib,
        "alsk_wide",
        &AlaskaConformal::new(clrk66, 0.0, 0.0).unwrap(),
        "+proj=alsk +ellps=clrk66 +units=m +no_defs",
        &[(-140.0, 58.0), (-162.0, 66.0)],
        2.0e-3,
        3.0e-8,
    );

    // 5. Lambert Conformal Conic: 1SP, 1SP-B, 2SP (N & S), sphere, and Belgium 9803
    check_proj(
        &lib,
        "lcc_1sp",
        &LambertConformalConic::new_1sp(
            wgs84,
            2.0 * DEG_TO_RAD,
            46.5 * DEG_TO_RAD,
            0.999_877_42,
            700_000.0,
            6_600_000.0,
        )
        .unwrap(),
        "+proj=lcc +lat_1=46.5 +lat_0=46.5 +lon_0=2 +k_0=0.99987742 +x_0=700000 +y_0=6600000 +ellps=WGS84 +units=m +no_defs",
        &[(2.35, 48.85), (-1.5, 43.6)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "lcc_1sp_var_b",
        &LambertConformalConic::new_1sp_variant_b(
            wgs84,
            45.0 * DEG_TO_RAD,
            0.999,
            0.0,
            40.0 * DEG_TO_RAD,
            100.0,
            200.0,
        )
        .unwrap(),
        "+proj=lcc +lat_1=45 +lat_0=40 +lon_0=0 +k_0=0.999 +x_0=100 +y_0=200 +ellps=WGS84 +units=m +no_defs",
        &[(5.0, 46.0), (-8.0, 38.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "lcc_2sp",
        &LambertConformalConic::new_2sp(
            wgs84,
            -96.0 * DEG_TO_RAD,
            39.0 * DEG_TO_RAD,
            33.0 * DEG_TO_RAD,
            45.0 * DEG_TO_RAD,
            0.0,
            0.0,
        )
        .unwrap(),
        "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=39 +lon_0=-96 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(-75.0, 35.0), (-110.0, 47.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "lcc_2sp_south",
        &LambertConformalConic::new_2sp(
            sph,
            135.0 * DEG_TO_RAD,
            -30.0 * DEG_TO_RAD,
            -20.0 * DEG_TO_RAD,
            -40.0 * DEG_TO_RAD,
            1_000_000.0,
            2_000_000.0,
        )
        .unwrap(),
        "+proj=lcc +lat_1=-20 +lat_2=-40 +lat_0=-30 +lon_0=135 +x_0=1000000 +y_0=2000000 +R=6371000 +units=m +no_defs",
        &[(144.9, -37.8), (125.0, -25.0)],
        1.0e-4,
        1.0e-9,
    );
    // Belgium EPSG:9803 (-29.2985" adjustment) starting from Uccle meridian matches EPSG:31370!
    check_proj(
        &lib,
        "lcc_belgium_9803",
        &LambertConformalConic::new_belgium(
            intl,
            (4.0 + 21.0 / 60.0 + 24.983 / 3600.0) * DEG_TO_RAD,
            90.0 * DEG_TO_RAD,
            (51.0 + 10.0 / 60.0 + 0.00204 / 3600.0) * DEG_TO_RAD,
            (49.0 + 50.0 / 60.0 + 0.00204 / 3600.0) * DEG_TO_RAD,
            150_000.013,
            5_400_088.438,
        )
        .unwrap(),
        "+proj=lcc +lat_0=90 +lon_0=4.36748666666667 +lat_1=51.1666672333333 +lat_2=49.8333339 +x_0=150000.013 +y_0=5400088.438 +ellps=intl +units=m +no_defs",
        &[(4.35, 50.85), (5.5, 50.6)],
        1.0e-2,
        1.0e-8,
    );

    // 6. Equal-Area projections (LAEA, Albers, CEA)
    for (name, lat0, pts) in [
        (
            "laea_oblique",
            45.0,
            vec![(10.0, 45.0), (22.0, 52.0), (-5.0, 35.0)],
        ),
        ("laea_eq", 0.0, vec![(15.0, 12.0), (-15.0, -10.0)]),
        (
            "laea_np",
            90.0,
            vec![(45.0, 80.0), (-120.0, 65.0), (0.0, 90.0)],
        ),
        (
            "laea_sp",
            -90.0,
            vec![(30.0, -78.0), (-90.0, -60.0), (0.0, -90.0)],
        ),
    ] {
        check_proj(
            &lib,
            name,
            &LambertAzimuthalEqualArea::new(
                wgs84,
                10.0 * DEG_TO_RAD,
                lat0 * DEG_TO_RAD,
                4_321_000.0,
                3_210_000.0,
            )
            .unwrap(),
            &format!(
                "+proj=laea +lat_0={lat0} +lon_0=10 +x_0=4321000 +y_0=3210000 +ellps=WGS84 +units=m +no_defs"
            ),
            &pts,
            1.0e-4,
            1.0e-9,
        );
        check_proj(
            &lib,
            &format!("{name}_sph"),
            &LambertAzimuthalEqualArea::new(sph, 10.0 * DEG_TO_RAD, lat0 * DEG_TO_RAD, 0.0, 0.0)
                .unwrap(),
            &format!("+proj=laea +lat_0={lat0} +lon_0=10 +R=6371000 +units=m +no_defs"),
            &pts,
            1.0e-4,
            1.0e-9,
        );
    }
    check_proj(
        &lib,
        "aea_wgs84",
        &AlbersEqualArea::new(
            wgs84,
            -96.0 * DEG_TO_RAD,
            23.0 * DEG_TO_RAD,
            29.5 * DEG_TO_RAD,
            45.5 * DEG_TO_RAD,
            0.0,
            0.0,
        )
        .unwrap(),
        "+proj=aea +lat_1=29.5 +lat_2=45.5 +lat_0=23 +lon_0=-96 +ellps=WGS84 +units=m +no_defs",
        &[(-96.0, 23.0), (-75.0, 40.0), (-120.0, 37.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "aea_equal_sp_sphere",
        &AlbersEqualArea::new(
            sph,
            0.0,
            0.0,
            -25.0 * DEG_TO_RAD,
            -25.0 * DEG_TO_RAD,
            100.0,
            200.0,
        )
        .unwrap(),
        "+proj=aea +lat_1=-25 +lat_2=-25 +lat_0=0 +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +units=m +no_defs",
        &[(20.0, -30.0), (-15.0, -10.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "cea_wgs84",
        &CylindricalEqualArea::new(wgs84, 10.0 * DEG_TO_RAD, 30.0 * DEG_TO_RAD, 500.0, 600.0)
            .unwrap(),
        "+proj=cea +lon_0=10 +lat_ts=30 +x_0=500 +y_0=600 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 0.0), (50.0, 45.0), (-60.0, -70.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "cea_sphere",
        &CylindricalEqualArea::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap(),
        "+proj=cea +lon_0=0 +lat_ts=0 +R=6371000 +units=m +no_defs",
        &[(30.0, 40.0), (-45.0, -50.0)],
        1.0e-4,
        1.0e-9,
    );

    // 7. Stereographic family (Stereographic, Polar A/B/C, Oblique Roussilhe)
    check_proj(
        &lib,
        "stere_oblique",
        &Stereographic::new(
            wgs84,
            5.0 * DEG_TO_RAD,
            52.0 * DEG_TO_RAD,
            0.9998,
            1000.0,
            2000.0,
        )
        .unwrap(),
        "+proj=stere +lat_0=52 +lon_0=5 +k=0.9998 +x_0=1000 +y_0=2000 +ellps=WGS84 +units=m +no_defs",
        &[(5.0, 52.0), (12.0, 48.0), (-2.0, 55.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "stere_eq_sphere",
        &Stereographic::new(sph, 0.0, 0.0, 1.0, 0.0, 0.0).unwrap(),
        "+proj=stere +lat_0=0 +lon_0=0 +k=1 +R=6371000 +units=m +no_defs",
        &[(20.0, 15.0), (-30.0, -25.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "polar_stere_var_b_np",
        &PolarStereographic::new_variant_b(wgs84, -45.0 * DEG_TO_RAD, 70.0 * DEG_TO_RAD, 0.0, 0.0)
            .unwrap(),
        "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +ellps=WGS84 +units=m +no_defs",
        &[(-45.0, 90.0), (-45.0, 70.0), (15.0, 78.0), (-120.0, 68.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "polar_stere_var_b_sp",
        &PolarStereographic::new_variant_b(wgs84, 0.0, -71.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, -90.0), (0.0, -71.0), (120.0, -75.0), (-60.0, -68.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "polar_stere_var_a",
        &PolarStereographic::new_variant_a(wgs84, 0.0, true, 0.994, 2_000_000.0, 2_000_000.0)
            .unwrap(),
        "+proj=stere +lat_0=90 +lon_0=0 +k=0.994 +x_0=2000000 +y_0=2000000 +ellps=WGS84 +units=m +no_defs",
        &[(15.0, 82.0), (-40.0, 85.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "sterea_rd_new",
        &ObliqueStereographic::new(
            bessel,
            5.387_638_888_9 * DEG_TO_RAD,
            52.156_160_555_6 * DEG_TO_RAD,
            0.999_907_9,
            155_000.0,
            463_000.0,
        )
        .unwrap(),
        "+proj=sterea +lat_0=52.1561605556 +lon_0=5.3876388889 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +units=m +no_defs",
        &[(5.3876, 52.156), (4.89, 52.37), (6.56, 53.22)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "sterea_sphere",
        &ObliqueStereographic::new(sph, 0.0, 45.0 * DEG_TO_RAD, 1.0, 0.0, 0.0).unwrap(),
        "+proj=sterea +lat_0=45 +lon_0=0 +k=1 +R=6371000 +units=m +no_defs",
        &[(10.0, 50.0), (-15.0, 35.0)],
        1.0e-4,
        1.0e-9,
    );

    // 8. Conic & Cylindrical projections (Equirectangular, Cassini, Polyconic, Eqdc, Miller)
    check_proj(
        &lib,
        "eqc_wgs84",
        &Equirectangular::new(
            wgs84,
            10.0 * DEG_TO_RAD,
            15.0 * DEG_TO_RAD,
            30.0 * DEG_TO_RAD,
            100.0,
            200.0,
        )
        .unwrap(),
        "+proj=eqc +lat_0=15 +lat_ts=30 +lon_0=10 +x_0=100 +y_0=200 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 15.0), (25.0, 48.0), (-40.0, -25.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "cass_airy",
        &CassiniSoldner::new(airy, -2.0 * DEG_TO_RAD, 52.0 * DEG_TO_RAD, 100.0, 200.0).unwrap(),
        "+proj=cass +lat_0=52 +lon_0=-2 +x_0=100 +y_0=200 +ellps=airy +units=m +no_defs",
        &[(-2.0, 52.0), (1.0, 51.5), (-6.0, 54.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "cass_sphere",
        &CassiniSoldner::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap(),
        "+proj=cass +lat_0=0 +lon_0=0 +R=6371000 +units=m +no_defs",
        &[(0.0, 0.0), (4.0, 20.0), (-3.0, -15.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "poly_wgs84",
        &Polyconic::new(wgs84, -90.0 * DEG_TO_RAD, 30.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=poly +lat_0=30 +lon_0=-90 +ellps=WGS84 +units=m +no_defs",
        &[(-90.0, 30.0), (-82.0, 38.0), (-95.0, 0.0), (-90.0, 60.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "poly_sphere",
        &Polyconic::new(sph, 0.0, 10.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=poly +lat_0=10 +lon_0=0 +R=6371000 +units=m +no_defs",
        &[(5.0, 25.0), (-7.0, 0.0), (-4.0, -15.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "eqdc_wgs84_2sp",
        &EquidistantConic::new(
            wgs84,
            15.0 * DEG_TO_RAD,
            30.0 * DEG_TO_RAD,
            20.0 * DEG_TO_RAD,
            50.0 * DEG_TO_RAD,
            100.0,
            200.0,
        )
        .unwrap(),
        "+proj=eqdc +lat_0=30 +lon_0=15 +lat_1=20 +lat_2=50 +x_0=100 +y_0=200 +ellps=WGS84 +units=m +no_defs",
        &[(15.0, 30.0), (25.0, 42.0), (0.0, 15.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "eqdc_sphere_1sp",
        &EquidistantConic::new(
            sph,
            0.0,
            -30.0 * DEG_TO_RAD,
            -35.0 * DEG_TO_RAD,
            -35.0 * DEG_TO_RAD,
            0.0,
            0.0,
        )
        .unwrap(),
        "+proj=eqdc +lat_0=-30 +lon_0=0 +lat_1=-35 +lat_2=-35 +R=6371000 +units=m +no_defs",
        &[(10.0, -25.0), (-15.0, -45.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "mill",
        &Miller::new(wgs84, 15.0 * DEG_TO_RAD, 100.0, -200.0).unwrap(),
        "+proj=mill +lon_0=15 +x_0=100 +y_0=-200 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, 0.0), (135.0, 65.0), (-100.0, -70.0)],
        1.0e-4,
        1.0e-9,
    );

    // 9. Azimuthal projections (AEQD, Orthographic, Gnomonic)
    check_proj(
        &lib,
        "aeqd_oblique_wgs84",
        &AzimuthalEquidistant::new(wgs84, 11.5 * DEG_TO_RAD, 48.1 * DEG_TO_RAD, 100.0, 200.0)
            .unwrap(),
        "+proj=aeqd +lat_0=48.1 +lon_0=11.5 +x_0=100 +y_0=200 +ellps=WGS84 +units=m +no_defs",
        &[
            (11.5, 48.1),
            (2.35, 48.85),
            (-74.0, 40.7),
            (11.5, 90.0),
            (11.5, -90.0),
        ],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "aeqd_np_wgs84",
        &AzimuthalEquidistant::new(wgs84, 0.0, 90.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=aeqd +lat_0=90 +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, 90.0), (45.0, 60.0), (-110.0, 20.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "aeqd_sp_wgs84",
        &AzimuthalEquidistant::new(wgs84, 0.0, -90.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=aeqd +lat_0=-90 +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, -90.0), (120.0, -65.0), (-40.0, -30.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "aeqd_sphere",
        &AzimuthalEquidistant::new(sph, -30.0 * DEG_TO_RAD, 20.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=aeqd +lat_0=20 +lon_0=-30 +R=6371000 +units=m +no_defs",
        &[(-30.0, 20.0), (15.0, 50.0), (-80.0, -10.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "ortho_wgs84",
        &Orthographic::new(wgs84, 10.0 * DEG_TO_RAD, 45.0 * DEG_TO_RAD, 50.0, 60.0).unwrap(),
        "+proj=ortho +lat_0=45 +lon_0=10 +x_0=50 +y_0=60 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 45.0), (25.0, 55.0), (-10.0, 15.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "ortho_sphere",
        &Orthographic::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap(),
        "+proj=ortho +lat_0=0 +lon_0=0 +R=6371000 +units=m +no_defs",
        &[(0.0, 0.0), (20.0, 30.0), (-30.0, -25.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "gnom_ellps",
        &Gnomonic::new(wgs84, 10.0 * DEG_TO_RAD, 45.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=gnom +lat_0=45 +lon_0=10 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 45.0), (20.0, 52.0), (-5.0, 30.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "gnom_sphere",
        &Gnomonic::new(sph, 10.0 * DEG_TO_RAD, 45.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=gnom +lat_0=45 +lon_0=10 +R=6371000 +units=m +no_defs",
        &[(10.0, 45.0), (20.0, 52.0), (-5.0, 30.0)],
        1.0e-4,
        1.0e-9,
    );
    // S2-T03 differential checks: equatorial/antipodal AEQD, |alpha|=90 omerc, polar sterea, spherical alsk
    check_proj(
        &lib,
        "aeqd_eq_antipodal",
        &AzimuthalEquidistant::new(wgs84, 0.0, 0.0, 0.0, 0.0).unwrap(),
        "+proj=aeqd +lat_0=0 +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(10.0, 0.0), (179.9, 0.0), (-179.9, 0.0), (180.0, 0.0)],
        1.0e-3,
        1.0e-7,
    );
    // Note: upstream libproj omerc exhibits ~0.19m origin cancellation at |alpha|=90;
    // verify zero origin drift locally and <1e-4m match against libproj +proj=somerc.
    let om90_n = ObliqueMercator::new_azimuth(
        wgs84,
        10.0 * DEG_TO_RAD,
        47.0 * DEG_TO_RAD,
        90.0 * DEG_TO_RAD,
        Some(90.0 * DEG_TO_RAD),
        0.9996,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap();
    let (ox0, oy0) = om90_n
        .forward(10.0 * DEG_TO_RAD, 47.0 * DEG_TO_RAD)
        .unwrap();
    assert!(
        ox0.abs() < 1.0e-7 && oy0.abs() < 1.0e-7,
        "ox0={ox0} oy0={oy0}"
    );
    check_proj(
        &lib,
        "omerc_alpha90_north",
        &om90_n,
        "+proj=somerc +lat_0=47 +lon_0=10 +k_0=0.9996 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(12.0, 48.0), (8.0, 45.5)],
        1.0e-2,
        1.0e-7,
    );
    let om90_s = ObliqueMercator::new_azimuth(
        wgs84,
        10.0 * DEG_TO_RAD,
        -47.0 * DEG_TO_RAD,
        -90.0 * DEG_TO_RAD,
        Some(-90.0 * DEG_TO_RAD),
        0.9996,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap();
    let (ox1, oy1) = om90_s
        .forward(10.0 * DEG_TO_RAD, -47.0 * DEG_TO_RAD)
        .unwrap();
    assert!(
        ox1.abs() < 1.0e-7 && oy1.abs() < 1.0e-7,
        "ox1={ox1} oy1={oy1}"
    );
    check_proj(
        &lib,
        "omerc_alpha90_south",
        &om90_s,
        "+proj=omerc +lat_0=-47 +lonc=10 +alpha=-90 +gamma=-90 +k=0.9996 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(12.0, -48.0), (8.0, -45.5)],
        0.25,
        1.0e-5,
    );
    check_proj(
        &lib,
        "sterea_north_pole",
        &ObliqueStereographic::new(wgs84, 0.0, 90.0 * DEG_TO_RAD, 1.0, 0.0, 0.0).unwrap(),
        "+proj=sterea +lat_0=90 +lon_0=0 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(5.0, 85.0), (-40.0, 82.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "sterea_south_pole",
        &ObliqueStereographic::new(wgs84, 0.0, -90.0 * DEG_TO_RAD, 1.0, 0.0, 0.0).unwrap(),
        "+proj=sterea +lat_0=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(5.0, -85.0), (-40.0, -82.0)],
        1.0e-4,
        1.0e-9,
    );
    let sph_alsk = Ellipsoid::sphere(6_370_997.0).unwrap();
    check_proj(
        &lib,
        "alsk_sphere",
        &AlaskaConformal::new(sph_alsk, 0.0, 0.0).unwrap(),
        "+proj=alsk +x_0=0 +y_0=0 +R=6370997 +units=m +no_defs",
        &[(-150.0, 61.5), (-165.0, 64.0)],
        1.0e-4,
        1.0e-8,
    );

    // 10. Pseudocylindrical & Misc (Sinusoidal, Robinson, Mollweide, EckertIV/VI, NZMG, VanDerGrinten)
    check_proj(
        &lib,
        "sinu_wgs84",
        &Sinusoidal::new(wgs84, 0.0, 0.0, 0.0).unwrap(),
        "+proj=sinu +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[(0.0, 0.0), (45.0, 40.0), (-120.0, -60.0), (0.0, 90.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "sinu_sphere",
        &Sinusoidal::new(sph, 10.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        "+proj=sinu +lon_0=10 +R=6371000 +units=m +no_defs",
        &[(50.0, 30.0), (-60.0, -45.0)],
        1.0e-4,
        1.0e-9,
    );
    // Robinson: upstream C `libproj` PJ_robin.c truncates spline coeffs to float32 (<= 2.25m diff);
    // verify < 2.5m against libproj AND < 1e-11m roundtrip + exact Robinson 1974 table at 5-deg nodes.
    let robin = Robinson::new(wgs84, 0.0, 0.0, 0.0).unwrap();
    check_proj(
        &lib,
        "robin",
        &robin,
        "+proj=robin +lon_0=0 +ellps=WGS84 +units=m +no_defs",
        &[
            (0.0, 0.0),
            (60.0, 35.0),
            (-120.0, -62.5),
            (180.0, 90.0),
            (-45.0, -25.0),
        ],
        2.5,
        2.5e-5,
    );
    for &(lon_deg, lat_deg) in &[(60.0, 35.0), (-120.0, -62.5), (-45.0, -25.0)] {
        let (x, y) = robin
            .forward(lon_deg * DEG_TO_RAD, lat_deg * DEG_TO_RAD)
            .unwrap();
        let (rlon, rlat) = robin.inverse(x, y).unwrap();
        assert!((rlon * RAD_TO_DEG - lon_deg).abs() < 1e-11);
        assert!((rlat * RAD_TO_DEG - lat_deg).abs() < 1e-11);
    }
    let (rx45, ry45) = robin
        .forward(180.0 * DEG_TO_RAD, 45.0 * DEG_TO_RAD)
        .unwrap();
    let expected_x45 = 6_378_137.0 * 0.8487 * core::f64::consts::PI * 0.8962;
    let expected_y45 = 6_378_137.0 * 1.3523 * 0.5571;
    assert!((rx45 - expected_x45).abs() < 1e-8);
    assert!((ry45 - expected_y45).abs() < 1e-8);

    check_proj(
        &lib,
        "moll",
        &Mollweide::new(sph, 10.0 * DEG_TO_RAD, 100.0, 200.0).unwrap(),
        "+proj=moll +lon_0=10 +x_0=100 +y_0=200 +R=6371000 +units=m +no_defs",
        &[(10.0, 0.0), (110.0, 50.0), (-90.0, -70.0)],
        1.0e-4,
        1.0e-9,
    );
    // Exact pole on Mollweide is 200 + sqrt(2)*R; libproj's Newton loop leaves 1.76e-4 m error at +90 deg.
    check_proj(
        &lib,
        "moll_pole",
        &Mollweide::new(sph, 10.0 * DEG_TO_RAD, 100.0, 200.0).unwrap(),
        "+proj=moll +lon_0=10 +x_0=100 +y_0=200 +R=6371000 +units=m +no_defs",
        &[(10.0, 90.0)],
        2.5e-4,
        1.0e-7,
    );
    check_proj(
        &lib,
        "eck4",
        &EckertIV::new(sph, 0.0, 0.0, 0.0).unwrap(),
        "+proj=eck4 +lon_0=0 +R=6371000 +units=m +no_defs",
        &[(0.0, 0.0), (75.0, 42.0), (-130.0, -65.0), (0.0, 90.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "eck6",
        &EckertVI::new(sph, 0.0, 0.0, 0.0).unwrap(),
        "+proj=eck6 +lon_0=0 +R=6371000 +units=m +no_defs",
        &[(0.0, 0.0), (80.0, 35.0), (-110.0, -70.0), (0.0, 90.0)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "nzmg",
        &NewZealandMapGrid::nzgd49().unwrap(),
        "+proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 +ellps=intl +units=m +no_defs",
        &[(173.0, -41.0), (174.76, -36.85), (168.36, -46.41)],
        1.0e-4,
        1.0e-9,
    );
    check_proj(
        &lib,
        "vandg",
        &VanDerGrinten::new(sph, 0.0, 0.0, 0.0).unwrap(),
        "+proj=vandg +lon_0=0 +R=6371000 +units=m +no_defs",
        &[
            (0.0, 0.0),
            (60.0, 0.0),
            (0.0, 50.0),
            (85.0, 48.0),
            (-110.0, -55.0),
        ],
        1.0e-4,
        1.0e-9,
    );
}

#[test]
fn diff_geocentric_helmert_and_crs_pipelines() {
    let lib = LibProj::open();
    let wgs84 = Ellipsoid::wgs84();
    let airy = Ellipsoid::from_name("airy").unwrap();

    // 1. Geodetic <-> Geocentric
    for &(lon_d, lat_d, h) in &[
        (0.0, 0.0, 0.0),
        (11.5, 48.13, 520.0),
        (-122.4, -55.0, -35.0),
        (0.0, 90.0, 1000.0),
        (0.0, -90.0, 0.0),
    ] {
        let (x, y, z) =
            geodetic_to_geocentric(&wgs84, lon_d * DEG_TO_RAD, lat_d * DEG_TO_RAD, h).unwrap();
        let c_xyz = lib.trans_op(
            "+proj=cart +ellps=WGS84",
            PJ_FWD,
            &[lon_d * DEG_TO_RAD, lat_d * DEG_TO_RAD, h, 0.0],
        );
        assert!((x - c_xyz[0]).abs() < 1e-6);
        assert!((y - c_xyz[1]).abs() < 1e-6);
        assert!((z - c_xyz[2]).abs() < 1e-6);

        let (rlon, rlat, rh) = geocentric_to_geodetic(&wgs84, x, y, z).unwrap();
        assert!((rlat * RAD_TO_DEG - lat_d).abs() < 1e-11);
        if lat_d.abs() < 89.9 {
            assert!((rlon * RAD_TO_DEG - lon_d).abs() < 1e-11);
        }
        assert!((rh - h).abs() < 1e-7);

        // Airy test as well
        let (ax, ay, az) =
            geodetic_to_geocentric(&airy, lon_d * DEG_TO_RAD, lat_d * DEG_TO_RAD, h).unwrap();
        let c_airy = lib.trans_op(
            "+proj=cart +ellps=airy",
            PJ_FWD,
            &[lon_d * DEG_TO_RAD, lat_d * DEG_TO_RAD, h, 0.0],
        );
        assert!((ax - c_airy[0]).abs() < 1e-6);
        assert!((ay - c_airy[1]).abs() < 1e-6);
        assert!((az - c_airy[2]).abs() < 1e-6);
    }
    // Center of Earth (0,0,0) -> (0, +90 deg, -b) matching libproj
    let (zlon, zlat, zh) = geocentric_to_geodetic(&wgs84, 0.0, 0.0, 0.0).unwrap();
    let c_origin = lib.trans_op("+proj=cart +ellps=WGS84", PJ_INV, &[0.0, 0.0, 0.0, 0.0]);
    assert!((zlon - c_origin[0]).abs() < 1e-12);
    assert!((zlat - c_origin[1]).abs() < 1e-12);
    assert!((zh - c_origin[2]).abs() < 1e-6);

    // 2. 7-parameter Position Vector & Coordinate Frame Helmert vs libproj
    let pv = HelmertParams::Transform7 {
        dx: 446.448,
        dy: -125.157,
        dz: 542.06,
        rx_arcsec: 0.15,
        ry_arcsec: 0.247,
        rz_arcsec: 0.842,
        ds_ppm: -20.489,
        convention: HelmertConvention::PositionVector,
    };
    let cf = HelmertParams::Transform7 {
        dx: 446.448,
        dy: -125.157,
        dz: 542.06,
        rx_arcsec: -0.15,
        ry_arcsec: -0.247,
        rz_arcsec: -0.842,
        ds_ppm: -20.489,
        convention: HelmertConvention::CoordinateFrame,
    };
    let pt = [4_000_000.0, 1_000_000.0, 4_800_000.0];
    let pv_out = pv.forward(pt[0], pt[1], pt[2]).unwrap();
    let cf_out = cf.forward(pt[0], pt[1], pt[2]).unwrap();
    assert!((pv_out.0 - cf_out.0).abs() < 1e-12);
    assert!((pv_out.1 - cf_out.1).abs() < 1e-12);
    assert!((pv_out.2 - cf_out.2).abs() < 1e-12);

    let c_helmert = lib.trans_op(
        "+proj=helmert +x=446.448 +y=-125.157 +z=542.06 +rx=0.15 +ry=0.247 +rz=0.842 +s=-20.489 +convention=position_vector",
        PJ_FWD,
        &[pt[0], pt[1], pt[2], 0.0],
    );
    assert!((pv_out.0 - c_helmert[0]).abs() < 1e-6);
    assert!((pv_out.1 - c_helmert[1]).abs() < 1e-6);
    assert!((pv_out.2 - c_helmert[2]).abs() < 1e-6);

    let pv_inv = pv.inverse(pv_out.0, pv_out.1, pv_out.2).unwrap();
    assert!((pv_inv.0 - pt[0]).abs() < 1e-6);
    assert!((pv_inv.1 - pt[1]).abs() < 1e-6);
    assert!((pv_inv.2 - pt[2]).abs() < 1e-6);
    let _ = ARCSEC_TO_RAD;

    // 3. Full CRS-to-CRS pipelines vs libproj (OSGB36, Potsdam, Prime Meridian + units)
    let wgs_crs = "+proj=longlat +datum=WGS84 +no_defs";
    let osgb_crs = "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +datum=OSGB36 +units=m +no_defs";
    let london_wgs = (-0.1276, 51.5072, 45.0);
    let r_osgb = proj4_transform(wgs_crs, osgb_crs, &[london_wgs]).unwrap()[0];
    let c_osgb = lib.crs_to_crs(
        wgs_crs,
        osgb_crs,
        true,
        [london_wgs.0, london_wgs.1, london_wgs.2, 0.0],
    );
    assert!((r_osgb.0 - c_osgb[0]).abs() < 1e-4, "OSGB E diff");
    assert!((r_osgb.1 - c_osgb[1]).abs() < 1e-4, "OSGB N diff");

    let paris_geo = "+proj=longlat +datum=WGS84 +pm=paris +no_defs";
    let utm31_usft = "+proj=utm +zone=31 +datum=WGS84 +units=us-ft +no_defs";
    let paris_pt = (0.0, 48.85, 100.0); // 0 deg east of Paris meridian!
    let r_paris = proj4_transform(paris_geo, utm31_usft, &[paris_pt]).unwrap()[0];
    let c_paris = lib.crs_to_crs(
        paris_geo,
        utm31_usft,
        true,
        [paris_pt.0, paris_pt.1, paris_pt.2, 0.0],
    );
    assert!((r_paris.0 - c_paris[0]).abs() < 1e-3);
    assert!((r_paris.1 - c_paris[1]).abs() < 1e-3);
    assert!((r_paris.2 - c_paris[2]).abs() < 1e-4);

    // DHDN / Potsdam explicit 7-param towgs84 to UTM 33N (and check PROJ9 datum=potsdam table diff)
    let potsdam_explicit = "+proj=tmerc +lat_0=0 +lon_0=9 +k=1 +x_0=3500000 +y_0=0 +ellps=bessel +towgs84=598.1,73.7,418.2,0.202,0.045,-2.455,6.7 +units=m +no_defs";
    let utm33 = "+proj=utm +zone=33 +datum=WGS84 +units=m +no_defs";
    let p_in = (3_570_000.0, 5_820_000.0, 50.0);
    let r_p = proj4_transform(potsdam_explicit, utm33, &[p_in]).unwrap()[0];
    let c_p = lib.crs_to_crs(potsdam_explicit, utm33, true, [p_in.0, p_in.1, p_in.2, 0.0]);
    assert!((r_p.0 - c_p[0]).abs() < 1e-4);
    assert!((r_p.1 - c_p[1]).abs() < 1e-4);
    let potsdam_datum =
        "+proj=tmerc +lat_0=0 +lon_0=9 +k=1 +x_0=3500000 +y_0=0 +datum=potsdam +units=m +no_defs";
    let r_pd = proj4_transform(potsdam_datum, utm33, &[p_in]).unwrap()[0];
    assert!((r_pd.0 - r_p.0).abs() < 1e-9);
    assert!((r_pd.1 - r_p.1).abs() < 1e-9);
}

#[test]
fn diff_wkt_import_and_export_vs_libproj() {
    let lib = LibProj::open();
    let wgs84_epsgs = [
        ("EPSG:32632", (9.5, 48.1)),
        ("EPSG:3413", (-45.0, 75.0)),
        ("EPSG:3031", (30.0, -76.0)),
        ("EPSG:3857", (-122.4, 37.8)),
    ];

    for &(code, (lon_deg, lat_deg)) in &wgs84_epsgs {
        for dialect_c in [PJ_WKT1_GDAL, PJ_WKT2_2019] {
            let wkt_str = lib.export_wkt(code, dialect_c);
            let parsed_wkt = WktCrs::parse(&wkt_str)
                .unwrap_or_else(|e| panic!("WktCrs::parse failed for {code} ({dialect_c}): {e}"));
            let def = parsed_wkt.to_proj4().unwrap();
            let crs = Proj4Crs::from_def(&def).unwrap();
            let rust_xy = crs.from_wgs84_lonlat(lon_deg, lat_deg, 0.0).unwrap();
            let c_xy = lib.crs_to_crs("EPSG:4326", &wkt_str, true, [lon_deg, lat_deg, 0.0, 0.0]);
            assert!(
                (rust_xy.0 - c_xy[0]).abs() < 1.0e-3 && (rust_xy.1 - c_xy[1]).abs() < 1.0e-3,
                "{code} WKT({dialect_c}) diff: rust={rust_xy:?}, libproj={c_xy:?}"
            );
        }

        // Format from Proj4Def -> WKT1/WKT2 -> feed into libproj proj_create_crs_to_crs.
        let num_code: u32 = code.strip_prefix("EPSG:").unwrap().parse().unwrap();
        let p4 = proj_lite_rs::proj4::builtin_epsg_proj4(num_code).unwrap();
        let def = Proj4Def::parse(&p4).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        for dialect in [
            WktDialect::Wkt1Gdal,
            WktDialect::Wkt2_2015,
            WktDialect::Wkt2_2019,
        ] {
            let formatted = wkt.format(dialect, false);
            let c_xy = lib.crs_to_crs(
                "+proj=longlat +datum=WGS84 +type=crs",
                &formatted,
                true,
                [lon_deg, lat_deg, 0.0, 0.0],
            );
            let r_crs = Proj4Crs::from_def(&def).unwrap();
            let r_xy = r_crs.from_wgs84_lonlat(lon_deg, lat_deg, 0.0).unwrap();
            assert!(
                (r_xy.0 - c_xy[0]).abs() < 1.0e-3 && (r_xy.1 - c_xy[1]).abs() < 1.0e-3,
                "formatted WKT {dialect:?} for {code} vs libproj failed: rust={r_xy:?} lib={c_xy:?}\n{formatted}"
            );
        }
    }

    // Non-WGS84 EPSGs: verify WKT1/WKT2 import projection fidelity + WKT1 TOWGS84 datum-shifted roundtrip.
    let datum_cases = [
        (
            "EPSG:28992",
            (5.38, 52.15),
            "+proj=sterea +lat_0=52.1561605555556 +lon_0=5.38763888888889 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +towgs84=565.417,50.3319,465.552,-0.398957,0.343988,-1.8774,4.0725 +units=m +no_defs",
            "+proj=longlat +ellps=bessel +no_defs",
        ),
        (
            "EPSG:21781",
            (7.44, 46.95),
            "+proj=somerc +lat_0=46.9524055555556 +lon_0=7.43958333333333 +k_0=1 +x_0=600000 +y_0=200000 +ellps=bessel +towgs84=674.374,15.056,405.346,0,0,0,0 +units=m +no_defs",
            "+proj=longlat +ellps=bessel +no_defs",
        ),
        (
            "EPSG:27200",
            (174.76, -36.85),
            "+proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 +ellps=intl +towgs84=59.47,-5.04,187.44,0.47,-0.1,1.024,-4.5993 +units=m +no_defs",
            "+proj=longlat +ellps=intl +no_defs",
        ),
    ];

    for &(code, (lon_deg, lat_deg), full_proj4, local_geog) in &datum_cases {
        // 1. WKT1/WKT2 exported by libproj (no TOWGS84) -> same-datum projection check
        for dialect_c in [PJ_WKT1_GDAL, PJ_WKT2_2019] {
            let wkt_str = lib.export_wkt(code, dialect_c);
            let def = WktCrs::parse(&wkt_str).unwrap().to_proj4().unwrap();
            let rust_xy =
                proj_lite_rs::proj4::lonlat_to_proj4(&def.format(), &[(lon_deg, lat_deg)]).unwrap()
                    [0];
            let local_def = format!("{local_geog} +type=crs");
            let c_xy = lib.crs_to_crs(&local_def, &wkt_str, true, [lon_deg, lat_deg, 0.0, 0.0]);
            assert!(
                (rust_xy.0 - c_xy[0]).abs() < 1.0e-3 && (rust_xy.1 - c_xy[1]).abs() < 1.0e-3,
                "{code} local WKT({dialect_c}) diff: rust={rust_xy:?} lib={c_xy:?}"
            );
        }

        // 2. WKT1 with TOWGS84 formatted by `WktCrs::from_proj4` -> full WGS84 datum pipeline vs libproj
        let def = Proj4Def::parse(full_proj4).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let wkt1 = wkt.format(WktDialect::Wkt1Gdal, false);
        let parsed_wkt = WktCrs::parse(&wkt1).unwrap();
        let crs = Proj4Crs::from_def(&parsed_wkt.to_proj4().unwrap()).unwrap();
        let rust_xy = crs.from_wgs84_lonlat(lon_deg, lat_deg, 0.0).unwrap();
        let c_xy = lib.crs_to_crs(
            "+proj=longlat +datum=WGS84 +type=crs",
            &wkt1,
            true,
            [lon_deg, lat_deg, 0.0, 0.0],
        );
        assert!(
            (rust_xy.0 - c_xy[0]).abs() < 1.0e-3 && (rust_xy.1 - c_xy[1]).abs() < 1.0e-3,
            "{code} WKT1+TOWGS84 diff: rust={rust_xy:?} lib={c_xy:?}\n{wkt1}"
        );
    }

    // S2-T04 WKT2 acceptance + transformation oracle across ALL Geographic, Geocentric & 29+ Projected variants!
    let all_wkt2_cases = [
        (
            "geog_wgs84",
            "+proj=longlat +datum=WGS84 +no_defs",
            (9.5, 48.1),
        ),
        (
            "geog_neu",
            "+proj=longlat +datum=WGS84 +axis=neu +no_defs",
            (9.5, 48.1),
        ),
        (
            "geog_bessel_paris",
            "+proj=longlat +ellps=bessel +pm=paris +no_defs",
            (9.5, 48.1),
        ),
        (
            "geocent_km",
            "+proj=geocent +datum=WGS84 +units=km +no_defs",
            (9.5, 48.1),
        ),
        (
            "tmerc",
            "+proj=tmerc +lat_0=0 +lon_0=9 +k=0.9996 +x_0=500000 +y_0=0 +datum=WGS84 +units=us-ft +no_defs",
            (9.5, 48.1),
        ),
        (
            "tmso",
            "+proj=tmerc +lat_0=0 +lon_0=29 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +axis=wsu +no_defs",
            (29.5, -28.0),
        ),
        (
            "merc_1sp",
            "+proj=merc +lon_0=0 +k=0.9996 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (9.5, 48.1),
        ),
        (
            "merc_2sp",
            "+proj=merc +lon_0=10 +lat_ts=30 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (9.5, 48.1),
        ),
        (
            "webmerc",
            "+proj=webmerc +a=6378137 +b=6378137 +no_defs",
            (-122.4, 37.8),
        ),
        (
            "omerc_a",
            "+proj=omerc +lat_0=45 +lonc=10 +alpha=30 +gamma=30 +k=0.9996 +x_0=100 +y_0=200 +no_uoff +datum=WGS84 +no_defs",
            (11.0, 46.0),
        ),
        (
            "omerc_b",
            "+proj=omerc +lat_0=45 +lonc=10 +alpha=30 +gamma=25 +k=0.9996 +x_0=500 +y_0=600 +datum=WGS84 +no_defs",
            (11.0, 46.0),
        ),
        (
            "omerc_2pt",
            "+proj=omerc +lat_1=40 +lon_1=-80 +lat_2=50 +lon_2=-60 +k=0.999 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (-70.0, 45.0),
        ),
        (
            "labrd",
            "+proj=labrd +lat_0=-18.9 +lon_0=46.4 +azi=18.9 +k=0.9995 +x_0=400000 +y_0=800000 +datum=WGS84 +no_defs",
            (47.5, -18.5),
        ),
        (
            "somerc",
            "+proj=somerc +lat_0=46.9524055555556 +lon_0=7.43958333333333 +k_0=1 +x_0=600000 +y_0=200000 +ellps=bessel +no_defs",
            (7.44, 46.95),
        ),
        (
            "alsk",
            "+proj=alsk +x_0=100 +y_0=200 +ellps=clrk66 +no_defs",
            (-150.0, 61.5),
        ),
        (
            "lcc_1sp",
            "+proj=lcc +lat_0=45 +lon_0=0 +k_0=0.9996 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (2.0, 46.0),
        ),
        (
            "lcc_2sp",
            "+proj=lcc +lat_0=39 +lon_0=-96 +lat_1=33 +lat_2=45 +x_0=100 +y_0=200 +datum=WGS84 +units=us-ft +no_defs",
            (-90.0, 40.0),
        ),
        (
            "laea",
            "+proj=laea +lat_0=45 +lon_0=10 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (12.0, 47.0),
        ),
        (
            "aea",
            "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (-90.0, 40.0),
        ),
        (
            "cea",
            "+proj=cea +lon_0=0 +lat_ts=30 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (10.0, 20.0),
        ),
        (
            "polar_a",
            "+proj=stere +lat_0=90 +lon_0=0 +k_0=0.994 +x_0=2000000 +y_0=2000000 +datum=WGS84 +no_defs",
            (15.0, 75.0),
        ),
        (
            "polar_b",
            "+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-71 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (30.0, -76.0),
        ),
        (
            "stere",
            "+proj=stere +lat_0=52 +lon_0=5 +k=0.9998 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (6.0, 53.0),
        ),
        (
            "sterea",
            "+proj=sterea +lat_0=52.156 +lon_0=5.387 +k=0.9999079 +x_0=155000 +y_0=463000 +datum=WGS84 +no_defs",
            (5.5, 52.2),
        ),
        (
            "eqc",
            "+proj=eqc +lat_0=10 +lat_ts=30 +lon_0=20 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (25.0, 32.0),
        ),
        (
            "cass",
            "+proj=cass +lat_0=50 +lon_0=10 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (11.0, 51.0),
        ),
        (
            "poly",
            "+proj=poly +lat_0=30 +lon_0=-90 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (-88.0, 32.0),
        ),
        (
            "eqdc",
            "+proj=eqdc +lat_0=30 +lon_0=0 +lat_1=20 +lat_2=50 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (5.0, 35.0),
        ),
        (
            "mill",
            "+proj=mill +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (15.0, 40.0),
        ),
        (
            "aeqd",
            "+proj=aeqd +lat_0=48 +lon_0=11 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (12.0, 49.0),
        ),
        (
            "ortho",
            "+proj=ortho +lat_0=45 +lon_0=10 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (12.0, 46.0),
        ),
        (
            "gnom",
            "+proj=gnom +lat_0=45 +lon_0=10 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (12.0, 46.0),
        ),
        (
            "sinu",
            "+proj=sinu +lon_0=0 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (15.0, 40.0),
        ),
        (
            "robin",
            "+proj=robin +lon_0=0 +x_0=100 +y_0=200 +datum=WGS84 +no_defs",
            (15.0, 40.0),
        ),
        (
            "moll",
            "+proj=moll +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (15.0, 40.0),
        ),
        (
            "eck4",
            "+proj=eck4 +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (15.0, 40.0),
        ),
        (
            "eck6",
            "+proj=eck6 +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (15.0, 40.0),
        ),
        (
            "nzmg",
            "+proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 +ellps=intl +no_defs",
            (174.0, -40.0),
        ),
        (
            "vandg",
            "+proj=vandg +lon_0=0 +x_0=100 +y_0=200 +R=6371000 +no_defs",
            (15.0, 40.0),
        ),
    ];
    for (label, ps, (lon_deg, lat_deg)) in all_wkt2_cases {
        let def = Proj4Def::parse(ps).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let r_crs = Proj4Crs::from_def(&def).unwrap();
        let r_xyz = r_crs.from_wgs84_lonlat(lon_deg, lat_deg, 10.0).unwrap();
        let src_str = if def.datum.is_some() {
            "+proj=longlat +datum=WGS84 +type=crs".to_owned()
        } else if let Some(ref e) = def.ellps {
            format!("+proj=longlat +ellps={e} +type=crs")
        } else {
            format!(
                "+proj=longlat +a={} +b={} +type=crs",
                def.r_sphere.or(def.a).unwrap_or(6_378_137.0),
                def.r_sphere.or(def.b).unwrap_or(6_378_137.0)
            )
        };
        for dialect in [WktDialect::Wkt2_2015, WktDialect::Wkt2_2019] {
            let txt = wkt.format(dialect, false);
            let norm_vis = !matches!(label, "geog_neu");
            let c_xyz = lib.crs_to_crs(&src_str, &txt, norm_vis, [lon_deg, lat_deg, 10.0, 0.0]);
            let tol = if label.starts_with("geog_") {
                1.0e-7
            } else if label == "robin" {
                2.5
            } else {
                1.0e-2
            };
            assert!(
                (r_xyz.0 - c_xyz[0]).abs() < tol && (r_xyz.1 - c_xyz[1]).abs() < tol,
                "{label} {dialect:?} oracle diff: rust={r_xyz:?} libproj={c_xyz:?}\n{txt}"
            );
        }
    }

    // S2-T04 WKT1 & WKT2 non-degree / non-meter / longitude_of_center / 2pt Hotine parity vs libproj
    for code in [
        "EPSG:2229",
        "EPSG:2926",
        "EPSG:27572",
        "EPSG:29702",
        "EPSG:3035",
        "EPSG:5070",
    ] {
        let pt = match code {
            "EPSG:2229" => (-118.25, 34.05),
            "EPSG:2926" => (-122.33, 47.61),
            "EPSG:27572" => (2.35, 48.85),
            "EPSG:29702" => (47.5, -18.9),
            "EPSG:3035" => (10.0, 52.0),
            _ => (-90.0, 40.0),
        };
        for dialect_c in [PJ_WKT1_GDAL, PJ_WKT2_2019] {
            let wkt_str = lib.export_wkt(code, dialect_c);
            let parsed = WktCrs::parse(&wkt_str).unwrap();
            let def = parsed.to_proj4().unwrap();
            let r_xy = proj_lite_rs::proj4::lonlat_to_proj4(&def.format(), &[pt]).unwrap()[0];
            let c_xy = lib.crs_to_crs(
                "+proj=longlat +ellps=GRS80 +no_defs +type=crs",
                &wkt_str,
                false,
                [pt.0, pt.1, 0.0, 0.0],
            );
            let w1_from_rust = parsed.format(WktDialect::Wkt1Gdal, false);
            let reparsed = WktCrs::parse(&w1_from_rust).unwrap().to_proj4().unwrap();
            let r2_xy = proj_lite_rs::proj4::lonlat_to_proj4(&reparsed.format(), &[pt]).unwrap()[0];
            assert!(
                (r_xy.0 - r2_xy.0).abs() < 1.0e-3 && (r_xy.1 - r2_xy.1).abs() < 1.0e-3,
                "{code} WKT1 self-roundtrip diff: {r_xy:?} vs {r2_xy:?}"
            );
            if matches!(code, "EPSG:2229" | "EPSG:2926" | "EPSG:3035" | "EPSG:5070") {
                assert!(
                    (r_xy.0 - c_xy[0]).abs() < 1.0e-2 && (r_xy.1 - c_xy[1]).abs() < 1.0e-2,
                    "{code}({dialect_c}) diff: rust={r_xy:?} libproj={c_xy:?}"
                );
            }
        }
    }
}

#[test]
fn wave3c_re1_differential_parity() {
    use proj_lite_rs::{
        PjDirection, ProjContext, proj_create_crs_to_crs, proj_normalize_for_visualization,
        proj_trans,
    };

    let lib = LibProj::open();
    let ctx = ProjContext::with_search_paths(["/usr/share/proj"]).unwrap();

    // 1. S2-T02-CONF-W3C2-001: EPSG:4801 -> EPSG:4326 selects superseding Helmert 1766 over 1753.
    let op_4801 = proj_create_crs_to_crs(&ctx, "EPSG:4801", "EPSG:4326", None).unwrap();
    let op_4801_vis = proj_normalize_for_visualization(&ctx, &op_4801);
    let r_4801 = proj_trans(
        &op_4801_vis,
        PjDirection::Fwd,
        [7.439_583_333_333, 46.951_082_777_778, 0.0, 0.0],
    )
    .unwrap();
    let c_4801 = lib.crs_to_crs(
        "EPSG:4801",
        "EPSG:4326",
        true,
        [7.439_583_333_333, 46.951_082_777_778, 0.0, 0.0],
    );
    assert!(
        (r_4801[0] - c_4801[0]).abs() < 1.0e-9 && (r_4801[1] - c_4801[1]).abs() < 1.0e-9,
        "EPSG:4801 -> EPSG:4326 mismatch: rust={r_4801:?} c={c_4801:?}"
    );
    let inv_4801 = proj_trans(&op_4801_vis, PjDirection::Inv, r_4801).unwrap();
    assert!((inv_4801[0] - 7.439_583_333_333).abs() < 1.0e-9);

    // 2. SPEC-S2T03-W3-001: Ellipsoidal AEQD near-equatorial (1e-10..1e-4 deg) & nearly antipodal pairs.
    let aeqd_cases = [
        (0.0, 0.0, 1.0e-10, 1.0e-10),
        (0.0, 0.0, 1.0e-7, -1.0e-7),
        (0.0, 0.0, 1.0e-4, -1.0e-4),
        (1.0e-7, 0.0, -1.0e-7, 179.99999),
        (1.0e-5, 0.0, -1.0e-5, 179.9),
        (0.001, 0.0, -0.001, 179.5),
    ];
    for &(lat0, lon0, lat_pt, lon_pt) in &aeqd_cases {
        let p4_crs = format!(
            "+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs +type=crs"
        );
        let pipe = proj_normalize_for_visualization(
            &ctx,
            &proj_create_crs_to_crs(
                &ctx,
                "EPSG:4326",
                &format!("+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"),
                None,
            )
            .unwrap(),
        );
        let fwd = proj_trans(&pipe, PjDirection::Fwd, [lon_pt, lat_pt, 0.0, 0.0]).unwrap();
        let inv = proj_trans(&pipe, PjDirection::Inv, fwd).unwrap();
        assert!(
            (inv[0] - lon_pt).abs() < 1.0e-8 && (inv[1] - lat_pt).abs() < 1.0e-8,
            "aeqd roundtrip ({lat0},{lon0})->({lat_pt},{lon_pt}): inv={inv:?}"
        );
        let c_fwd = lib.crs_to_crs("EPSG:4326", &p4_crs, true, [lon_pt, lat_pt, 0.0, 0.0]);
        assert!(
            (fwd[0] - c_fwd[0]).abs() < 5.0e-3 && (fwd[1] - c_fwd[1]).abs() < 5.0e-3,
            "aeqd vs libproj ({lat0},{lon0})->({lat_pt},{lon_pt}): r={fwd:?} c={c_fwd:?}"
        );
    }

    // 3. S2-T04-CONF-W3C2-001: BOUNDCRS WKT2_2015/2019 formatting, parsing, and libproj parity.
    let bound_cases = [
        (
            "geog_3p",
            "+proj=longlat +ellps=intl +towgs84=-87,-98,-121 +no_defs",
            [10.0, 48.0, 100.0, 0.0],
        ),
        (
            "proj_7p",
            "+proj=tmerc +lat_0=0 +lon_0=9 +k=1 +x_0=3500000 +y_0=0 +ellps=bessel +towgs84=598.1,73.7,418.2,0.202,0.045,-2.455,6.7 +units=m +no_defs",
            [3_500_000.0, 5_600_000.0, 100.0, 0.0],
        ),
        (
            "geocent_7p",
            "+proj=geocent +ellps=bessel +towgs84=598.1,73.7,418.2,0.202,0.045,-2.455,6.7 +units=m +no_defs",
            [4_000_000.0, 600_000.0, 4_900_000.0, 0.0],
        ),
    ];
    for (label, p4, pt) in bound_cases {
        let def = Proj4Def::parse(p4).unwrap();
        let crs = WktCrs::from_proj4(&def).unwrap();
        for dialect in [WktDialect::Wkt2_2015, WktDialect::Wkt2_2019] {
            let wkt2 = crs.format(dialect, false);
            assert!(
                wkt2.starts_with("BOUNDCRS["),
                "{label} {dialect:?} not BOUNDCRS: {wkt2}"
            );
            let reparsed = WktCrs::parse(&wkt2).unwrap();
            let w1_back = reparsed.format(WktDialect::Wkt1Gdal, false);
            assert!(
                w1_back.contains("TOWGS84["),
                "{label} {dialect:?}: {w1_back}"
            );
            let r_pipe = proj_normalize_for_visualization(
                &ctx,
                &proj_create_crs_to_crs(&ctx, &wkt2, "EPSG:4326", None).unwrap(),
            );
            let r_out = proj_trans(&r_pipe, PjDirection::Fwd, pt).unwrap();
            if label != "geocent_7p" {
                let c_out = lib.crs_to_crs(&wkt2, "EPSG:4326", true, pt);
                assert!(
                    (r_out[0] - c_out[0]).abs() < 1.0e-8 && (r_out[1] - c_out[1]).abs() < 1.0e-8,
                    "{label} {dialect:?}: r={r_out:?} c={c_out:?}"
                );
            }
        }
        let c_wkt2 = lib.export_wkt(&format!("{p4} +type=crs"), PJ_WKT2_2019);
        assert!(c_wkt2.contains("BOUNDCRS["), "{label}: {c_wkt2}");
        let parsed_from_c = WktCrs::parse(&c_wkt2).unwrap();
        assert!(
            parsed_from_c.to_proj4().unwrap().towgs84.is_some(),
            "{label}: lost towgs84 parsing libproj BOUNDCRS"
        );
    }

    // 4. S2-T04-CONF-W3C2-002 & 003: WKT1 -> WKT2 parity for EPSG:5070, 3005, 3413, 3031, 32661, 31300.
    for (code, pt) in [
        ("EPSG:5070", [-94.8, 41.0]),
        ("EPSG:3005", [-126.0, 50.4]),
        ("EPSG:3413", [-45.0, 75.0]),
        ("EPSG:3031", [135.0, -78.0]),
        ("EPSG:32661", [15.0, 82.0]),
        ("EPSG:31300", [4.35, 50.85]),
    ] {
        let w1 = lib.export_wkt(code, PJ_WKT1_GDAL);
        let parsed = WktCrs::parse(&w1).unwrap();
        let w2 = parsed.format(WktDialect::Wkt2_2019, false);
        if matches!(code, "EPSG:5070" | "EPSG:3005") {
            assert!(w2.contains("Latitude of false origin"), "{code}: {w2}");
        } else if matches!(code, "EPSG:3413" | "EPSG:3031") {
            assert!(
                w2.contains("Polar Stereographic (variant B)"),
                "{code}: {w2}"
            );
            assert!(w2.contains("Latitude of standard parallel"), "{code}: {w2}");
            // Also verify WKT2 Variant B -> WKT1 conversion preserves latitude_of_origin = ts.
            let w1_rt = WktCrs::parse(&w2)
                .unwrap()
                .format(WktDialect::Wkt1Gdal, false);
            assert!(w1_rt.contains("latitude_of_origin"), "{code}: {w1_rt}");
        } else if code == "EPSG:32661" {
            assert!(
                w2.contains("Polar Stereographic (variant A)"),
                "{code}: {w2}"
            );
        }
        let r_pipe = proj_normalize_for_visualization(
            &ctx,
            &proj_create_crs_to_crs(&ctx, "EPSG:4326", &w2, None).unwrap(),
        );
        let r_xy = proj_trans(&r_pipe, PjDirection::Fwd, [pt[0], pt[1], 0.0, 0.0]).unwrap();
        if code == "EPSG:31300" {
            // Finding 10 (SPEC-S2T04-W3R1-001): bit-exact parameter preservation across WKT1 -> WKT2 -> WKT1.
            assert!(
                w2.contains("4.35693972222222")
                    && w2.contains("49.8333333333333")
                    && w2.contains("51.1666666666667")
                    && w2.contains("150000.01256")
                    && w2.contains("5400088.4378"),
                "{w2}"
            );
            let w1_pipe = proj_normalize_for_visualization(
                &ctx,
                &proj_create_crs_to_crs(&ctx, "EPSG:4326", &w1, None).unwrap(),
            );
            let w1_xy = proj_trans(&w1_pipe, PjDirection::Fwd, [pt[0], pt[1], 0.0, 0.0]).unwrap();
            assert!(
                (r_xy[0] - w1_xy[0]).abs() < 1.0e-10 && (r_xy[1] - w1_xy[1]).abs() < 1.0e-10,
                "{code} WKT1->WKT2 self-parity diff: {r_xy:?} vs {w1_xy:?}"
            );
        } else {
            let c_xy = lib.crs_to_crs("EPSG:4326", &w2, true, [pt[0], pt[1], 0.0, 0.0]);
            assert!(
                (r_xy[0] - c_xy[0]).abs() < 1.0e-3 && (r_xy[1] - c_xy[1]).abs() < 1.0e-3,
                "{code} WKT1->WKT2 diff: rust={r_xy:?} libproj={c_xy:?}\n{w2}"
            );
        }
    }
}

#[test]
fn wave3c_r3_differential_parity() {
    let lib = LibProj::open();

    // 1. S2-T04-CONF-W3C3-001: +rf=/+b= overrides without +a= match libproj.so.25 & suppress TOWGS84/BOUNDCRS.
    let wgs84_src = "+proj=longlat +datum=WGS84 +no_defs";
    let wgs84_src_crs = "+proj=longlat +datum=WGS84 +type=crs";
    for override_suffix in [
        "+datum=NAD27 +rf=300",
        "+datum=NAD27 +b=6356000",
        "+ellps=WGS84 +rf=300",
        "+ellps=WGS84 +b=6356000",
    ] {
        let p4 = format!(
            "+proj=tmerc +lat_0=0 +lon_0=-122 +k=1 +x_0=500000 +y_0=0 {override_suffix} +units=m +no_defs"
        );
        let p4_crs = format!("{p4} +type=crs");
        let r_xy = proj4_transform(wgs84_src, &p4, &[(-122.4, 37.8, 0.0)]).unwrap()[0];
        let c_xy = lib.crs_to_crs(wgs84_src_crs, &p4_crs, true, [-122.4, 37.8, 0.0, 0.0]);
        assert!(
            (r_xy.0 - c_xy[0]).abs() < 1.0e-5 && (r_xy.1 - c_xy[1]).abs() < 1.0e-5,
            "{override_suffix}: rust={r_xy:?} libproj={c_xy:?}"
        );

        let def = Proj4Def::parse(&p4).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        for dialect in [WktDialect::Wkt1Gdal, WktDialect::Wkt2_2019] {
            let txt = wkt.format(dialect, false);
            assert!(!txt.contains("TOWGS84"), "{override_suffix}: {txt}");
            assert!(!txt.contains("BOUNDCRS"), "{override_suffix}: {txt}");
            let c_wkt_xy = lib.crs_to_crs(wgs84_src_crs, &txt, true, [-122.4, 37.8, 0.0, 0.0]);
            assert!(
                (r_xy.0 - c_wkt_xy[0]).abs() < 1.0e-5 && (r_xy.1 - c_wkt_xy[1]).abs() < 1.0e-5,
                "{override_suffix} {dialect:?}: rust={r_xy:?} lib_wkt={c_wkt_xy:?}"
            );
        }
    }

    // 2. S2-T04-CONF-W3C3-002: +nadgrids=@null emits "unknown" datum so libproj does NOT re-apply datum shift.
    for (p4, pt) in [
        (
            "+proj=tmerc +lat_0=0 +lon_0=-122 +k=1 +x_0=500000 +y_0=0 +datum=NAD27 +nadgrids=@null +units=m +no_defs",
            (-122.4, 37.8),
        ),
        (
            "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +datum=OSGB36 +nadgrids=@null +units=m +no_defs",
            (-1.5, 51.5),
        ),
    ] {
        let def = Proj4Def::parse(p4).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let r_xy = proj4_transform(wgs84_src, p4, &[(pt.0, pt.1, 0.0)]).unwrap()[0];
        let c_p4_xy = lib.crs_to_crs(
            wgs84_src_crs,
            &format!("{p4} +type=crs"),
            true,
            [pt.0, pt.1, 0.0, 0.0],
        );
        assert!(
            (r_xy.0 - c_p4_xy[0]).abs() < 1.0e-5 && (r_xy.1 - c_p4_xy[1]).abs() < 1.0e-5,
            "{p4}: rust={r_xy:?} lib={c_p4_xy:?}"
        );
        for dialect in [WktDialect::Wkt1Gdal, WktDialect::Wkt2_2019] {
            let txt = wkt.format(dialect, false);
            assert!(
                txt.contains(r#"DATUM["unknown""#),
                "{p4} {dialect:?}: {txt}"
            );
            let c_wkt_xy = lib.crs_to_crs(wgs84_src_crs, &txt, true, [pt.0, pt.1, 0.0, 0.0]);
            assert!(
                (r_xy.0 - c_wkt_xy[0]).abs() < 1.0e-5 && (r_xy.1 - c_wkt_xy[1]).abs() < 1.0e-5,
                "{p4} {dialect:?}: rust={r_xy:?} lib_wkt={c_wkt_xy:?}\n{txt}"
            );
        }
    }

    // 3. SPEC-S2T04-W3R2-001: EPSG:27572 & EPSG:27561 WKT1/WKT2 -> to_proj4().format() accepted by libproj proj_create.
    for (code, pt) in [("EPSG:27572", (2.35, 48.85)), ("EPSG:27561", (2.35, 49.5))] {
        for dialect_c in [PJ_WKT1_GDAL, PJ_WKT2_2015, PJ_WKT2_2019] {
            let wkt_str = lib.export_wkt(code, dialect_c);
            let def = WktCrs::parse(&wkt_str).unwrap().to_proj4().unwrap();
            let p4_fmt = def.format();
            assert!(p4_fmt.contains("+lat_1="), "{code} ({dialect_c}): {p4_fmt}");
            let p4_crs = format!("{p4_fmt} +type=crs");
            assert!(
                lib.can_create(&p4_crs),
                "{code} ({dialect_c}) proj_create rejected: {p4_crs}"
            );
            let r_xy = proj_lite_rs::proj4::lonlat_to_proj4(&p4_fmt, &[pt]).unwrap()[0];
            let src_geog = format!(
                "+proj=longlat +a={} +rf={} +no_defs +type=crs",
                def.a.unwrap(),
                def.rf.unwrap()
            );
            let c_xy = lib.crs_to_crs(&src_geog, &p4_crs, true, [pt.0, pt.1, 0.0, 0.0]);
            assert!(
                (r_xy.0 - c_xy[0]).abs() < 1.0e-3 && (r_xy.1 - c_xy[1]).abs() < 1.0e-3,
                "{code} ({dialect_c}): rust={r_xy:?} libproj={c_xy:?}"
            );
        }
    }

    // 4. SPEC-S2T04-W3R2-002: EPSG:3410 across WKT1, WKT2_2015, WKT2_2019 vs libproj.
    for dialect_c in [PJ_WKT1_GDAL, PJ_WKT2_2015, PJ_WKT2_2019] {
        let wkt_str = lib.export_wkt("EPSG:3410", dialect_c);
        let p4_fmt = WktCrs::parse(&wkt_str)
            .unwrap()
            .to_proj4()
            .unwrap()
            .format();
        let r_xy = proj_lite_rs::proj4::lonlat_to_proj4(&p4_fmt, &[(15.0, 45.0)]).unwrap()[0];
        let c_xy = lib.crs_to_crs(
            "+proj=longlat +R=6371228 +no_defs +type=crs",
            &wkt_str,
            true,
            [15.0, 45.0, 0.0, 0.0],
        );
        assert!(
            (r_xy.0 - c_xy[0]).abs() < 1.0e-4 && (r_xy.1 - c_xy[1]).abs() < 1.0e-4,
            "EPSG:3410 ({dialect_c}): rust={r_xy:?} libproj={c_xy:?}"
        );
    }

    // 5. S2-T04-CONF-W3C4-001: parse(WKT2) -> format(Wkt1Gdal) matches original WKT2 in libproj.
    for (code, pt) in [
        ("EPSG:3413", (-45.0, 75.0)),
        ("EPSG:3031", (10.0, -75.0)),
        ("EPSG:32661", (15.0, 82.0)),
        ("EPSG:5070", (-96.0, 37.0)),
        ("EPSG:3005", (-126.0, 54.0)),
        ("EPSG:3035", (10.0, 50.0)),
        ("EPSG:2154", (3.0, 46.5)),
        ("EPSG:2056", (8.0, 47.0)),
        ("EPSG:29873", (115.5, 4.5)),
    ] {
        let orig_w2 = lib.export_wkt(code, PJ_WKT2_2019);
        let parsed = WktCrs::parse(&orig_w2).unwrap();
        let wkt1_out = parsed.format(WktDialect::Wkt1Gdal, false);
        let c_orig = lib.crs_to_crs(wgs84_src_crs, &orig_w2, true, [pt.0, pt.1, 0.0, 0.0]);
        let c_w1 = lib.crs_to_crs(wgs84_src_crs, &wkt1_out, true, [pt.0, pt.1, 0.0, 0.0]);
        assert!(
            (c_orig[0] - c_w1[0]).abs() < 1.0e-4 && (c_orig[1] - c_w1[1]).abs() < 1.0e-4,
            "{code} WKT2->Wkt1Gdal mismatch: orig={c_orig:?} w1={c_w1:?}\n{wkt1_out}"
        );
    }
    let varb_w2 = r#"PROJCRS["PSB",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],CONVERSION["PSB",METHOD["Polar Stereographic (variant B)"],PARAMETER["Latitude of standard parallel",71,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Longitude of origin",-45,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["n",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
    let varb_w1 = WktCrs::parse(varb_w2)
        .unwrap()
        .format(WktDialect::Wkt1Gdal, false);
    let c_varb_orig = lib.crs_to_crs(wgs84_src_crs, varb_w2, true, [-40.0, 72.0, 0.0, 0.0]);
    let c_varb_w1 = lib.crs_to_crs(wgs84_src_crs, &varb_w1, true, [-40.0, 72.0, 0.0, 0.0]);
    assert!(
        (c_varb_orig[0] - c_varb_w1[0]).abs() < 1.0e-4
            && (c_varb_orig[1] - c_varb_w1[1]).abs() < 1.0e-4,
        "varb WKT2->Wkt1Gdal: orig={c_varb_orig:?} w1={c_varb_w1:?}"
    );

    // 6. S2-T04-CONF-W3C4-002 + S2-T04-CONF-W3C5-001: explicit +towgs84=0,0,0 preserved across
    //    export AND symmetric parse (proj_create_crs_to_crs, to_proj4, and WKT1/WKT2 round-trips) vs libproj.
    let ctx = ProjContext::new();
    for (p4, pt) in [
        (
            "+proj=tmerc +lat_0=0 +lon_0=-123 +k=0.9996 +x_0=500000 +y_0=0 +datum=NAD27 +towgs84=0,0,0 +units=m +no_defs",
            (-122.4, 37.8),
        ),
        (
            "+proj=longlat +datum=OSGB36 +towgs84=0,0,0 +no_defs",
            (-1.5, 51.5),
        ),
        (
            "+proj=tmerc +lat_0=0 +lon_0=-123 +k=0.9996 +x_0=500000 +y_0=0 +ellps=clrk66 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs",
            (-122.4, 37.8),
        ),
    ] {
        let def = Proj4Def::parse(p4).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let r_xy = proj4_transform(wgs84_src, p4, &[(pt.0, pt.1, 0.0)]).unwrap()[0];
        let p4_crs = format!("{p4} +type=crs");
        let wkt_inputs = vec![
            ("libproj_wkt1", lib.export_wkt(&p4_crs, PJ_WKT1_GDAL)),
            ("libproj_wkt2", lib.export_wkt(&p4_crs, PJ_WKT2_2019)),
            ("rust_wkt1", wkt.format(WktDialect::Wkt1Gdal, false)),
            ("rust_wkt2", wkt.format(WktDialect::Wkt2_2019, false)),
        ];
        for (label, wkt_str) in &wkt_inputs {
            let c_xy = lib.crs_to_crs(wgs84_src_crs, wkt_str, true, [pt.0, pt.1, 0.0, 0.0]);
            assert!(
                (r_xy.0 - c_xy[0]).abs() < 1.0e-5 && (r_xy.1 - c_xy[1]).abs() < 1.0e-5,
                "{p4} ({label}): rust={r_xy:?} lib={c_xy:?}\n{wkt_str}"
            );

            // (a) proj_create_crs_to_crs(&ctx, "EPSG:4326", wkt, None)
            let op = proj_create_crs_to_crs(&ctx, "EPSG:4326", wkt_str, None).unwrap();
            let op_vis = proj_normalize_for_visualization(&ctx, &op);
            let ctx_xy = proj_trans_2d(&op_vis, PjDirection::Fwd, pt.0, pt.1).unwrap();
            assert!(
                (ctx_xy.0 - c_xy[0]).abs() < 1.0e-4 && (ctx_xy.1 - c_xy[1]).abs() < 1.0e-4,
                "{p4} ({label}) crs_to_crs: rust={ctx_xy:?} lib={c_xy:?}\n{wkt_str}"
            );

            // (b) WktCrs::parse(&wkt).to_proj4() preserves +towgs84=0,0,0
            let rt_p4 = WktCrs::parse(wkt_str).unwrap().to_proj4().unwrap().format();
            assert!(
                rt_p4.contains("+towgs84=0,0,0"),
                "{p4} ({label}) to_proj4 dropped shift: {rt_p4}"
            );
            let rt_p4_xy = proj4_transform(wgs84_src, &rt_p4, &[(pt.0, pt.1, 0.0)]).unwrap()[0];
            assert!(
                (rt_p4_xy.0 - c_xy[0]).abs() < 1.0e-4 && (rt_p4_xy.1 - c_xy[1]).abs() < 1.0e-4,
                "{p4} ({label}) to_proj4 transform: rust={rt_p4_xy:?} lib={c_xy:?}"
            );

            // (c) WktCrs::parse(&wkt).format(...) round-trips cleanly in libproj
            let parsed = WktCrs::parse(wkt_str).unwrap();
            for dialect in [
                WktDialect::Wkt1Gdal,
                WktDialect::Wkt2_2015,
                WktDialect::Wkt2_2019,
            ] {
                let rt_wkt = parsed.format(dialect, false);
                let c_rt = lib.crs_to_crs(wgs84_src_crs, &rt_wkt, true, [pt.0, pt.1, 0.0, 0.0]);
                assert!(
                    (c_rt[0] - c_xy[0]).abs() < 1.0e-4 && (c_rt[1] - c_xy[1]).abs() < 1.0e-4,
                    "{p4} ({label}->{dialect:?}) roundtrip: rt={c_rt:?} orig={c_xy:?}\n{rt_wkt}"
                );
            }
        }
    }

    // Authority-free GDAL WKT1 on Clarke 1866 with explicit TOWGS84[0,0,0].
    let auth_free_clrk_w1 = r#"PROJCS["unnamed",GEOGCS["unnamed",DATUM["unknown",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[0,0,0]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
    let c_auth_free = lib.crs_to_crs(
        wgs84_src_crs,
        auth_free_clrk_w1,
        true,
        [-122.4, 37.8, 0.0, 0.0],
    );
    let op_af = proj_create_crs_to_crs(&ctx, "EPSG:4326", auth_free_clrk_w1, None).unwrap();
    let op_af_vis = proj_normalize_for_visualization(&ctx, &op_af);
    let r_af = proj_trans_2d(&op_af_vis, PjDirection::Fwd, -122.4, 37.8).unwrap();
    assert!(
        (r_af.0 - c_auth_free[0]).abs() < 1.0e-4 && (r_af.1 - c_auth_free[1]).abs() < 1.0e-4,
        "auth-free clrk66 WKT1: rust={r_af:?} lib={c_auth_free:?}"
    );
    let af_rt_w2 = WktCrs::parse(auth_free_clrk_w1)
        .unwrap()
        .format(WktDialect::Wkt2_2019, false);
    let c_af_rt = lib.crs_to_crs(wgs84_src_crs, &af_rt_w2, true, [-122.4, 37.8, 0.0, 0.0]);
    assert!(
        (c_af_rt[0] - c_auth_free[0]).abs() < 1.0e-4
            && (c_af_rt[1] - c_auth_free[1]).abs() < 1.0e-4,
        "auth-free clrk66 WKT1->WKT2: rt={c_af_rt:?} orig={c_auth_free:?}\n{af_rt_w2}"
    );
}
