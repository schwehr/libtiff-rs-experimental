// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential parity tests comparing `proj-lite-rs` against system
//! `/usr/lib/x86_64-linux-gnu/libproj.so.25` backed by `/usr/share/proj/proj.db`.

#![allow(unsafe_code)]

use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;
use std::ffi::CString;

use diff_harness::DynLibrary;
use proj_lite_rs::{
    PjCategory, PjCoordinateSystemType, PjDirection, PjType, ProjArea, ProjContext,
    proj_coordoperation_get_method_info, proj_coordoperation_get_param,
    proj_coordoperation_get_param_count, proj_create_crs_to_crs, proj_create_from_database,
    proj_crs_get_coordinate_system, proj_crs_get_coordoperation, proj_crs_get_datum,
    proj_crs_get_datum_ensemble, proj_crs_get_datum_forced, proj_crs_get_geodetic_crs,
    proj_crs_get_sub_crs, proj_cs_get_axis_count, proj_cs_get_axis_info, proj_cs_get_type,
    proj_ellipsoid_get_parameters, proj_get_ellipsoid, proj_get_id_auth_name, proj_get_id_code,
    proj_get_name, proj_get_non_deprecated, proj_get_prime_meridian, proj_get_type,
    proj_is_deprecated, proj_normalize_for_visualization, proj_prime_meridian_get_parameters,
    proj_trans, proj_uom_get_info_from_database,
};

const LIBPROJ_PATH: &str = "/usr/lib/x86_64-linux-gnu/libproj.so.25";
const PROJ_DB_DIR: &str = "/usr/share/proj";

const PJ_FWD: c_int = 1;
const PJ_INV: c_int = -1;

// Exact C enum discriminants from `/usr/include/proj.h`:
const C_CAT_ELLIPSOID: c_int = 0;
const C_CAT_PRIME_MERIDIAN: c_int = 1;
const C_CAT_CRS: c_int = 3;

const C_TYPE_ELLIPSOID: c_int = 1;
const C_TYPE_PRIME_MERIDIAN: c_int = 2;
const C_TYPE_GEODETIC_REF_FRAME: c_int = 3;
const C_TYPE_DYNAMIC_GEODETIC_REF_FRAME: c_int = 4;
const C_TYPE_VERTICAL_REF_FRAME: c_int = 5;
const C_TYPE_DATUM_ENSEMBLE: c_int = 7;
const C_TYPE_GEOCENTRIC_CRS: c_int = 10;
const C_TYPE_GEOGRAPHIC_2D_CRS: c_int = 12;
const C_TYPE_GEOGRAPHIC_3D_CRS: c_int = 13;
const C_TYPE_VERTICAL_CRS: c_int = 14;
const C_TYPE_PROJECTED_CRS: c_int = 15;
const C_TYPE_COMPOUND_CRS: c_int = 16;

const C_CS_CARTESIAN: c_int = 1;
const C_CS_ELLIPSOIDAL: c_int = 2;
const C_CS_VERTICAL: c_int = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PjCoord {
    v: [f64; 4],
}

type CtxCreateFn = unsafe extern "C" fn() -> *mut c_void;
type CtxDestroyFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type CreateFromDbFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    c_int,
    *const *const c_char,
) -> *mut c_void;
type GetTypeFn = unsafe extern "C" fn(*const c_void) -> c_int;
type GetNameFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type GetIdFn = unsafe extern "C" fn(*const c_void, c_int) -> *const c_char;
type IsDeprecatedFn = unsafe extern "C" fn(*const c_void) -> c_int;
type GetNonDepFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void;
type ListCountFn = unsafe extern "C" fn(*const c_void) -> c_int;
type ListGetFn = unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> *mut c_void;
type ListDestroyFn = unsafe extern "C" fn(*mut c_void);
type UnaryObjFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void;
type SubCrsFn = unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> *mut c_void;
type CsTypeFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int;
type CsAxisCountFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int;
type CsAxisInfoFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    c_int,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
    *mut f64,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
) -> c_int;
type EllParamsFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *mut f64,
    *mut f64,
    *mut c_int,
    *mut f64,
) -> c_int;
type PmParamsFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *mut f64,
    *mut f64,
    *mut *const c_char,
) -> c_int;
type UomInfoFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const c_char,
    *mut *const c_char,
    *mut f64,
    *mut *const c_char,
) -> c_int;
type OpMethodInfoFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
) -> c_int;
type OpParamCountFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int;
type OpParamFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    c_int,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
    *mut f64,
    *mut *const c_char,
    *mut f64,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
    *mut *const c_char,
) -> c_int;
type CreateCrsToCrsFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut c_void) -> *mut c_void;
type NormVisFn = unsafe extern "C" fn(*mut c_void, *const c_void) -> *mut c_void;
type TransFn = unsafe extern "C" fn(*mut c_void, c_int, PjCoord) -> PjCoord;

struct LibProj {
    _lib: DynLibrary,
    ctx: *mut c_void,
    ctx_destroy: CtxDestroyFn,
    destroy: DestroyFn,
    create_from_db: CreateFromDbFn,
    get_type: GetTypeFn,
    get_name: GetNameFn,
    get_id_auth: GetIdFn,
    get_id_code: GetIdFn,
    is_deprecated: IsDeprecatedFn,
    get_non_deprecated: GetNonDepFn,
    list_count: ListCountFn,
    list_get: ListGetFn,
    list_destroy: ListDestroyFn,
    crs_geog: UnaryObjFn,
    crs_sub: SubCrsFn,
    crs_datum: UnaryObjFn,
    crs_datum_ensemble: UnaryObjFn,
    crs_datum_forced: UnaryObjFn,
    crs_cs: UnaryObjFn,
    cs_type: CsTypeFn,
    cs_axis_count: CsAxisCountFn,
    cs_axis_info: CsAxisInfoFn,
    get_ell: UnaryObjFn,
    ell_params: EllParamsFn,
    get_pm: UnaryObjFn,
    pm_params: PmParamsFn,
    uom_info: UomInfoFn,
    crs_coordop: UnaryObjFn,
    op_method_info: OpMethodInfoFn,
    op_param_count: OpParamCountFn,
    op_param: OpParamFn,
    crs_to_crs: CreateCrsToCrsFn,
    norm_vis: NormVisFn,
    trans: TransFn,
}

impl LibProj {
    fn open() -> Self {
        let lib = DynLibrary::open_first(&[LIBPROJ_PATH]).expect("libproj.so.25 must exist");
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        unsafe {
            let ctx_create: CtxCreateFn = *lib.symbol("proj_context_create").unwrap();
            let ctx = ctx_create();
            assert!(!ctx.is_null());
            Self {
                ctx,
                ctx_destroy: *lib.symbol("proj_context_destroy").unwrap(),
                destroy: *lib.symbol("proj_destroy").unwrap(),
                create_from_db: *lib.symbol("proj_create_from_database").unwrap(),
                get_type: *lib.symbol("proj_get_type").unwrap(),
                get_name: *lib.symbol("proj_get_name").unwrap(),
                get_id_auth: *lib.symbol("proj_get_id_auth_name").unwrap(),
                get_id_code: *lib.symbol("proj_get_id_code").unwrap(),
                is_deprecated: *lib.symbol("proj_is_deprecated").unwrap(),
                get_non_deprecated: *lib.symbol("proj_get_non_deprecated").unwrap(),
                list_count: *lib.symbol("proj_list_get_count").unwrap(),
                list_get: *lib.symbol("proj_list_get").unwrap(),
                list_destroy: *lib.symbol("proj_list_destroy").unwrap(),
                crs_geog: *lib.symbol("proj_crs_get_geodetic_crs").unwrap(),
                crs_sub: *lib.symbol("proj_crs_get_sub_crs").unwrap(),
                crs_datum: *lib.symbol("proj_crs_get_datum").unwrap(),
                crs_datum_ensemble: *lib.symbol("proj_crs_get_datum_ensemble").unwrap(),
                crs_datum_forced: *lib.symbol("proj_crs_get_datum_forced").unwrap(),
                crs_cs: *lib.symbol("proj_crs_get_coordinate_system").unwrap(),
                cs_type: *lib.symbol("proj_cs_get_type").unwrap(),
                cs_axis_count: *lib.symbol("proj_cs_get_axis_count").unwrap(),
                cs_axis_info: *lib.symbol("proj_cs_get_axis_info").unwrap(),
                get_ell: *lib.symbol("proj_get_ellipsoid").unwrap(),
                ell_params: *lib.symbol("proj_ellipsoid_get_parameters").unwrap(),
                get_pm: *lib.symbol("proj_get_prime_meridian").unwrap(),
                pm_params: *lib.symbol("proj_prime_meridian_get_parameters").unwrap(),
                uom_info: *lib.symbol("proj_uom_get_info_from_database").unwrap(),
                crs_coordop: *lib.symbol("proj_crs_get_coordoperation").unwrap(),
                op_method_info: *lib.symbol("proj_coordoperation_get_method_info").unwrap(),
                op_param_count: *lib.symbol("proj_coordoperation_get_param_count").unwrap(),
                op_param: *lib.symbol("proj_coordoperation_get_param").unwrap(),
                crs_to_crs: *lib.symbol("proj_create_crs_to_crs").unwrap(),
                norm_vis: *lib.symbol("proj_normalize_for_visualization").unwrap(),
                trans: *lib.symbol("proj_trans").unwrap(),
                _lib: lib,
            }
        }
    }

    fn create_db(&self, auth: &str, code: &str, cat: c_int) -> *mut c_void {
        let ca = CString::new(auth).unwrap();
        let cc = CString::new(code).unwrap();
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        unsafe { (self.create_from_db)(self.ctx, ca.as_ptr(), cc.as_ptr(), cat, 0, ptr::null()) }
    }
}

impl Drop for LibProj {
    fn drop(&mut self) {
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        unsafe {
            (self.ctx_destroy)(self.ctx);
        }
    }
}

// SAFETY: Caller guarantees non-null `ptr` points to a valid NUL-terminated C string.
unsafe fn opt_cstr(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        Some(
            // SAFETY: Pointer was checked non-null and points to a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

fn map_c_type(t: c_int) -> PjType {
    match t {
        C_TYPE_ELLIPSOID => PjType::Ellipsoid,
        C_TYPE_PRIME_MERIDIAN => PjType::PrimeMeridian,
        C_TYPE_GEODETIC_REF_FRAME => PjType::GeodeticReferenceFrame,
        C_TYPE_DYNAMIC_GEODETIC_REF_FRAME => PjType::DynamicGeodeticReferenceFrame,
        C_TYPE_VERTICAL_REF_FRAME => PjType::VerticalReferenceFrame,
        C_TYPE_DATUM_ENSEMBLE => PjType::DatumEnsemble,
        C_TYPE_GEOCENTRIC_CRS => PjType::GeocentricCrs,
        C_TYPE_GEOGRAPHIC_2D_CRS => PjType::Geographic2dCrs,
        C_TYPE_GEOGRAPHIC_3D_CRS => PjType::Geographic3dCrs,
        C_TYPE_VERTICAL_CRS => PjType::VerticalCrs,
        C_TYPE_PROJECTED_CRS => PjType::ProjectedCrs,
        C_TYPE_COMPOUND_CRS => PjType::CompoundCrs,
        _ => PjType::Unknown,
    }
}

fn map_c_cs_type(t: c_int) -> PjCoordinateSystemType {
    match t {
        C_CS_CARTESIAN => PjCoordinateSystemType::Cartesian,
        C_CS_ELLIPSOIDAL => PjCoordinateSystemType::Ellipsoidal,
        C_CS_VERTICAL => PjCoordinateSystemType::Vertical,
        _ => PjCoordinateSystemType::Unknown,
    }
}

fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
    let diff = (a - b).abs();
    assert!(
        diff <= tol,
        "{label}: rust={a:.12}, c={b:.12}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn parity_crs_metadata_axes_datum_ellipsoid_pm_and_conversion() {
    let c = LibProj::open();
    let ctx = ProjContext::from_db_path(format!("{PROJ_DB_DIR}/proj.db")).expect("open proj.db");

    let cases = [
        ("EPSG", "4326"),
        ("EPSG", "3857"),
        ("EPSG", "32610"),
        ("EPSG", "26910"),
        ("EPSG", "27700"),
        ("EPSG", "4269"),
        ("EPSG", "4267"),
        ("EPSG", "4277"),
        ("EPSG", "4289"),
        ("EPSG", "4807"),
        ("EPSG", "4978"),
        ("EPSG", "4979"),
        ("EPSG", "5703"),
        ("EPSG", "5498"),
        ("EPSG", "2227"),
        ("EPSG", "26986"),
        ("EPSG", "28992"),
        ("EPSG", "3031"),
        ("EPSG", "3413"),
        ("EPSG", "2154"),
        ("EPSG", "5070"),
        ("EPSG", "900913"),
        ("EPSG", "3785"),
        ("EPSG", "4125"),
        ("EPSG", "4035"),
        ("EPSG", "29100"),
        ("ESRI", "102100"),
        ("EPSG", "3388"),
        ("EPSG", "9549"),
        ("EPSG", "31300"),
        ("EPSG", "2985"),
        ("EPSG", "5041"),
        ("EPSG", "2172"),
        ("EPSG", "3035"),
        ("EPSG", "3005"),
        ("EPSG", "6933"),
        ("EPSG", "5530"),
        ("EPSG", "2066"),
        ("EPSG", "4087"),
        ("EPSG", "4088"),
        ("EPSG", "27200"),
        ("EPSG", "3078"),
        ("EPSG", "2056"),
        ("EPSG", "8441"),
        ("EPSG", "27701"),
        ("EPSG", "2046"),
        ("EPSG", "5715"),
        ("EPSG", "4047"),
        ("EPSG", "4910"),
        ("EPSG", "6322"),
        ("IAU_2015", "1065"),
    ];

    for (auth, code) in cases {
        let cpj = c.create_db(auth, code, C_CAT_CRS);
        assert!(!cpj.is_null(), "libproj failed on {auth}:{code}");
        let rpj = proj_create_from_database(&ctx, auth, code, PjCategory::Crs, false)
            .unwrap_or_else(|e| panic!("rust failed on {auth}:{code}: {e}"));

        // Name, auth, code, type, deprecation
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let c_type = unsafe { (c.get_type)(cpj) };
        let mapped = map_c_type(c_type);
        let r_type = proj_get_type(&rpj);
        // `proj_create` parses ESRI:102100 WKT as ProjectedCrs
        assert_eq!(r_type, mapped, "type mismatch on {auth}:{code}");

        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let c_name = unsafe { opt_cstr((c.get_name)(cpj)) };
        assert_eq!(
            proj_get_name(&rpj),
            c_name.as_deref(),
            "name on {auth}:{code}"
        );

        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let c_auth = unsafe { opt_cstr((c.get_id_auth)(cpj, 0)) };
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let c_code = unsafe { opt_cstr((c.get_id_code)(cpj, 0)) };
        assert_eq!(
            proj_get_id_auth_name(&rpj, 0),
            c_auth.as_deref(),
            "id auth on {auth}:{code}"
        );
        assert_eq!(
            proj_get_id_code(&rpj, 0),
            c_code.as_deref(),
            "id code on {auth}:{code}"
        );

        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let c_dep = unsafe { (c.is_deprecated)(cpj) != 0 };
        assert_eq!(
            proj_is_deprecated(&rpj),
            c_dep,
            "deprecated flag on {auth}:{code}"
        );

        if c_dep {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let clist = unsafe { (c.get_non_deprecated)(c.ctx, cpj) };
            let rlist = proj_get_non_deprecated(&ctx, &rpj).expect("non_deprecated");
            // SAFETY: Libproj list/CS/operation handle is valid and non-null.
            let c_cnt = usize::try_from(unsafe { (c.list_count)(clist) }).unwrap();
            assert_eq!(rlist.len(), c_cnt, "non_deprecated count on {auth}:{code}");
            if c_cnt > 0 {
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let c_first = unsafe { (c.list_get)(c.ctx, clist, 0) };
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let c_rep_code = unsafe { opt_cstr((c.get_id_code)(c_first, 0)) };
                assert_eq!(
                    proj_get_id_code(&rlist[0], 0),
                    c_rep_code.as_deref(),
                    "replacement code on {auth}:{code}"
                );
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_first) };
            }
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.list_destroy)(clist) };
        }

        // Datum & ensemble & forced datum parity (for horizontal/compound CRSs)
        if r_type != PjType::VerticalCrs {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_dat = unsafe { (c.crs_datum)(c.ctx, cpj) };
            let r_dat = proj_crs_get_datum(&ctx, &rpj);
            assert_eq!(
                r_dat.is_some(),
                !c_dat.is_null(),
                "proj_crs_get_datum nullness on {auth}:{code}"
            );
            if !c_dat.is_null() {
                if let Some(rd) = &r_dat {
                    // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                    let cd_name = unsafe { opt_cstr((c.get_name)(c_dat)) };
                    assert_eq!(
                        proj_get_name(rd),
                        cd_name.as_deref(),
                        "datum name on {auth}:{code}"
                    );
                }
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_dat) };
            }

            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_ens = unsafe { (c.crs_datum_ensemble)(c.ctx, cpj) };
            let r_ens = proj_crs_get_datum_ensemble(&ctx, &rpj);
            assert_eq!(
                r_ens.is_some(),
                !c_ens.is_null(),
                "datum_ensemble presence on {auth}:{code}"
            );
            if !c_ens.is_null() {
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let ce_name = unsafe { opt_cstr((c.get_name)(c_ens)) };
                assert_eq!(
                    proj_get_name(r_ens.as_ref().unwrap()),
                    ce_name.as_deref(),
                    "ensemble name on {auth}:{code}"
                );
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_ens) };
            }

            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_forced = unsafe { (c.crs_datum_forced)(c.ctx, cpj) };
            let r_forced = proj_crs_get_datum_forced(&ctx, &rpj);
            assert_eq!(
                r_forced.is_ok(),
                !c_forced.is_null(),
                "datum_forced parity on {auth}:{code}"
            );
            if !c_forced.is_null() {
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let cf_name = unsafe { opt_cstr((c.get_name)(c_forced)) };
                assert_eq!(
                    proj_get_name(r_forced.as_ref().unwrap()),
                    cf_name.as_deref(),
                    "datum_forced name on {auth}:{code}"
                );
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_forced) };
            }

            // Ellipsoid parity
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_ell = unsafe { (c.get_ell)(c.ctx, cpj) };
            let r_ell = proj_get_ellipsoid(&ctx, &rpj).expect("ellipsoid");
            let (mut ca, mut cb, mut c_comp, mut crf) = (0.0, 0.0, 0, 0.0);
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let ok = unsafe {
                (c.ell_params)(
                    c.ctx,
                    c_ell,
                    &raw mut ca,
                    &raw mut cb,
                    &raw mut c_comp,
                    &raw mut crf,
                )
            };
            assert_eq!(ok, 1);
            let re = proj_ellipsoid_get_parameters(&ctx, &r_ell).expect("ell_params");
            assert_close(re.semi_major_metre, ca, 1.0e-7, &format!("{auth}:{code} a"));
            assert_close(re.semi_minor_metre, cb, 1.0e-7, &format!("{auth}:{code} b"));
            assert_eq!(
                re.is_semi_minor_computed,
                c_comp != 0,
                "is_semi_minor_computed on {auth}:{code}"
            );
            assert_close(re.inv_flattening, crf, 1.0e-9, &format!("{auth}:{code} rf"));
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.destroy)(c_ell) };

            // Prime meridian parity
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_pm = unsafe { (c.get_pm)(c.ctx, cpj) };
            let r_pm = proj_get_prime_meridian(&ctx, &rpj).expect("pm");
            let (mut clon, mut cucf, mut cname_ptr) = (0.0, 0.0, ptr::null());
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let ok = unsafe {
                (c.pm_params)(
                    c.ctx,
                    c_pm,
                    &raw mut clon,
                    &raw mut cucf,
                    &raw mut cname_ptr,
                )
            };
            assert_eq!(ok, 1);
            let rpm = proj_prime_meridian_get_parameters(&ctx, &r_pm).expect("pm_params");
            assert_close(
                rpm.longitude,
                clon,
                1.0e-12,
                &format!("{auth}:{code} pm lon"),
            );
            assert_close(
                rpm.unit_conv_factor,
                cucf,
                1.0e-15,
                &format!("{auth}:{code} pm ucf"),
            );
            assert_eq!(
                Some(rpm.unit_name.clone()),
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                unsafe { opt_cstr(cname_ptr) },
                "pm unit on {auth}:{code}"
            );
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.destroy)(c_pm) };

            // Base geodetic CRS parity
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_bg = unsafe { (c.crs_geog)(c.ctx, cpj) };
            let r_bg = proj_crs_get_geodetic_crs(&ctx, &rpj).expect("base geog");
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let cbg_code = unsafe { opt_cstr((c.get_id_code)(c_bg, 0)) };
            assert_eq!(
                proj_get_id_code(&r_bg, 0),
                cbg_code.as_deref(),
                "base geog code on {auth}:{code}"
            );
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.destroy)(c_bg) };
        }

        // Coordinate system + axes parity (when explicit CS is present in DB; ESRI:102100 WKT omits EPSG CS code)
        if !(auth == "ESRI" && code == "102100") {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_cs = unsafe { (c.crs_cs)(c.ctx, cpj) };
            let r_cs = proj_crs_get_coordinate_system(&ctx, &rpj);
            assert_eq!(
                r_cs.is_ok(),
                !c_cs.is_null(),
                "cs presence on {auth}:{code}"
            );
            if let Ok(r_cs) = r_cs {
                assert_eq!(
                    proj_cs_get_type(&ctx, &r_cs),
                    // SAFETY: `c.ctx` and `c_cs` are valid libproj handles.
                    map_c_cs_type(unsafe { (c.cs_type)(c.ctx, c_cs) }),
                    "cs type on {auth}:{code}"
                );
                // SAFETY: Libproj list/CS/operation handle is valid and non-null.
                let c_ac = usize::try_from(unsafe { (c.cs_axis_count)(c.ctx, c_cs) }).unwrap();
                assert_eq!(
                    proj_cs_get_axis_count(&ctx, &r_cs),
                    c_ac,
                    "axis count on {auth}:{code}"
                );
                for idx in 0..c_ac {
                    let (mut aname, mut aabbr, mut adir, mut ucf, mut uname, mut uauth, mut ucode) = (
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                        0.0,
                        ptr::null(),
                        ptr::null(),
                        ptr::null(),
                    );
                    // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                    let ok = unsafe {
                        (c.cs_axis_info)(
                            c.ctx,
                            c_cs,
                            c_int::try_from(idx).unwrap(),
                            &raw mut aname,
                            &raw mut aabbr,
                            &raw mut adir,
                            &raw mut ucf,
                            &raw mut uname,
                            &raw mut uauth,
                            &raw mut ucode,
                        )
                    };
                    assert_eq!(ok, 1);
                    let rax = proj_cs_get_axis_info(&ctx, &r_cs, idx).expect("axis info");
                    assert_eq!(
                        Some(rax.name.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(aname) },
                        "axis name on {auth}:{code}[{idx}]"
                    );
                    assert_eq!(
                        Some(rax.abbreviation.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(aabbr) },
                        "axis abbr on {auth}:{code}[{idx}]"
                    );
                    assert_eq!(
                        Some(rax.direction.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(adir) },
                        "axis dir on {auth}:{code}[{idx}]"
                    );
                    assert_close(
                        rax.unit_conv_factor,
                        ucf,
                        1.0e-14,
                        &format!("{auth}:{code}[{idx}] axis ucf"),
                    );
                    assert_eq!(
                        Some(rax.unit_name.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(uname) },
                        "axis unit on {auth}:{code}[{idx}]"
                    );
                    assert_eq!(
                        Some(rax.unit_auth_name.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(uauth) },
                        "axis uauth on {auth}:{code}[{idx}]"
                    );
                    assert_eq!(
                        Some(rax.unit_code.clone()),
                        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                        unsafe { opt_cstr(ucode) },
                        "axis ucode on {auth}:{code}[{idx}]"
                    );
                }
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_cs) };
            }
        }

        // Conversion method & parameter parity for ProjectedCrs
        if r_type == PjType::ProjectedCrs && !(auth == "ESRI" && code == "102100") {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_op = unsafe { (c.crs_coordop)(c.ctx, cpj) };
            let r_op = proj_crs_get_coordoperation(&ctx, &rpj).expect("coordoperation");
            let (mut mn, mut ma, mut mc) = (ptr::null(), ptr::null(), ptr::null());
            let ok =
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                unsafe { (c.op_method_info)(c.ctx, c_op, &raw mut mn, &raw mut ma, &raw mut mc) };
            assert_eq!(ok, 1);
            let r_mi = proj_coordoperation_get_method_info(&ctx, &r_op).expect("method info");
            assert_eq!(
                Some(r_mi.method_name),
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                unsafe { opt_cstr(mn) },
                "method name on {auth}:{code}"
            );
            assert_eq!(
                Some(r_mi.method_auth_name),
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                unsafe { opt_cstr(ma) },
                "method auth on {auth}:{code}"
            );
            assert_eq!(
                Some(r_mi.method_code),
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                unsafe { opt_cstr(mc) },
                "method code on {auth}:{code}"
            );

            // SAFETY: Libproj list/CS/operation handle is valid and non-null.
            let c_pc = usize::try_from(unsafe { (c.op_param_count)(c.ctx, c_op) }).unwrap();
            assert_eq!(
                proj_coordoperation_get_param_count(&ctx, &r_op),
                c_pc,
                "param count on {auth}:{code}"
            );
            for idx in 0..c_pc {
                let (
                    mut pn,
                    mut pa,
                    mut pc,
                    mut pv,
                    mut pvs,
                    mut pucf,
                    mut pun,
                    mut pua,
                    mut puc,
                    mut pucat,
                ) = (
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0.0,
                    ptr::null(),
                    0.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                );
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let ok = unsafe {
                    (c.op_param)(
                        c.ctx,
                        c_op,
                        c_int::try_from(idx).unwrap(),
                        &raw mut pn,
                        &raw mut pa,
                        &raw mut pc,
                        &raw mut pv,
                        &raw mut pvs,
                        &raw mut pucf,
                        &raw mut pun,
                        &raw mut pua,
                        &raw mut puc,
                        &raw mut pucat,
                    )
                };
                assert_eq!(ok, 1);
                let rp = proj_coordoperation_get_param(&ctx, &r_op, idx).expect("param");
                assert_eq!(
                    Some(rp.name.clone()),
                    // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                    unsafe { opt_cstr(pn) },
                    "param name on {auth}:{code}[{idx}]"
                );
                // SAFETY: Pointer returned by libproj is valid for lifetime of parent object.
                assert_eq!(Some(rp.auth_name.clone()), unsafe { opt_cstr(pa) });
                // SAFETY: Pointer returned by libproj is valid for lifetime of parent object.
                assert_eq!(Some(rp.code.clone()), unsafe { opt_cstr(pc) });
                assert_close(
                    rp.value,
                    pv,
                    1.0e-11,
                    &format!("{auth}:{code} param[{idx}] value"),
                );
                assert_close(
                    rp.unit_conv_factor,
                    pucf,
                    1.0e-14,
                    &format!("{auth}:{code} param[{idx}] ucf"),
                );
                // SAFETY: Pointer returned by libproj is valid for lifetime of parent object.
                assert_eq!(Some(rp.unit_name.clone()), unsafe { opt_cstr(pun) });
                // SAFETY: Pointer returned by libproj is valid for lifetime of parent object.
                assert_eq!(Some(rp.unit_category.clone()), unsafe { opt_cstr(pucat) });
            }
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.destroy)(c_op) };
        }

        // Compound sub-CRS parity (`5498`)
        if r_type == PjType::CompoundCrs {
            for idx in 0..2 {
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let c_sub = unsafe { (c.crs_sub)(c.ctx, cpj, idx) };
                let r_sub = proj_crs_get_sub_crs(&rpj, usize::try_from(idx).unwrap()).unwrap();
                // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
                let cs_code = unsafe { opt_cstr((c.get_id_code)(c_sub, 0)) };
                assert_eq!(proj_get_id_code(&r_sub, 0), cs_code.as_deref());
                // SAFETY: Libproj handle is non-null and destroyed/freed once.
                unsafe { (c.destroy)(c_sub) };
            }
        }

        // SAFETY: Libproj handle is non-null and destroyed/freed once.
        unsafe { (c.destroy)(cpj) };
    }
}

#[test]
fn parity_ellipsoids_prime_meridians_and_uoms() {
    let c = LibProj::open();
    let ctx = ProjContext::from_db_path(format!("{PROJ_DB_DIR}/proj.db")).expect("open proj.db");

    // Ellipsoids including foot-based `7007` Clarke 1858 and sphere `7059`.
    for code in [
        "7001", "7004", "7007", "7008", "7011", "7019", "7030", "7035", "7059",
    ] {
        let cell = c.create_db("EPSG", code, C_CAT_ELLIPSOID);
        let rell =
            proj_create_from_database(&ctx, "EPSG", code, PjCategory::Ellipsoid, false).unwrap();
        let (mut ca, mut cb, mut ccomp, mut crf) = (0.0, 0.0, 0, 0.0);
        assert_eq!(
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            unsafe {
                (c.ell_params)(
                    c.ctx,
                    cell,
                    &raw mut ca,
                    &raw mut cb,
                    &raw mut ccomp,
                    &raw mut crf,
                )
            },
            1
        );
        let re = proj_ellipsoid_get_parameters(&ctx, &rell).unwrap();
        assert_close(re.semi_major_metre, ca, 1.0e-7, &format!("ell {code} a"));
        assert_close(re.semi_minor_metre, cb, 1.0e-7, &format!("ell {code} b"));
        assert_eq!(re.is_semi_minor_computed, ccomp != 0, "ell {code} computed");
        assert_close(re.inv_flattening, crf, 1.0e-9, &format!("ell {code} rf"));
        // SAFETY: Libproj handle is non-null and destroyed/freed once.
        unsafe { (c.destroy)(cell) };
    }

    // Prime meridians: Greenwich (deg), Lisbon (sexagesimal 9110 -> deg), Paris (grad 9105).
    for code in ["8901", "8902", "8903", "8906", "8909"] {
        let cpm = c.create_db("EPSG", code, C_CAT_PRIME_MERIDIAN);
        let rpm_obj =
            proj_create_from_database(&ctx, "EPSG", code, PjCategory::PrimeMeridian, false)
                .unwrap();
        let (mut clon, mut cucf, mut cname) = (0.0, 0.0, ptr::null());
        assert_eq!(
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            unsafe { (c.pm_params)(c.ctx, cpm, &raw mut clon, &raw mut cucf, &raw mut cname) },
            1
        );
        let rpm = proj_prime_meridian_get_parameters(&ctx, &rpm_obj).unwrap();
        assert_close(rpm.longitude, clon, 1.0e-12, &format!("pm {code} lon"));
        assert_close(
            rpm.unit_conv_factor,
            cucf,
            1.0e-15,
            &format!("pm {code} ucf"),
        );
        assert_eq!(
            Some(rpm.unit_name),
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            unsafe { opt_cstr(cname) },
            "pm {code} unit"
        );
        // SAFETY: Libproj handle is non-null and destroyed/freed once.
        unsafe { (c.destroy)(cpm) };
    }

    // Units of measure including 9107/9108 (degree scale) & failure parity on packed 9110/9111/9115/9121.
    for code in [
        "9001", "9002", "9003", "9005", "9036", "9101", "9102", "9105", "9107", "9108", "9122",
        "9201", "9202", "1029", "1040",
    ] {
        let ca = CString::new("EPSG").unwrap();
        let cc = CString::new(code).unwrap();
        let (mut cn, mut ccf, mut ccat) = (ptr::null(), 0.0, ptr::null());
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let ok = unsafe {
            (c.uom_info)(
                c.ctx,
                ca.as_ptr(),
                cc.as_ptr(),
                &raw mut cn,
                &raw mut ccf,
                &raw mut ccat,
            )
        };
        assert_eq!(ok, 1, "libproj failed uom {code}");
        let ru = proj_uom_get_info_from_database(&ctx, "EPSG", code).unwrap();
        // SAFETY: Pointer returned by libproj is valid for lifetime of parent object.
        assert_eq!(Some(ru.name), unsafe { opt_cstr(cn) }, "uom {code} name");
        assert_close(ru.conv_factor, ccf, 1.0e-15, &format!("uom {code} cf"));
        assert_eq!(
            Some(ru.category),
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            unsafe { opt_cstr(ccat) },
            "uom {code} cat"
        );
    }

    for sexag in ["9110", "9111", "9115", "9121"] {
        let ca = CString::new("EPSG").unwrap();
        let cc = CString::new(sexag).unwrap();
        let (mut cn, mut ccf, mut ccat) = (ptr::null(), 0.0, ptr::null());
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let ok = unsafe {
            (c.uom_info)(
                c.ctx,
                ca.as_ptr(),
                cc.as_ptr(),
                &raw mut cn,
                &raw mut ccf,
                &raw mut ccat,
            )
        };
        assert_eq!(ok, 0, "libproj should reject scalar factor for {sexag}");
        assert!(proj_uom_get_info_from_database(&ctx, "EPSG", sexag).is_err());
    }
}

#[test]
fn parity_crs_to_crs_pipelines_fwd_inv_and_vis() {
    struct PipelineCase {
        src: &'static str,
        dst: &'static str,
        pts: &'static [(f64, f64, f64)],
        xy_tol: f64,
        vis: bool,
    }

    let c = LibProj::open();
    let ctx = ProjContext::from_db_path(format!("{PROJ_DB_DIR}/proj.db")).expect("open proj.db");

    let cases: &[PipelineCase] = &[
        // Geographic (lat, lon) -> UTM 10N (E, N)
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:32610",
            pts: &[(37.7749, -122.4194, 15.0), (45.5152, -122.6784, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // Visualization (lon, lat) -> UTM 10N
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:32610",
            pts: &[(-122.4194, 37.7749, 0.0)],
            xy_tol: 1.0e-4,
            vis: true,
        },
        // NAD83 -> NAD83 UTM 10N
        PipelineCase {
            src: "EPSG:4269",
            dst: "EPSG:26910",
            pts: &[(47.6062, -122.3321, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // OSGB36 -> British National Grid
        PipelineCase {
            src: "EPSG:4277",
            dst: "EPSG:27700",
            pts: &[(51.500_729, -0.124_625, 0.0), (55.953_252, -3.188_267, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // WGS84 -> Web Mercator (3857, deprecated 900913, ESRI:102100, 3785)
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:3857",
            pts: &[(37.7749, -122.4194, 0.0), (-33.8688, 151.2093, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:900913",
            pts: &[(37.7749, -122.4194, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "ESRI:102100",
            pts: &[(37.7749, -122.4194, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:3785",
            pts: &[(37.7749, -122.4194, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // Datum shift OSGB36 -> WGS 84 (Helmert 1314) & OSGB36 -> Web Mercator
        PipelineCase {
            src: "EPSG:4277",
            dst: "EPSG:4326",
            pts: &[(51.5, -1.5, 25.0)],
            xy_tol: 1.0e-8,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4277",
            dst: "EPSG:3857",
            pts: &[(51.5, -1.5, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        // Amersfoort -> WGS 84 (`EPSG:4833` with microradians `9109`) & RD New (`28992`)
        PipelineCase {
            src: "EPSG:4289",
            dst: "EPSG:4326",
            pts: &[(52.155_172_5, 5.387_203_6, 0.0)],
            xy_tol: 1.0e-7,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4289",
            dst: "EPSG:28992",
            pts: &[(52.155_172_5, 5.387_203_6, 0.0)],
            xy_tol: 1.0e-2,
            vis: false,
        },
        // NTF Paris (grads + Paris PM!) -> WGS 84
        PipelineCase {
            src: "EPSG:4807",
            dst: "EPSG:4326",
            pts: &[(54.28, 0.0, 0.0)],
            xy_tol: 1.0e-7,
            vis: false,
        },
        // State Plane NAD83 California zone 3 (ftUS) + sexagesimal DB params
        PipelineCase {
            src: "EPSG:4269",
            dst: "EPSG:2227",
            pts: &[(37.7749, -122.4194, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        // Polar Stereographic Antarctic & NSIDC North
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:3031",
            pts: &[(-75.0, 40.0, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:3413",
            pts: &[(76.0, -50.0, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // RGF93 Lambert-93 & NAD83 Conus Albers & SAD69 Polyconic
        PipelineCase {
            src: "EPSG:4171",
            dst: "EPSG:2154",
            pts: &[(48.8566, 2.3522, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4269",
            dst: "EPSG:5070",
            pts: &[(39.8283, -98.5795, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4291",
            dst: "EPSG:29100",
            pts: &[(-15.79, -47.88, 0.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // Geocentric 4978 & Geographic 3D 4979
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:4978",
            pts: &[(37.7749, -122.4194, 120.0)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:4979",
            pts: &[(37.7749, -122.4194, 120.0)],
            xy_tol: 1.0e-8,
            vis: false,
        },
        // Compound CRS 5498 -> NAD83 UTM 10N
        PipelineCase {
            src: "EPSG:5498",
            dst: "EPSG:26910",
            pts: &[(47.6062, -122.3321, 42.5)],
            xy_tol: 1.0e-4,
            vis: false,
        },
        // Additional projection methods parity
        PipelineCase {
            src: "EPSG:4284",
            dst: "EPSG:3388",
            pts: &[(42.0, 50.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:9547",
            dst: "EPSG:9549",
            pts: &[(45.3, 6.2, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4313",
            dst: "EPSG:31370",
            pts: &[(50.85, 4.35, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:5041",
            pts: &[(85.0, 10.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4179",
            dst: "EPSG:2172",
            pts: &[(53.0, 21.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4258",
            dst: "EPSG:3035",
            pts: &[(50.0, 10.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4269",
            dst: "EPSG:3005",
            pts: &[(54.0, -125.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:6933",
            pts: &[(30.0, 20.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:5527",
            dst: "EPSG:5530",
            pts: &[(-15.0, -47.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4157",
            dst: "EPSG:2066",
            pts: &[(11.2, -60.6, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:4087",
            pts: &[(35.0, 10.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4047",
            dst: "EPSG:4088",
            pts: &[(35.0, 10.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4272",
            dst: "EPSG:27200",
            pts: &[(-41.3, 174.8, 0.0)],
            xy_tol: 1.0e-2,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4269",
            dst: "EPSG:3078",
            pts: &[(44.0, -85.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4150",
            dst: "EPSG:2056",
            pts: &[(46.95, 7.44, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4297",
            dst: "EPSG:8441",
            pts: &[(-18.9, 47.5, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4326",
            dst: "EPSG:27701",
            pts: &[(5.0, 20.0, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "IAU_2015:1000",
            dst: "IAU_2015:1065",
            pts: &[(10.0, 20.0, 0.0)],
            xy_tol: 1.0e-2,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4148",
            dst: "EPSG:2046",
            pts: &[(-22.9, 14.5, 0.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        // Reverse-only Helmert & geocentric DatumBridge parity
        PipelineCase {
            src: "EPSG:6990",
            dst: "EPSG:4326",
            pts: &[(31.78, 35.22, 0.0)],
            xy_tol: 1.0e-7,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:6990",
            dst: "EPSG:4979",
            pts: &[(31.78, 35.22, 0.0)],
            xy_tol: 1.0e-7,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4910",
            dst: "EPSG:4911",
            pts: &[(4_000_000.0, 3_000_000.0, 4_000_000.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4911",
            dst: "EPSG:4910",
            pts: &[(4_000_000.0, 3_000_000.0, 4_000_000.0)],
            xy_tol: 1.0e-3,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4978",
            dst: "EPSG:4978",
            pts: &[(3_900_000.0, -100_000.0, 5_000_000.0)],
            xy_tol: 1.0e-6,
            vis: false,
        },
        PipelineCase {
            src: "EPSG:4978",
            dst: "EPSG:4277",
            pts: &[(3_900_000.0, -100_000.0, 5_000_000.0)],
            xy_tol: 1.0e-7,
            vis: false,
        },
    ];

    for case in cases {
        let cs = CString::new(case.src).unwrap();
        let cd = CString::new(case.dst).unwrap();
        // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
        let raw_cpj = unsafe { (c.crs_to_crs)(c.ctx, cs.as_ptr(), cd.as_ptr(), ptr::null_mut()) };
        assert!(
            !raw_cpj.is_null(),
            "libproj crs_to_crs failed {} -> {}",
            case.src,
            case.dst
        );
        let cpj = if case.vis {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let v = unsafe { (c.norm_vis)(c.ctx, raw_cpj) };
            // SAFETY: Libproj handle is non-null and destroyed/freed once.
            unsafe { (c.destroy)(raw_cpj) };
            v
        } else {
            raw_cpj
        };

        let raw_rpj = proj_create_crs_to_crs(&ctx, case.src, case.dst, None)
            .unwrap_or_else(|e| panic!("rust crs_to_crs failed {} -> {}: {e}", case.src, case.dst));
        let rpj = if case.vis {
            proj_normalize_for_visualization(&ctx, &raw_rpj)
        } else {
            raw_rpj
        };

        for &(x, y, z) in case.pts {
            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_fwd = unsafe { (c.trans)(cpj, PJ_FWD, PjCoord { v: [x, y, z, 0.0] }) };
            let r_fwd = proj_trans(&rpj, PjDirection::Fwd, [x, y, z, 0.0])
                .unwrap_or_else(|e| panic!("rust fwd {} -> {} failed: {e}", case.src, case.dst));
            assert_close(
                r_fwd[0],
                c_fwd.v[0],
                case.xy_tol,
                &format!("{}->{} fwd[0]", case.src, case.dst),
            );
            assert_close(
                r_fwd[1],
                c_fwd.v[1],
                case.xy_tol,
                &format!("{}->{} fwd[1]", case.src, case.dst),
            );
            if (case.dst == "EPSG:4978"
                || case.dst == "EPSG:4979"
                || case.dst == "EPSG:4911"
                || case.dst == "EPSG:4910")
                && case.src != "EPSG:6990"
            {
                assert_close(
                    r_fwd[2],
                    c_fwd.v[2],
                    1.0e-4,
                    &format!("{}->{} fwd[2]", case.src, case.dst),
                );
            }

            // SAFETY: Libproj context, object handles, C strings, and out-pointers are valid for this C API call.
            let c_inv = unsafe { (c.trans)(cpj, PJ_INV, c_fwd) };
            let r_inv = proj_trans(&rpj, PjDirection::Inv, r_fwd)
                .unwrap_or_else(|e| panic!("rust inv {} -> {} failed: {e}", case.src, case.dst));
            let inv_tol = if matches!(
                case.src,
                "EPSG:4326"
                    | "EPSG:4269"
                    | "EPSG:4277"
                    | "EPSG:4289"
                    | "EPSG:4807"
                    | "EPSG:4171"
                    | "EPSG:4291"
                    | "EPSG:5498"
                    | "EPSG:4284"
                    | "EPSG:9547"
                    | "EPSG:4313"
                    | "EPSG:4636"
                    | "EPSG:4179"
                    | "EPSG:4258"
                    | "EPSG:5527"
                    | "EPSG:4157"
                    | "EPSG:4047"
                    | "EPSG:4272"
                    | "EPSG:4150"
                    | "EPSG:4297"
                    | "IAU_2015:1000"
                    | "EPSG:4195"
                    | "EPSG:4148"
                    | "EPSG:6322"
                    | "EPSG:6990"
            ) {
                1.0e-7
            } else if case.src == "EPSG:4978" {
                1.0e-3
            } else {
                case.xy_tol
            };
            assert_close(
                r_inv[0],
                c_inv.v[0],
                inv_tol,
                &format!("{}->{} inv[0]", case.src, case.dst),
            );
            assert_close(
                r_inv[1],
                c_inv.v[1],
                inv_tol,
                &format!("{}->{} inv[1]", case.src, case.dst),
            );
        }

        // SAFETY: Libproj handle is non-null and destroyed/freed once.
        unsafe { (c.destroy)(cpj) };
    }

    // Also test explicit ProjArea filtering on NAD27 -> WGS84 (Europe vs CONUS)
    let area = ProjArea::new(-125.0, 24.0, -66.0, 50.0);
    let _p = proj_create_crs_to_crs(&ctx, "EPSG:4267", "EPSG:4326", Some(&area)).unwrap();
}
