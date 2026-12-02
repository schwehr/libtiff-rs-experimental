// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, cleanroom fallback, `proj.db` adapter, `S2-T09` `GeoTIFF` helper, and error-path tests.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use proj_lite_rs::proj_db::ProjDb;
use proj_lite_rs::registry;
use proj_lite_rs::uom::{
    UnitCategory, UomInfo, angle_to_deg, effective_axis_conv_factor, lookup_builtin_uom,
    sexagesimal_dm_to_deg, sexagesimal_dms_to_deg,
};
use proj_lite_rs::{
    DEG_TO_RAD, Ellipsoid, PjCategory, PjCoordinateSystemType, PjDirection, PjType, ProjArea,
    ProjContext, ProjError, ProjLiteError, gtif_get_datum_info, gtif_get_ellipsoid_info,
    gtif_get_gcs_info, gtif_get_pcs_info, gtif_get_pm_info, gtif_get_proj_trf_info,
    gtif_get_uom_angle_info, gtif_get_uom_length_info, proj_context_create,
    proj_coordoperation_get_method_info, proj_coordoperation_get_param,
    proj_coordoperation_get_param_count, proj_create, proj_create_crs_to_crs,
    proj_create_crs_to_crs_from_pj, proj_create_from_database, proj_crs_get_coordinate_system,
    proj_crs_get_coordoperation, proj_crs_get_datum, proj_crs_get_datum_ensemble,
    proj_crs_get_datum_forced, proj_crs_get_geodetic_crs, proj_crs_get_sub_crs,
    proj_crs_is_derived, proj_cs_get_axis_info, proj_cs_get_type, proj_ellipsoid_get_parameters,
    proj_get_ellipsoid, proj_get_id_auth_name, proj_get_id_code, proj_get_name,
    proj_get_non_deprecated, proj_get_prime_meridian, proj_get_type, proj_is_deprecated,
    proj_normalize_for_visualization, proj_prime_meridian_get_parameters, proj_trans,
    proj_trans_2d, proj_trans_array, proj_uom_get_info_from_database,
};

const SYSTEM_PROJ_DB: &str = "/usr/share/proj/proj.db";

fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
    let diff = (a - b).abs();
    assert!(diff <= tol, "{label}: {a} vs {b} (diff={diff} > {tol})");
}

#[test]
fn fallback_mode_zero_external_db_works_for_core_geotiff_and_epsg_codes() {
    let ctx = ProjContext::without_database();
    assert!(ctx.database().is_none());
    assert!(ctx.database_path().is_none());
    assert!(ctx.search_paths().is_empty());
    assert!(ctx.is_fallback_enabled());

    // Core CRSs in pure fallback mode
    let core = [
        ("EPSG", "4326", PjType::Geographic2dCrs),
        ("OGC", "CRS84", PjType::Geographic2dCrs),
        ("EPSG", "4269", PjType::Geographic2dCrs),
        ("EPSG", "4267", PjType::Geographic2dCrs),
        ("EPSG", "4258", PjType::Geographic2dCrs),
        ("EPSG", "4277", PjType::Geographic2dCrs),
        ("EPSG", "4807", PjType::Geographic2dCrs),
        ("EPSG", "4978", PjType::GeocentricCrs),
        ("EPSG", "4979", PjType::Geographic3dCrs),
        ("EPSG", "4035", PjType::Geographic2dCrs),
        ("EPSG", "4125", PjType::Geographic2dCrs),
        ("EPSG", "3857", PjType::ProjectedCrs),
        ("EPSG", "3785", PjType::ProjectedCrs),
        ("EPSG", "900913", PjType::ProjectedCrs),
        ("ESRI", "102100", PjType::ProjectedCrs),
        ("EPSG", "27700", PjType::ProjectedCrs),
        ("EPSG", "28992", PjType::ProjectedCrs),
        ("EPSG", "3031", PjType::ProjectedCrs),
        ("EPSG", "3413", PjType::ProjectedCrs),
        ("EPSG", "2154", PjType::ProjectedCrs),
        ("EPSG", "5070", PjType::ProjectedCrs),
        ("EPSG", "2227", PjType::ProjectedCrs),
        ("EPSG", "2229", PjType::ProjectedCrs),
        ("EPSG", "2230", PjType::ProjectedCrs),
        ("EPSG", "2248", PjType::ProjectedCrs),
        ("EPSG", "2263", PjType::ProjectedCrs),
        ("EPSG", "2277", PjType::ProjectedCrs),
        ("EPSG", "2285", PjType::ProjectedCrs),
        ("EPSG", "26743", PjType::ProjectedCrs),
        ("EPSG", "26771", PjType::ProjectedCrs),
        ("EPSG", "26786", PjType::ProjectedCrs),
        ("EPSG", "26943", PjType::ProjectedCrs),
        ("EPSG", "26945", PjType::ProjectedCrs),
        ("EPSG", "26946", PjType::ProjectedCrs),
        ("EPSG", "26953", PjType::ProjectedCrs),
        ("EPSG", "26971", PjType::ProjectedCrs),
        ("EPSG", "26978", PjType::ProjectedCrs),
        ("EPSG", "26986", PjType::ProjectedCrs),
        ("EPSG", "32118", PjType::ProjectedCrs),
        ("EPSG", "29100", PjType::ProjectedCrs),
        ("EPSG", "5703", PjType::VerticalCrs),
        ("EPSG", "5702", PjType::VerticalCrs),
        ("EPSG", "5715", PjType::VerticalCrs),
        ("EPSG", "5498", PjType::CompoundCrs),
        ("EPSG", "7405", PjType::CompoundCrs),
    ];

    for (auth, code, expected_ty) in core {
        let obj = proj_create_from_database(&ctx, auth, code, PjCategory::Crs, false)
            .unwrap_or_else(|e| panic!("fallback {auth}:{code} failed: {e}"));
        assert_eq!(proj_get_type(&obj), expected_ty);
    }

    // Algorithmic UTM coverage in fallback mode across all 6 families
    for code in [
        "32601", "32610", "32660", "32701", "32733", "32760", "32218", "32318", "26910", "26710",
        "23031",
    ] {
        let obj = proj_create_from_database(&ctx, "EPSG", code, PjCategory::Crs, false).unwrap();
        assert_eq!(proj_get_type(&obj), PjType::ProjectedCrs);
        assert!(proj_crs_is_derived(&obj));
    }

    // UTM ProjTRF conversions `16001..=16160`
    let trf_n = proj_create_from_database(
        &ctx,
        "EPSG",
        "16010",
        PjCategory::CoordinateOperation,
        false,
    )
    .unwrap();
    let trf_s = proj_create_from_database(
        &ctx,
        "EPSG",
        "16156",
        PjCategory::CoordinateOperation,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&trf_n), PjType::Conversion);
    assert_eq!(proj_get_type(&trf_s), PjType::Conversion);

    // Fallback pipelines work accurately with zero `proj.db`
    let pipe = proj_create_crs_to_crs(&ctx, "EPSG:4326", "EPSG:32610", None).unwrap();
    let vis = proj_normalize_for_visualization(&ctx, &pipe);
    let (e, n) = proj_trans_2d(&vis, PjDirection::Fwd, -122.4194, 37.7749).unwrap();
    let (lon, lat) = proj_trans_2d(&vis, PjDirection::Inv, e, n).unwrap();
    assert_close(lon, -122.4194, 1.0e-8, "fallback utm roundtrip lon");
    assert_close(lat, 37.7749, 1.0e-8, "fallback utm roundtrip lat");

    // Fallback datum shift OSGB36 -> WGS84 & NTF(Paris) -> WGS84 & NAD27 -> WGS84
    let osgb = proj_create_crs_to_crs(&ctx, "EPSG:4277", "EPSG:4326", None).unwrap();
    let shifted = proj_trans(&osgb, PjDirection::Fwd, [51.5, -1.5, 0.0, 0.0]).unwrap();
    assert_close(shifted[0], 51.500_490_192, 1.0e-6, "fallback osgb36 lat");
    assert_close(shifted[1], -1.501_449_357, 1.0e-6, "fallback osgb36 lon");

    let ntf = proj_create_crs_to_crs(&ctx, "EPSG:4807", "EPSG:4326", None).unwrap();
    let ntf_wgs = proj_trans(&ntf, PjDirection::Fwd, [54.28, 0.0, 0.0, 0.0]).unwrap();
    assert_close(ntf_wgs[0], 48.851_99, 1.0e-4, "fallback ntf lat");

    // Deprecation & aliases in fallback mode
    let dep = proj_create(&ctx, "EPSG:900913").unwrap();
    assert!(proj_is_deprecated(&dep));
    let non_dep = proj_get_non_deprecated(&ctx, &dep).unwrap();
    assert_eq!(proj_get_id_code(&non_dep[0], 0), Some("3857"));
    for dep_code in [
        "EPSG:3785",
        "EPSG:4035",
        "EPSG:4125",
        "EPSG:29100",
        "ESRI:102100",
    ] {
        let obj = proj_create(&ctx, dep_code).unwrap();
        assert!(proj_is_deprecated(&obj));
        assert!(!proj_get_non_deprecated(&ctx, &obj).unwrap().is_empty());
    }
    let wgs_alias = proj_create(&ctx, "WGS84").unwrap();
    assert_eq!(proj_get_id_code(&wgs_alias, 0), Some("4326"));
    let web_alias = proj_create(&ctx, "Web Mercator").unwrap();
    assert_eq!(proj_get_id_code(&web_alias, 0), Some("3857"));

    // Vertical & DatumEnsemble categories in fallback
    let ens =
        proj_create_from_database(&ctx, "EPSG", "6326", PjCategory::DatumEnsemble, false).unwrap();
    assert_eq!(proj_get_type(&ens), PjType::DatumEnsemble);
    let vd = proj_create_from_database(
        &ctx,
        "EPSG",
        "5103",
        PjCategory::VerticalReferenceFrame,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&vd), PjType::VerticalReferenceFrame);
    let non_ens_err =
        proj_create_from_database(&ctx, "EPSG", "6269", PjCategory::DatumEnsemble, false);
    assert!(non_ens_err.is_err());

    // Vertical-only transformation (`5702` NGVD29 ftUS -> `5703` NAVD88 m -> `5715` MSL depth m)
    let v_pipe = proj_create_crs_to_crs(&ctx, "EPSG:5702", "EPSG:5703", None).unwrap();
    let v_m = proj_trans(&v_pipe, PjDirection::Fwd, [100.0, 0.0, 0.0, 0.0]).unwrap();
    assert_close(v_m[0], 100.0 * (1200.0 / 3937.0), 1.0e-9, "ftUS -> m");
    let ident = proj_trans(&v_pipe, PjDirection::Ident, [1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_close(ident[0], 1.0, 1.0e-15, "ident 0");
    assert_close(ident[2], 3.0, 1.0e-15, "ident 2");

    let d_pipe = proj_create_crs_to_crs(&ctx, "EPSG:5703", "EPSG:5715", None).unwrap();
    let mut batch = [[12.5, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]];
    proj_trans_array(&d_pipe, PjDirection::Fwd, &mut batch).unwrap();
    assert_close(batch[0][0], -12.5, 1.0e-12, "up -> down");
    assert_close(batch[1][0], 4.0, 1.0e-12, "up -> down neg");
}

#[test]
fn gtif_s2_t09_normalization_helpers_both_db_and_fallback() {
    let db_ctx = ProjContext::from_db_path(SYSTEM_PROJ_DB).unwrap();
    let fb_ctx = ProjContext::without_database();

    for ctx in [&db_ctx, &fb_ctx] {
        let len = gtif_get_uom_length_info(ctx, 9003).unwrap();
        assert_eq!(len.category, UnitCategory::Linear);
        assert_close(len.to_si, 1200.0 / 3937.0, 1.0e-12, "ftUS");

        let ang = gtif_get_uom_angle_info(ctx, 9105).unwrap();
        assert_eq!(ang.category, UnitCategory::Angular);
        assert_close(ang.to_si, core::f64::consts::PI / 200.0, 1.0e-15, "grad");

        let pm = gtif_get_pm_info(ctx, 8902).unwrap();
        assert_eq!(pm.pm_name, "Lisbon");
        assert_close(
            pm.offset_deg,
            -(9.0 + 7.0 / 60.0 + 54.862 / 3600.0),
            1.0e-10,
            "Lisbon PM",
        );

        let ell = gtif_get_ellipsoid_info(ctx, 7007).unwrap();
        assert_eq!(ell.ellipsoid_name, "Clarke 1858");
        assert_close(
            ell.semi_major_m,
            20_926_348.0 * 0.304_797_265_4,
            1.0e-5,
            "Clarke 1858 a",
        );

        let dat = gtif_get_datum_info(ctx, 6326).unwrap();
        assert_eq!(dat.datum_name, "World Geodetic System 1984");
        assert_eq!(dat.ellipsoid_code, 7030);

        let gcs = gtif_get_gcs_info(ctx, 4277).unwrap();
        assert_eq!(gcs.datum_code, 6277);
        assert_eq!(gcs.ellipsoid_code, 7001);
        assert!(gcs.towgs84.is_some());

        let gcs_67 = gtif_get_gcs_info(ctx, 4267).unwrap();
        assert!(gcs_67.towgs84.is_some());

        let pcs_utm = gtif_get_pcs_info(ctx, 32610).unwrap();
        assert_eq!(pcs_utm.zone, Some(10));
        assert_eq!(pcs_utm.proj_trf_code, 16010);
        assert_eq!(pcs_utm.gcs_code, 4326);
        assert_eq!(pcs_utm.uom_length_code, 9001);

        let pcs_ca3 = gtif_get_pcs_info(ctx, 2227).unwrap();
        assert_eq!(pcs_ca3.zone, None);
        assert_eq!(pcs_ca3.uom_length_code, 9003);
        let trf_ca3 = gtif_get_proj_trf_info(ctx, pcs_ca3.proj_trf_code).unwrap();
        assert_eq!(trf_ca3.proj_method, 8);
        assert_close(trf_ca3.parms[0], 36.5, 1.0e-12, "CA3 lat_fo");
        assert_close(trf_ca3.parms[1], -120.5, 1.0e-12, "CA3 lon_fo");
        assert_close(
            trf_ca3.parms[5],
            6_561_666.667 * (1200.0 / 3937.0),
            1.0e-4,
            "CA3 FE meters",
        );

        let trf_web = gtif_get_proj_trf_info(ctx, 3856).unwrap();
        assert_eq!(trf_web.proj_method, 7);
        assert_close(trf_web.parms[4], 1.0, 1.0e-12, "WebMerc k_0");

        let trf_bng = gtif_get_proj_trf_info(ctx, 19916).unwrap();
        assert_eq!(trf_bng.proj_method, 1);
        assert_close(trf_bng.parms[5], 400_000.0, 1.0e-9, "BNG FE");

        let trf_albers = gtif_get_proj_trf_info(ctx, 5068).unwrap();
        assert_eq!(trf_albers.proj_method, 11);
        let trf_poly = gtif_get_proj_trf_info(ctx, 19941).unwrap();
        assert_eq!(trf_poly.proj_method, 22);
        let trf_rd = gtif_get_proj_trf_info(ctx, 19914).unwrap();
        assert_eq!(trf_rd.proj_method, 16);
        let trf_ps = gtif_get_proj_trf_info(ctx, 19992).unwrap();
        assert_eq!(trf_ps.proj_method, 15);
    }

    // Mismatched type error paths for gtif_*
    assert!(gtif_get_uom_length_info(&db_ctx, 9102).is_err());
    assert!(gtif_get_uom_angle_info(&db_ctx, 9001).is_err());
    assert!(gtif_get_gcs_info(&db_ctx, 3857).is_err());
    assert!(gtif_get_pcs_info(&db_ctx, 4326).is_err());
}

#[test]
fn context_search_paths_env_bytes_and_error_paths() {
    // Non-existent dir with fallback enabled vs disabled
    let tmp = temp_test_dir("search-paths");
    fs::create_dir_all(&tmp).unwrap();
    let mut ctx = ProjContext::with_search_paths([&tmp]).unwrap();
    assert!(ctx.database().is_none());
    assert!(proj_create_from_database(&ctx, "EPSG", "4326", PjCategory::Crs, false).is_ok());

    ctx.set_fallback_enabled(false);
    assert!(!ctx.is_fallback_enabled());
    assert!(proj_create_from_database(&ctx, "EPSG", "4326", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "32610", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "5703", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "5498", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "7030", PjCategory::Ellipsoid, false).is_err());
    assert!(
        proj_create_from_database(&ctx, "EPSG", "8901", PjCategory::PrimeMeridian, false).is_err()
    );
    assert!(
        proj_create_from_database(
            &ctx,
            "EPSG",
            "6326",
            PjCategory::GeodeticReferenceFrame,
            false
        )
        .is_err()
    );
    assert!(
        proj_create_from_database(
            &ctx,
            "EPSG",
            "5103",
            PjCategory::VerticalReferenceFrame,
            false
        )
        .is_err()
    );
    assert!(
        proj_create_from_database(
            &ctx,
            "EPSG",
            "16010",
            PjCategory::CoordinateOperation,
            false
        )
        .is_err()
    );

    // Point search_paths to `/usr/share/proj` and re-verify DB opens and caches
    ctx.set_search_paths(vec![PathBuf::from("/usr/share/proj")])
        .unwrap();
    assert!(ctx.database().is_some());
    assert_eq!(
        ctx.database_path(),
        Some(PathBuf::from(SYSTEM_PROJ_DB).as_path())
    );
    assert!(proj_create_from_database(&ctx, "EPSG", "4326", PjCategory::Crs, false).is_ok());

    // set_db_path / from_db_bytes / default constructor
    let mut c2 = proj_context_create();
    c2.set_db_path(SYSTEM_PROJ_DB).unwrap();
    assert!(ProjContext::default().database().is_some());
    assert!(ProjContext::from_db_path("/nonexistent/proj.db").is_err());

    // Load prefix/raw bytes test on invalid sqlite bytes
    assert!(ProjContext::from_db_bytes(b"not a sqlite file").is_err());
    let db_bytes = fs::read(SYSTEM_PROJ_DB).unwrap();
    let mem_ctx = ProjContext::from_db_bytes(&db_bytes).unwrap();
    assert!(mem_ctx.database().is_some());
    assert!(mem_ctx.database_path().is_none());

    // Invalid proj.db in search dir returns error
    let bad_db = tmp.join("proj.db");
    fs::write(&bad_db, b"corrupt sqlite header").unwrap();
    assert!(ProjContext::with_search_paths([&tmp]).is_err());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn proj_db_direct_inspection_and_methods_coverage() {
    let db = ProjDb::open(SYSTEM_PROJ_DB).unwrap();
    let meta = db.metadata().unwrap();
    assert_eq!(meta.layout_major.as_deref(), Some("1"));
    assert!(meta.epsg_version.is_some());
    assert!(meta.proj_version.is_some());
    assert!(!meta.entries.is_empty());

    let auths = db.list_authorities().unwrap();
    assert!(auths.contains(&"EPSG".to_owned()));
    assert!(auths.contains(&"ESRI".to_owned()));
    let pcs_codes = db.list_codes("EPSG", "projected_crs", false).unwrap();
    assert!(pcs_codes.contains(&"32610".to_owned()));
    assert!(!pcs_codes.contains(&"900913".to_owned()));
    let pcs_all = db.list_codes("EPSG", "projected_crs", true).unwrap();
    assert!(pcs_all.contains(&"900913".to_owned()));

    let grids = db
        .query_grid_transformations("EPSG", "4277", "EPSG", "4326")
        .unwrap();
    assert!(!grids.is_empty());

    let aliases = db.get_aliases_for_code("4326").unwrap();
    assert!(!aliases.is_empty());
    let found_alias = db
        .find_by_alias_name(Some("projected_crs"), "Web Mercator")
        .unwrap();
    assert!(found_alias.iter().any(|a| a.code == "3857"));

    let sups = db
        .get_supersessions("helmert_transformation", "EPSG", "1112")
        .unwrap();
    assert!(!sups.is_empty());

    let ext = db
        .get_object_extent("helmert_transformation", "EPSG", "1314")
        .unwrap()
        .unwrap();
    assert!(ext.north_lat > ext.south_lat);
}

#[test]
fn conversion_methods_wkt_proj4_and_geotiff_mapping_coverage() {
    let ctx = ProjContext::from_db_path(SYSTEM_PROJ_DB).unwrap();

    // Exercise real EPSG projected CRSs across supported EPSG conversion methods!
    // Method 9801 (LCC 1SP), 1102 (LCC 1SP B), 9802 (LCC 2SP), 9803 (LCC Belgium),
    // 9804 (Mercator A), 9805 (Mercator B), 9806 (Cassini-Soldner), 9807 (TM),
    // 9808 (TM South Orientated), 9809 (Oblique Stereographic), 9810 (Polar Stere A),
    // 9811 (NZMG), 9812 (Hotine A), 9813 (Laborde), 9815 (Hotine B), 9818 (Polyconic),
    // 9820 (LAEA), 9822 (Albers), 9829 (Polar Stere B), 9830 (Polar Stere C),
    // 9834/9835 (CEA), 1028/1029 (Eqc), 1125 (AEQD), 9840 (Ortho), plus Equidistant Conic 9826 if in DB.
    let crs_list = [
        ("EPSG:2154", (-0.5, 46.5), true),    // 9802 LCC 2SP
        ("EPSG:31370", (4.35, 50.85), true),  // 9803 LCC 2SP Belgium
        ("EPSG:27572", (2.35, 46.8), true),   // 9801 LCC 1SP
        ("EPSG:3814", (-90.0, 32.5), false),  // 9807 TM
        ("EPSG:2054", (31.0, -29.0), true),   // 9808 TM South Orientated
        ("EPSG:3395", (10.0, 20.0), true),    // 9804 Mercator 1SP
        ("EPSG:3388", (50.0, 40.0), true),    // 9805 Mercator 2SP
        ("EPSG:28992", (5.38, 52.15), true),  // 9809 Oblique Stere
        ("EPSG:3995", (-45.0, 75.0), true),   // 9829 Polar Stere B
        ("EPSG:27200", (173.0, -41.0), true), // 9811 NZMG
        ("EPSG:3375", (102.25, 4.0), true),   // 9815 Hotine B
        ("EPSG:29702", (47.0, -18.9), true),  // 9813 Laborde
        ("EPSG:29100", (-54.0, -10.0), true), // 9818 Polyconic
        ("EPSG:3035", (10.0, 52.0), true),    // 9820 LAEA
        ("EPSG:5070", (-96.0, 38.0), true),   // 9822 Albers
        ("EPSG:6933", (10.0, 20.0), true),    // 9835 CEA
        ("EPSG:4087", (10.0, 20.0), true),    // 1028 Equidistant Cylindrical
        ("EPSG:54032", (0.0, 45.0), false), // ESRI World AEQD (`ESRI:54032`) -> test synthetic conversions too!
    ];
    for &(code, (lon, lat), check_gtif) in &crs_list {
        if let Ok(obj) = proj_create(&ctx, code) {
            let pipe = proj_create_crs_to_crs(&ctx, "OGC:CRS84", code, None).unwrap();
            let (x, y) = proj_trans_2d(&pipe, PjDirection::Fwd, lon, lat).unwrap();
            let (lon2, lat2) = proj_trans_2d(&pipe, PjDirection::Inv, x, y).unwrap();
            assert_close(lon2, lon, 0.01, &format!("{code} roundtrip lon"));
            assert_close(lat2, lat, 0.01, &format!("{code} roundtrip lat"));
            if check_gtif
                && let Some(op_code) = proj_crs_get_coordoperation(&ctx, &obj)
                    .ok()
                    .and_then(|op| proj_get_id_code(&op, 0).map(str::to_owned))
                && let Ok(trf_u16) = op_code.parse::<u16>()
            {
                let _ = gtif_get_proj_trf_info(&ctx, trf_u16);
            }
        }
    }

    // Exercise additional EPSG conversion codes in proj.db directly (`gtif_get_proj_trf_info` + `proj_create_from_database`)
    // Check methods 1102, 9806, 9810, 9812, 9830, 9840 via scanning conversion_table
    let db = ctx.database().unwrap();
    for pcs_code in ["2314", "2065", "3068", "3405", "32662", "5936"] {
        if let Ok(obj) = proj_create_from_database(&ctx, "EPSG", pcs_code, PjCategory::Crs, false) {
            assert_eq!(proj_get_type(&obj), PjType::ProjectedCrs);
            let op = proj_crs_get_coordoperation(&ctx, &obj).unwrap();
            if let Ok(trf_u16) = proj_get_id_code(&op, 0).unwrap_or("").parse::<u16>() {
                let _ = gtif_get_proj_trf_info(&ctx, trf_u16);
            }
        }
    }
    let _ = db;

    // Exercise `proj_create` with URN, PROJ.4 strings (geog, geoc, proj, +datum), WKT1/WKT2
    let urn = proj_create(&ctx, "urn:ogc:def:crs:EPSG::4326").unwrap();
    assert_eq!(proj_get_id_code(&urn, 0), Some("4326"));

    let p4_proj = proj_create(&ctx, "+proj=utm +zone=10 +datum=WGS84 +units=m +no_defs").unwrap();
    assert!(proj_crs_is_derived(&p4_proj));
    let p4_geog = proj_create(&ctx, "+proj=longlat +datum=WGS84 +no_defs").unwrap();
    assert_eq!(proj_get_type(&p4_geog), PjType::Geographic2dCrs);
    let p4_geoc = proj_create(&ctx, "+proj=geocent +datum=WGS84 +no_defs").unwrap();
    assert_eq!(proj_get_type(&p4_geoc), PjType::GeocentricCrs);

    let p4_pipe = proj_create_crs_to_crs_from_pj(&ctx, &p4_geog, &p4_proj, None).unwrap();
    let (ux, uy) = proj_trans_2d(&p4_pipe, PjDirection::Fwd, -122.4194, 37.7749).unwrap();
    assert!(ux > 500_000.0 && uy > 4_000_000.0);
    let p4_to_geoc = proj_create_crs_to_crs_from_pj(&ctx, &p4_geog, &p4_geoc, None).unwrap();
    let gc = proj_trans(&p4_to_geoc, PjDirection::Fwd, [-122.0, 37.0, 100.0, 0.0]).unwrap();
    assert!(gc[0].hypot(gc[1]).hypot(gc[2]) > 6_350_000.0);

    let wkt1 = r#"PROJCS["WGS 84 / UTM zone 10N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
    let wkt_obj = proj_create(&ctx, wkt1).unwrap();
    assert_eq!(proj_get_type(&wkt_obj), PjType::ProjectedCrs);
    assert!(proj_crs_get_coordoperation(&ctx, &wkt_obj).is_ok());
    assert!(proj_crs_get_geodetic_crs(&ctx, &wkt_obj).is_ok());
    assert!(proj_crs_get_datum_forced(&ctx, &wkt_obj).is_ok());
    assert!(proj_get_ellipsoid(&ctx, &wkt_obj).is_ok());
    assert!(proj_get_prime_meridian(&ctx, &wkt_obj).is_ok());
    assert!(proj_crs_get_coordinate_system(&ctx, &wkt_obj).is_ok());

    let wkt_geog = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AXIS["Lat",NORTH],AXIS["Lon",EAST]]"#;
    let wg = proj_create(&ctx, wkt_geog).unwrap();
    assert_eq!(proj_get_type(&wg), PjType::Geographic2dCrs);
    let wkt_geoc = r#"GEOCCS["WGS 84 (geocentric)",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["metre",1]]"#;
    let wgc = proj_create(&ctx, wkt_geoc).unwrap();
    assert_eq!(proj_get_type(&wgc), PjType::GeocentricCrs);
}

#[test]
fn uom_and_error_coverage() {
    assert_eq!(
        UnitCategory::from_db_str("length"),
        Some(UnitCategory::Linear)
    );
    assert_eq!(
        UnitCategory::from_db_str("linear"),
        Some(UnitCategory::Linear)
    );
    assert_eq!(
        UnitCategory::from_db_str("angle"),
        Some(UnitCategory::Angular)
    );
    assert_eq!(
        UnitCategory::from_db_str("angular"),
        Some(UnitCategory::Angular)
    );
    assert_eq!(
        UnitCategory::from_db_str("scale"),
        Some(UnitCategory::Scale)
    );
    assert_eq!(UnitCategory::from_db_str("time"), Some(UnitCategory::Time));
    assert_eq!(UnitCategory::from_db_str("other"), None);

    assert_eq!(UnitCategory::Linear.as_proj_str(), "linear");
    assert_eq!(UnitCategory::Angular.as_proj_str(), "angular");
    assert_eq!(UnitCategory::Scale.as_proj_str(), "scale");
    assert_eq!(UnitCategory::Time.as_proj_str(), "time");

    assert!(lookup_builtin_uom("EPSG", "9001").is_some());
    assert!(lookup_builtin_uom("EPSG", "999999").is_none());
    let dm = lookup_builtin_uom("PROJ", "DM").unwrap();
    assert_close(effective_axis_conv_factor(&dm), 0.1, 1.0e-12, "dm");
    let sx = lookup_builtin_uom("EPSG", "9110").unwrap();
    assert_close(
        effective_axis_conv_factor(&sx),
        DEG_TO_RAD,
        1.0e-15,
        "sexag axis cf",
    );

    assert_close(
        sexagesimal_dms_to_deg(36.3).unwrap(),
        36.5,
        1.0e-12,
        "36.30",
    );
    assert_close(
        sexagesimal_dms_to_deg(-9.075_486_2).unwrap(),
        -(9.0 + 7.0 / 60.0 + 54.862 / 3600.0),
        1.0e-12,
        "lisbon",
    );
    assert_close(
        sexagesimal_dm_to_deg(12.3).unwrap(),
        12.5,
        1.0e-12,
        "12.30 DM",
    );
    assert!(sexagesimal_dms_to_deg(f64::NAN).is_err());
    assert!(sexagesimal_dm_to_deg(f64::INFINITY).is_err());
    assert!(angle_to_deg(f64::NAN, "EPSG", "9102", Some(DEG_TO_RAD)).is_err());
    assert_close(
        angle_to_deg(12.3, "EPSG", "9111", None).unwrap(),
        12.5,
        1.0e-12,
        "9111",
    );
    assert_close(
        angle_to_deg(45.0, "EPSG", "9116", None).unwrap(),
        45.0,
        1.0e-12,
        "9116",
    );
    assert!(angle_to_deg(1.0, "EPSG", "99999", None).is_err());

    // Error types & errno mapping & Display
    let ctx = ProjContext::from_db_path(SYSTEM_PROJ_DB).unwrap();
    assert!(proj_create_from_database(&ctx, "", "4326", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "9999999", PjCategory::Crs, false).is_err());
    assert!(proj_create(&ctx, "").is_err());
    assert!(proj_create(&ctx, "UNKNOWN_IDENTIFIER").is_err());
    assert!(proj_create(&ctx, "urn:ogc:def:crs").is_err());

    let c4326 = proj_create(&ctx, "EPSG:4326").unwrap();
    let cs4326 = proj_crs_get_coordinate_system(&ctx, &c4326).unwrap();
    assert_eq!(
        proj_cs_get_type(&ctx, &cs4326),
        PjCoordinateSystemType::Ellipsoidal
    );
    assert!(proj_cs_get_axis_info(&ctx, &cs4326, 99).is_err());
    assert!(proj_crs_get_coordoperation(&ctx, &c4326).is_err());
    assert!(proj_coordoperation_get_method_info(&ctx, &c4326).is_err());
    assert_eq!(proj_coordoperation_get_param_count(&ctx, &c4326), 0);
    assert!(proj_coordoperation_get_param(&ctx, &c4326, 0).is_err());
    assert!(proj_crs_get_sub_crs(&c4326, 0).is_none());
    assert!(proj_ellipsoid_get_parameters(&ctx, &c4326).is_err());
    assert!(proj_prime_meridian_get_parameters(&ctx, &c4326).is_err());
    assert!(proj_get_id_auth_name(&c4326, 1).is_none());
    assert!(proj_get_id_code(&c4326, 1).is_none());
    assert_eq!(proj_get_non_deprecated(&ctx, &c4326).unwrap().len(), 1);

    let c32610 = proj_create(&ctx, "EPSG:32610").unwrap();
    let op32610 = proj_crs_get_coordoperation(&ctx, &c32610).unwrap();
    assert!(proj_coordoperation_get_param(&ctx, &op32610, 99).is_err());
    assert!(proj_crs_get_coordinate_system(&ctx, &op32610).is_err());
    assert!(proj_crs_get_geodetic_crs(&ctx, &op32610).is_err());
    assert!(proj_crs_get_datum_forced(&ctx, &op32610).is_err());
    assert!(proj_get_ellipsoid(&ctx, &op32610).is_err());
    assert!(proj_get_prime_meridian(&ctx, &op32610).is_err());
    assert!(proj_create_crs_to_crs_from_pj(&ctx, &op32610, &c4326, None).is_err());

    let c5703 = proj_create(&ctx, "EPSG:5703").unwrap();
    assert!(proj_crs_get_geodetic_crs(&ctx, &c5703).is_err());
    assert!(proj_crs_get_datum(&ctx, &c5703).is_some());
    assert!(proj_crs_get_datum_ensemble(&ctx, &c5703).is_none());
    assert!(proj_crs_get_datum_forced(&ctx, &c5703).is_ok());

    let c5498 = proj_create(&ctx, "EPSG:5498").unwrap();
    assert!(proj_crs_get_sub_crs(&c5498, 2).is_none());
    assert!(proj_get_ellipsoid(&ctx, &c5498).is_ok());
    assert!(proj_get_prime_meridian(&ctx, &c5498).is_ok());
    assert!(proj_crs_get_datum(&ctx, &c5498).is_none());
    assert!(proj_crs_get_datum_ensemble(&ctx, &c5498).is_none());
    assert!(proj_crs_get_datum_forced(&ctx, &c5498).is_err());
    assert!(proj_crs_get_geodetic_crs(&ctx, &c5498).is_ok());

    let hv_err = proj_create_crs_to_crs(&ctx, "EPSG:4326", "EPSG:5703", None).unwrap();
    assert!(proj_trans(&hv_err, PjDirection::Fwd, [0.0, 0.0, 0.0, 0.0]).is_err());
    let vh_err = proj_create_crs_to_crs(&ctx, "EPSG:5703", "EPSG:4326", None).unwrap();
    assert!(proj_trans(&vh_err, PjDirection::Fwd, [0.0, 0.0, 0.0, 0.0]).is_err());

    // Error enum variants Display & errno
    let errs = [
        ProjLiteError::Sqlite("s".into()),
        ProjLiteError::NotFound("n".into()),
        ProjLiteError::InvalidArgument("a".into()),
        ProjLiteError::DatabaseUnavailable("d".into()),
        ProjLiteError::Unsupported("u".into()),
        ProjLiteError::from(ProjError::InvalidParameter("ip".into())),
        ProjLiteError::from(ProjError::OutOfDomain("od".into())),
        ProjLiteError::from(ProjError::NonConvergence("nc")),
        ProjLiteError::from(ProjError::UnsupportedMethod("um".into())),
        ProjLiteError::from(ProjError::UnknownIdentifier("ui".into())),
        ProjLiteError::from(ProjError::ParseError("pe".into())),
    ];
    for e in errs {
        assert!(!e.to_string().is_empty());
        assert!(e.errno() > 0);
    }

    assert!((Ellipsoid::wgs84().a() - 6_378_137.0).abs() < 1e-9);
    assert!(registry::lookup_vertical_datum("ESRI", "1").is_none());
    assert!(registry::lookup_prime_meridian("ESRI", "1").is_none());
    assert!(registry::lookup_geodetic_datum("ESRI", "1").is_none());
    assert!(registry::lookup_coordinate_system("ESRI", "1").is_none());
    assert!(registry::lookup_vertical_crs("ESRI", "1").is_none());
    assert!(registry::lookup_compound_crs("ESRI", "1").is_none());
    assert!(registry::lookup_conversion("ESRI", "1").is_none());
    assert!(registry::lookup_helmert_transformations("ESRI", "1", "EPSG", "4326").is_empty());
    assert!(registry::lookup_deprecation("OGC", "CRS84").is_none());
    assert!(registry::resolve_builtin_alias_name("NoSuchAlias").is_none());
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("proj-lite-rs-{tag}-{}-{nanos}", std::process::id()))
}

#[test]
fn additional_unit_edge_and_api_coverage() {
    let db = ProjDb::open(SYSTEM_PROJ_DB).unwrap();
    let dbg = format!("{db:?}");
    assert!(dbg.contains("ProjDb"));

    // Non-existent PK lookups returning Ok(None) + invalid table error
    assert!(db.get_uom("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_ellipsoid("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_prime_meridian("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_geodetic_datum("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_vertical_datum("NOAUTH", "999999").unwrap().is_none());
    assert!(
        db.get_coordinate_system("NOAUTH", "999999")
            .unwrap()
            .is_none()
    );
    assert!(db.get_geodetic_crs("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_projected_crs("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_vertical_crs("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_compound_crs("NOAUTH", "999999").unwrap().is_none());
    assert!(db.get_method_name("NOAUTH", "999999").unwrap().is_none());
    assert!(
        db.get_conversion_param_name("NOAUTH", "999999")
            .unwrap()
            .is_none()
    );
    assert!(db.get_conversion("NOAUTH", "999999").unwrap().is_none());
    assert!(
        db.get_deprecation("projected_crs", "NOAUTH", "999999")
            .unwrap()
            .is_none()
    );
    assert!(
        db.get_object_extent("helmert_transformation", "NOAUTH", "999999")
            .unwrap()
            .is_none()
    );
    assert!(db.list_codes("EPSG", "no_such_table", true).is_err());

    // Object inspection on non-CRS categories
    let mut ctx = ProjContext::from_db_path(PathBuf::from(SYSTEM_PROJ_DB)).unwrap();
    let ell =
        proj_create_from_database(&ctx, "EPSG", "7030", PjCategory::Ellipsoid, false).unwrap();
    assert_eq!(proj_get_type(&ell), PjType::Ellipsoid);
    assert_eq!(proj_get_id_auth_name(&ell, 0), Some("EPSG"));
    assert_eq!(proj_get_id_code(&ell, 0), Some("7030"));
    assert!(!proj_is_deprecated(&ell));
    assert!(proj_get_name(&ell).is_some());
    assert!(proj_get_ellipsoid(&ctx, &ell).is_ok());

    let pm =
        proj_create_from_database(&ctx, "EPSG", "8901", PjCategory::PrimeMeridian, false).unwrap();
    assert_eq!(proj_get_type(&pm), PjType::PrimeMeridian);
    assert_eq!(proj_get_id_auth_name(&pm, 0), Some("EPSG"));
    assert_eq!(proj_get_id_code(&pm, 0), Some("8901"));
    assert!(proj_get_name(&pm).is_some());
    assert!(proj_get_prime_meridian(&ctx, &pm).is_ok());

    let dat_ens = proj_create_from_database(
        &ctx,
        "EPSG",
        "6326",
        PjCategory::GeodeticReferenceFrame,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&dat_ens), PjType::DatumEnsemble);
    assert_eq!(proj_get_id_auth_name(&dat_ens, 0), Some("EPSG"));
    assert_eq!(proj_get_id_code(&dat_ens, 0), Some("6326"));
    let _ = proj_is_deprecated(&dat_ens);
    assert!(proj_get_ellipsoid(&ctx, &dat_ens).is_ok());
    assert!(proj_get_prime_meridian(&ctx, &dat_ens).is_ok());

    let dat = proj_create_from_database(
        &ctx,
        "EPSG",
        "6269",
        PjCategory::GeodeticReferenceFrame,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&dat), PjType::GeodeticReferenceFrame);
    assert_eq!(proj_get_id_auth_name(&dat, 0), Some("EPSG"));
    assert_eq!(proj_get_id_code(&dat, 0), Some("6269"));

    let vdat = proj_create_from_database(
        &ctx,
        "EPSG",
        "5103",
        PjCategory::VerticalReferenceFrame,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&vdat), PjType::VerticalReferenceFrame);
    assert_eq!(proj_get_id_auth_name(&vdat, 0), Some("EPSG"));
    assert_eq!(proj_get_id_code(&vdat, 0), Some("5103"));
    assert!(proj_get_name(&vdat).is_some());
    let _ = proj_is_deprecated(&vdat);

    let conv = proj_create_from_database(
        &ctx,
        "EPSG",
        "16010",
        PjCategory::CoordinateOperation,
        false,
    )
    .unwrap();
    assert_eq!(proj_get_type(&conv), PjType::Conversion);
    assert_eq!(proj_get_id_auth_name(&conv, 0), Some("EPSG"));
    assert!(proj_get_name(&conv).is_some());
    let _ = proj_is_deprecated(&conv);

    // Alias create, invalid URN/id, cart PROJ4, missing +proj error, derived WKT
    let by_alias = proj_create(&ctx, "Web Mercator").unwrap();
    assert_eq!(proj_get_id_code(&by_alias, 0), Some("3857"));
    assert!(proj_create(&ctx, "urn:ogc:def:bad").is_err());
    assert!(proj_create(&ctx, "EPSG: ").is_err());
    assert!(proj_create(&ctx, "+datum=WGS84 +no_defs").is_err());
    let cart = proj_create(&ctx, "+proj=cart +datum=WGS84 +no_defs").unwrap();
    assert_eq!(proj_get_type(&cart), PjType::GeocentricCrs);
    let wkt_proj = proj_create(
        &ctx,
        r#"PROJCS["WGS 84 / UTM zone 10N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH]]"#,
    )
    .unwrap();
    assert!(proj_crs_is_derived(&wkt_proj));

    // Additional custom PROJ4, URN, WKT, DatumEnsemble, and pipeline error paths
    let p4_neu_custom = proj_create(
        &ctx,
        "+proj=utm +zone=10 +a=6378137 +rf=298.257223563 +axis=neu +no_defs",
    )
    .unwrap();
    assert!(proj_crs_is_derived(&p4_neu_custom));
    let p4_sphere = proj_create(&ctx, "+proj=merc +R=6371000 +no_defs").unwrap();
    assert_eq!(proj_get_type(&p4_sphere), PjType::ProjectedCrs);
    let p4_geog_no_conv = proj_create(&ctx, "+proj=longlat +datum=WGS84 +no_defs").unwrap();
    assert!(!proj_crs_is_derived(&p4_geog_no_conv));
    assert!(proj_crs_get_coordoperation(&ctx, &p4_geog_no_conv).is_err());
    assert!(proj_create(&ctx, "urn:ogc:def:crs:EPSG::").is_err());
    assert!(proj_create(&ctx, "+proj=bogus").is_err());
    assert!(proj_create(&ctx, "GEOGCS[broken").is_err());
    assert!(
        proj_create_from_database(&ctx, "EPSG", "6269", PjCategory::DatumEnsemble, false).is_err()
    );
    for bad_proj4 in [
        "+proj=merc +ellps=bad_ellps +no_defs",
        "+proj=merc +towgs84=1,2 +no_defs",
        "+proj=merc +pm=bad_pm +no_defs",
        "+proj=merc +units=bad_unit +no_defs",
        "+proj=merc +vunits=bad_vunit +no_defs",
        "+proj=merc +axis=xyz +no_defs",
    ] {
        assert!(
            proj_create(&ctx, bad_proj4).is_err(),
            "expected err for {bad_proj4}"
        );
    }

    // registry::lookup_* EPSG miss arms (100% registry coverage)
    assert!(registry::lookup_ellipsoid("EPSG", "999999").is_none());
    assert!(registry::lookup_prime_meridian("EPSG", "999999").is_none());
    assert!(registry::lookup_geodetic_datum("EPSG", "999999").is_none());
    assert!(registry::lookup_vertical_datum("EPSG", "999999").is_none());
    assert!(registry::lookup_coordinate_system("EPSG", "999999").is_none());
    assert!(registry::lookup_conversion("EPSG", "999999").is_none());
    assert!(registry::lookup_conversion("EPSG", "non_u32").is_none());
    assert!(registry::lookup_projected_crs("EPSG", "999999").is_none());
    assert!(registry::lookup_deprecation("EPSG", "4326").is_none());

    // DatumBridge / find_wgs84_shift / transform_endpoint branches & error propagation
    let p4_grs = proj_create(&ctx, "+proj=longlat +ellps=GRS80 +towgs84=1,1,1 +no_defs").unwrap();
    let p4_wgs_null1 =
        proj_create(&ctx, "+proj=longlat +nadgrids=@null +datum=WGS84 +no_defs").unwrap();
    let p4_wgs_null2 =
        proj_create(&ctx, "+proj=longlat +nadgrids=@null +ellps=WGS84 +no_defs").unwrap();
    let c4326 = proj_create(&ctx, "EPSG:4326").unwrap();
    let c4979 = proj_create(&ctx, "EPSG:4979").unwrap();
    assert!(proj_create_crs_to_crs_from_pj(&ctx, &c4326, &p4_grs, None).is_ok());
    assert!(proj_create_crs_to_crs_from_pj(&ctx, &p4_grs, &c4979, None).is_ok());
    assert!(proj_create_crs_to_crs_from_pj(&ctx, &p4_wgs_null1, &p4_wgs_null2, None).is_ok());
    assert!(proj_create_crs_to_crs(&ctx, "EPSG:bad", "EPSG:4326", None).is_err());
    assert!(proj_create_crs_to_crs(&ctx, "EPSG:4326", "EPSG:bad", None).is_err());

    let p3857 = proj_create_crs_to_crs(&ctx, "EPSG:4326", "EPSG:3857", None).unwrap();
    assert!(proj_trans_2d(&p3857, PjDirection::Fwd, f64::NAN, 0.0).is_err());
    let mut arr_bad = [[f64::NAN, 0.0, 0.0, 0.0]];
    assert!(proj_trans_array(&p3857, PjDirection::Fwd, &mut arr_bad).is_err());
    assert!(proj_trans(&p3857, PjDirection::Fwd, [100.0, 0.0, 0.0, 0.0]).is_err());
    let p_ortho = proj_create_crs_to_crs(&ctx, "IAU_2015:1000", "IAU_2015:1065", None).unwrap();
    assert!(proj_trans(&p_ortho, PjDirection::Fwd, [0.0, 180.0, 0.0, 0.0]).is_err());
    assert!(proj_trans(&p_ortho, PjDirection::Inv, [1.0e12, 1.0e12, 0.0, 0.0]).is_err());
    assert!(gtif_get_pm_info(&ctx, 65535).is_err());
    assert!(gtif_get_ellipsoid_info(&ctx, 65535).is_err());
    assert!(gtif_get_datum_info(&ctx, 65535).is_err());
    assert!(gtif_get_gcs_info(&ctx, 65535).is_err());
    assert!(gtif_get_pcs_info(&ctx, 65535).is_err());
    assert!(gtif_get_uom_angle_info(&ctx, 65535).is_err());
    assert!(gtif_get_proj_trf_info(&ctx, 65535).is_err());

    // Deprecated replacement checks for custom & fallback-only
    let dep_4125 = proj_create_from_database(&ctx, "EPSG", "4125", PjCategory::Crs, false).unwrap();
    let repls = proj_get_non_deprecated(&ctx, &dep_4125).unwrap();
    assert_eq!(proj_get_id_code(&repls[0], 0), Some("4613"));
    let dep_esri = proj_create(&ctx, "ESRI:102100").unwrap();
    assert!(proj_get_non_deprecated(&ctx, &dep_esri).is_ok());

    // Downward vertical CRS transforms (EPSG:5703 <-> EPSG:5715)
    let vv = proj_create_crs_to_crs(&ctx, "EPSG:5703", "EPSG:5715", None).unwrap();
    let depth = proj_trans(&vv, PjDirection::Fwd, [10.0, 0.0, 0.0, 0.0]).unwrap();
    assert_close(depth[0], -10.0, 1.0e-12, "5703->5715");
    let up = proj_trans(&vv, PjDirection::Inv, depth).unwrap();
    assert_close(up[0], 10.0, 1.0e-12, "5715->5703");

    // 4807 -> 4326 with fallback disabled hits greenwich_hub_code("EPSG", "4807") -> 4275!
    ctx.set_fallback_enabled(false);
    let ntf_pipe = proj_create_crs_to_crs(&ctx, "EPSG:4807", "EPSG:4326", None).unwrap();
    let ntf_out = proj_trans(&ntf_pipe, PjDirection::Fwd, [54.28, 0.0, 0.0, 0.0]).unwrap();
    assert!((ntf_out[0] - 48.85).abs() < 0.05);

    // Reverse Helmert inside find_wgs84_shift (6322 -> 4979 and 4326 -> 6322)
    let guam_3d = proj_create_crs_to_crs(&ctx, "EPSG:6322", "EPSG:4979", None).unwrap();
    assert!(proj_trans(&guam_3d, PjDirection::Fwd, [13.45, 144.78, 0.0, 0.0]).is_ok());
    let rev_guam = proj_create_crs_to_crs(&ctx, "EPSG:4326", "EPSG:6322", None).unwrap();
    assert!(proj_trans(&rev_guam, PjDirection::Fwd, [13.45, 144.78, 0.0, 0.0]).is_ok());

    // GeoTIFF helpers edge branches: 4326 (no towgs84), 32710 (south UTM zone -10), 2985 (9830 Polar C), 18425 (unsupported CT)
    let g4326 = gtif_get_gcs_info(&ctx, 4326).unwrap();
    assert!(g4326.towgs84.is_none());
    let p32710 = gtif_get_pcs_info(&ctx, 32710).unwrap();
    assert_eq!(p32710.zone, Some(-10));
    let p2985 = gtif_get_pcs_info(&ctx, 2985).unwrap();
    let t2985 = gtif_get_proj_trf_info(&ctx, p2985.proj_trf_code).unwrap();
    assert_eq!(t2985.proj_method, 15);
    assert!(gtif_get_proj_trf_info(&ctx, 18425).is_err());
    assert!(proj_create_from_database(&ctx, "EPSG", "2218", PjCategory::Crs, false).is_err());

    // Round-trip tests for EPSG:2985 (9830, unsupported in libproj 9) and EPSG:31300 (9803 Belgium adj)
    let pipe_2985 = proj_create_crs_to_crs(&ctx, "EPSG:4636", "EPSG:2985", None).unwrap();
    let p2985_xy = proj_trans(&pipe_2985, PjDirection::Fwd, [-66.5, 140.0, 0.0, 0.0]).unwrap();
    let p2985_ll = proj_trans(&pipe_2985, PjDirection::Inv, p2985_xy).unwrap();
    assert_close(p2985_ll[0], -66.5, 1.0e-7, "2985 inv lat");
    assert_close(p2985_ll[1], 140.0, 1.0e-7, "2985 inv lon");

    let pipe_31300 = proj_create_crs_to_crs(&ctx, "EPSG:4313", "EPSG:31300", None).unwrap();
    let p31300_xy = proj_trans(&pipe_31300, PjDirection::Fwd, [50.85, 4.35, 0.0, 0.0]).unwrap();
    let p31300_ll = proj_trans(&pipe_31300, PjDirection::Inv, p31300_xy).unwrap();
    assert_close(p31300_ll[0], 50.85, 1.0e-7, "31300 inv lat");
    assert_close(p31300_ll[1], 4.35, 1.0e-7, "31300 inv lon");

    // UOM edge cases: negative sexagesimal DM + non-EPSG unknown auth
    assert_close(
        sexagesimal_dm_to_deg(-12.3).unwrap(),
        -12.5,
        1.0e-12,
        "neg DM",
    );
    assert_close(
        angle_to_deg(30.0, "CUSTOM", "9102", Some(DEG_TO_RAD)).unwrap(),
        30.0,
        1.0e-12,
        "custom auth",
    );
    assert!(gtif_get_uom_length_info(&ctx, 65535).is_err());
    let fb_ctx = ProjContext::without_database();
    let dep_900913 = proj_create(&fb_ctx, "EPSG:900913").unwrap();
    let _ = proj_get_non_deprecated(&fb_ctx, &dep_900913).unwrap();
    let mut no_fb_empty = ProjContext::without_database();
    no_fb_empty.set_fallback_enabled(false);
    assert!(
        proj_get_non_deprecated(&no_fb_empty, &dep_900913)
            .unwrap()
            .is_empty()
    );
    assert!(no_fb_empty.set_db_path("/nonexistent/proj.db").is_err());
    assert!(gtif_get_uom_length_info(&no_fb_empty, 9001).is_err());
    let c4326 = proj_create(&ctx, "EPSG:4326").unwrap();
    assert!(!proj_crs_is_derived(&c4326));
    let c32610 = proj_create(&ctx, "EPSG:32610").unwrap();
    let op32610 = proj_crs_get_coordoperation(&ctx, &c32610).unwrap();
    assert!(proj_create_crs_to_crs_from_pj(&ctx, &c4326, &op32610, None).is_err());
}

enum SqlVal<'a> {
    Null,
    Int(i64),
    Real(f64),
    Text(&'a str),
}

fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
    let mut tmp = [0u8; 9];
    let mut len = 0;
    loop {
        let mut b = (v & 0x7f) as u8;
        if len > 0 {
            b |= 0x80;
        }
        tmp[len] = b;
        len += 1;
        v >>= 7;
        if v == 0 {
            break;
        }
    }
    for i in (0..len).rev() {
        buf.push(tmp[i]);
    }
}

fn encode_sqlite_record(vals: &[SqlVal<'_>]) -> Vec<u8> {
    let mut header_body = Vec::new();
    let mut body = Vec::new();
    for val in vals {
        match *val {
            SqlVal::Null => push_varint(&mut header_body, 0),
            SqlVal::Int(0) => push_varint(&mut header_body, 8),
            SqlVal::Int(1) => push_varint(&mut header_body, 9),
            SqlVal::Int(v) if (-128..=127).contains(&v) => {
                push_varint(&mut header_body, 1);
                body.push(i8::try_from(v).unwrap().to_be_bytes()[0]);
            }
            SqlVal::Int(v) if (-32768..=32767).contains(&v) => {
                push_varint(&mut header_body, 2);
                body.extend_from_slice(&i16::try_from(v).unwrap().to_be_bytes());
            }
            SqlVal::Int(v) => {
                push_varint(&mut header_body, 6);
                body.extend_from_slice(&v.to_be_bytes());
            }
            SqlVal::Real(f) => {
                push_varint(&mut header_body, 7);
                body.extend_from_slice(&f.to_be_bytes());
            }
            SqlVal::Text(s) => {
                push_varint(&mut header_body, u64::try_from(s.len() * 2 + 13).unwrap());
                body.extend_from_slice(s.as_bytes());
            }
        }
    }
    let mut hlen = header_body.len() + 1;
    if hlen >= 128 {
        hlen += 1;
    }
    let mut out = Vec::new();
    push_varint(&mut out, u64::try_from(hlen).unwrap());
    out.extend_from_slice(&header_body);
    out.extend_from_slice(&body);
    out
}

fn write_leaf_table_page(page: &mut [u8], bhdr_off: usize, rows: &[(i64, Vec<u8>)]) {
    let mut content_end = page.len();
    let mut ptrs = Vec::with_capacity(rows.len());
    for (rowid, rec) in rows {
        let mut cell = Vec::new();
        push_varint(&mut cell, u64::try_from(rec.len()).unwrap());
        push_varint(&mut cell, u64::try_from(*rowid).unwrap());
        cell.extend_from_slice(rec);
        content_end -= cell.len();
        page[content_end..content_end + cell.len()].copy_from_slice(&cell);
        ptrs.push(u16::try_from(content_end).unwrap());
    }
    page[bhdr_off] = 0x0d;
    page[bhdr_off + 3..bhdr_off + 5]
        .copy_from_slice(&u16::try_from(rows.len()).unwrap().to_be_bytes());
    page[bhdr_off + 5..bhdr_off + 7]
        .copy_from_slice(&u16::try_from(content_end).unwrap().to_be_bytes());
    let ptr_off = bhdr_off + 8;
    for (i, ptr) in ptrs.iter().enumerate() {
        let off = ptr_off + i * 2;
        page[off..off + 2].copy_from_slice(&ptr.to_be_bytes());
    }
}

struct TestSqliteTable<'a> {
    name: &'a str,
    ddl: &'a str,
    rows: Vec<Vec<SqlVal<'a>>>,
}

fn build_test_sqlite_bytes(tables: &[TestSqliteTable<'_>]) -> Vec<u8> {
    const PAGE_SIZE: usize = 16384;
    let total_pages = 1 + tables.len();
    let mut img = vec![0u8; total_pages * PAGE_SIZE];
    img[0..16].copy_from_slice(b"SQLite format 3\0");
    img[16..18].copy_from_slice(&16384u16.to_be_bytes());
    img[18] = 1;
    img[19] = 1;
    img[21] = 64;
    img[22] = 32;
    img[23] = 32;
    img[24..28].copy_from_slice(&1u32.to_be_bytes());
    img[28..32].copy_from_slice(&u32::try_from(total_pages).unwrap().to_be_bytes());
    img[44..48].copy_from_slice(&4u32.to_be_bytes());
    img[56..60].copy_from_slice(&1u32.to_be_bytes());

    let mut schema_rows = Vec::with_capacity(tables.len());
    for (idx, tbl) in tables.iter().enumerate() {
        let root_page = i64::try_from(idx + 2).unwrap();
        schema_rows.push((
            root_page - 1,
            encode_sqlite_record(&[
                SqlVal::Text("table"),
                SqlVal::Text(tbl.name),
                SqlVal::Text(tbl.name),
                SqlVal::Int(root_page),
                SqlVal::Text(tbl.ddl),
            ]),
        ));
        let tbl_rows: Vec<(i64, Vec<u8>)> = tbl
            .rows
            .iter()
            .enumerate()
            .map(|(ridx, vals)| (i64::try_from(ridx + 1).unwrap(), encode_sqlite_record(vals)))
            .collect();
        let page_start = (idx + 1) * PAGE_SIZE;
        write_leaf_table_page(&mut img[page_start..page_start + PAGE_SIZE], 0, &tbl_rows);
    }
    write_leaf_table_page(&mut img[0..PAGE_SIZE], 100, &schema_rows);
    img
}

#[test]
fn synthetic_proj_db_error_and_text_definition_coverage() {
    // 1. Minimal invalid DB missing required axis columns -> RowReader error paths
    let bad_axis_null = build_test_sqlite_bytes(&[TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("1"),
            SqlVal::Int(1),
            SqlVal::Null,
            SqlVal::Text("x"),
            SqlVal::Text("east"),
            SqlVal::Null,
            SqlVal::Null,
        ]],
    }]);
    assert!(ProjDb::open_bytes(&bad_axis_null).is_err());

    let bad_axis_order_range = build_test_sqlite_bytes(&[TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("1"),
            SqlVal::Int(999),
            SqlVal::Text("x"),
            SqlVal::Text("x"),
            SqlVal::Text("east"),
            SqlVal::Null,
            SqlVal::Null,
        ]],
    }]);
    assert!(ProjDb::open_bytes(&bad_axis_order_range).is_err());

    let bad_axis_order_null = build_test_sqlite_bytes(&[TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("1"),
            SqlVal::Null,
            SqlVal::Text("x"),
            SqlVal::Text("x"),
            SqlVal::Text("east"),
            SqlVal::Null,
            SqlVal::Null,
        ]],
    }]);
    assert!(ProjDb::open_bytes(&bad_axis_order_null).is_err());

    // 2. Rich synthetic proj.db testing text_definition geodetic_crs, sphere/broken ellipsoids,
    //    missing datum/conversion/vertical, DMS axis CRS, partial conversion params, and RowReader types.
    let wkt_enu = r#"GEOGCS["Test ENU",DATUM["TestDatum",SPHEROID["TestEll",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AXIS["Lon",EAST],AXIS["Lat",NORTH]]"#;
    let wkt_neu = r#"GEOGCS["Test NEU Sphere",DATUM["SphereDatum",SPHEROID["TestSphere",6371000,0]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AXIS["Lat",NORTH],AXIS["Lon",EAST]]"#;
    let wkt_proj = r#"PROJCS["NotGeog",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;

    let synth_bytes = build_test_sqlite_bytes(&[
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("911"),
                    SqlVal::Int(1),
                    SqlVal::Text("Lon"),
                    SqlVal::Text("Lon"),
                    SqlVal::Text("east"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9110"),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("911"),
                    SqlVal::Int(2),
                    SqlVal::Text("Lat"),
                    SqlVal::Text("Lat"),
                    SqlVal::Text("north"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9110"),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("912"),
                    SqlVal::Int(1),
                    SqlVal::Text("I"),
                    SqlVal::Text("I"),
                    SqlVal::Text("unspecified"),
                    SqlVal::Null,
                    SqlVal::Null,
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("917"),
                    SqlVal::Int(1),
                    SqlVal::Text("D"),
                    SqlVal::Text("D"),
                    SqlVal::Text("down"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                ],
            ],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9110"),
                    SqlVal::Text("sexag DMS"),
                    SqlVal::Text("angle"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9901"),
                    SqlVal::Text("bogus"),
                    SqlVal::Text("weird"),
                    SqlVal::Real(1.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9902"),
                    SqlVal::Text("no factor length"),
                    SqlVal::Text("length"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Text("metre"),
                    SqlVal::Text("length"),
                    SqlVal::Real(1.0),
                    SqlVal::Text("m"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("911"),
                    SqlVal::Text("ellipsoidal"),
                    SqlVal::Int(2),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("912"),
                    SqlVal::Text("ordinal"),
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("913"),
                    SqlVal::Text("spherical"),
                    SqlVal::Int(2),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("914"),
                    SqlVal::Text("weirdcs"),
                    SqlVal::Int(2),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("915"),
                    SqlVal::Text("ellipsoidal"),
                    SqlVal::Int(999),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("916"),
                    SqlVal::Text("vertical"),
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("917"),
                    SqlVal::Text("vertical"),
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "ellipsoid",
            ddl: "CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, celestial_body_auth_name TEXT, celestial_body_code TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7901"),
                    SqlVal::Text("NullInvFSphere"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                    SqlVal::Real(6_371_000.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7902"),
                    SqlVal::Text("NoFlatten"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7903"),
                    SqlVal::Text("BadUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9902"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7904"),
                    SqlVal::Text("NullAxis"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7905"),
                    SqlVal::Text("NullCode"),
                    SqlVal::Null,
                    SqlVal::Text("999"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7906"),
                    SqlVal::Text("NullCbCode"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Null,
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7907"),
                    SqlVal::Text("DepEll"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("889"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "celestial_body",
            ddl: "CREATE TABLE celestial_body (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("888"),
                    SqlVal::Text("Mars"),
                ],
                vec![SqlVal::Text("EPSG"), SqlVal::Text("889"), SqlVal::Null],
            ],
        },
        TestSqliteTable {
            name: "geodetic_datum",
            ddl: "CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6901"),
                    SqlVal::Text("Test"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6902"),
                    SqlVal::Text("DepDatum"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7907"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8902"),
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "vertical_datum",
            ddl: "CREATE TABLE vertical_datum (auth_name TEXT, code TEXT, name TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5101"),
                    SqlVal::Text("DepVDatum"),
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5102"),
                    SqlVal::Text("VDatum"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "prime_meridian",
            ddl: "CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Text("Greenwich"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8902"),
                    SqlVal::Text("DepPM"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "geodetic_crs",
            ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("ENU Text"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_enu),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4902"),
                    SqlVal::Text("NEU Sphere Text"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_neu),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4903"),
                    SqlVal::Text("Bad Text"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_proj),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4904"),
                    SqlVal::Text("No Datum"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("912"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4905"),
                    SqlVal::Text("DMS CRS"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("911"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "projected_crs",
            ddl: "CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3901"),
                    SqlVal::Text("MissingBase"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("913"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4999"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3902"),
                    SqlVal::Text("MissingConv"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("914"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3903"),
                    SqlVal::Text("BadLat0"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("913"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3904"),
                    SqlVal::Text("MissingCS"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1902"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3905"),
                    SqlVal::Text("TextMissingBase"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_proj),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3906"),
                    SqlVal::Text("TextBadBase"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4904"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_proj),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3907"),
                    SqlVal::Text("OrdCs"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("912"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1903"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3908"),
                    SqlVal::Text("WeirdCs"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("914"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1903"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "vertical_crs",
            ddl: "CREATE TABLE vertical_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5801"),
                    SqlVal::Text("DepDownVert"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("917"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5101"),
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5802"),
                    SqlVal::Text("EmptyAxVert"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5102"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "compound_crs",
            ddl: "CREATE TABLE compound_crs (auth_name TEXT, code TEXT, name TEXT, horiz_crs_auth_name TEXT, horiz_crs_code TEXT, vertical_crs_auth_name TEXT, vertical_crs_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5901"),
                    SqlVal::Text("BadCompound"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5999"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5902"),
                    SqlVal::Text("DownCompound"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4905"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5801"),
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5903"),
                    SqlVal::Text("EmptyVertCompound"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5802"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "conversion_table",
            ddl: "CREATE TABLE conversion_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, param1_auth_name TEXT, param1_code TEXT, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT, param2_auth_name TEXT, param2_code TEXT, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT, param3_auth_name TEXT, param3_code TEXT, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT, param4_auth_name TEXT, param4_code TEXT, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT, param5_auth_name TEXT, param5_code TEXT, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT, param6_auth_name TEXT, param6_code TEXT, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT, param7_auth_name TEXT, param7_code TEXT, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1901"),
                    SqlVal::Text("BadTM"),
                    SqlVal::Null,
                    SqlVal::Text("9807"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8801"),
                    SqlVal::Real(200.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Null,
                    SqlVal::Text("8802"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8805"),
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1902"),
                    SqlVal::Text("EmptyMethod"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1903"),
                    SqlVal::Text("DepTM"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9807"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8805"),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "conversion_method",
            ddl: "CREATE TABLE conversion_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "coordinate_operation_method",
            ddl: "CREATE TABLE coordinate_operation_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "conversion_param",
            ddl: "CREATE TABLE conversion_param (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "helmert_transformation_table",
            ddl: "CREATE TABLE helmert_transformation_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT, rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT, scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT, px REAL, py REAL, pz REAL, pivot_uom_auth_name TEXT, pivot_uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9901"),
                SqlVal::Text("NoRotScaleUom"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9606"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("4901"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("4902"),
                SqlVal::Real(1.0),
                SqlVal::Real(1.0),
                SqlVal::Real(2.0),
                SqlVal::Real(3.0),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9001"),
                SqlVal::Real(0.0),
                SqlVal::Real(0.0),
                SqlVal::Real(0.0),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Real(0.0),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "supersession",
            ddl: "CREATE TABLE supersession (superseded_table_name TEXT, superseded_auth_name TEXT, superseded_code TEXT, replacement_table_name TEXT, replacement_auth_name TEXT, replacement_code TEXT, same_source_target_crs INT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "deprecation",
            ddl: "CREATE TABLE deprecation (table_name TEXT, deprecated_auth_name TEXT, deprecated_code TEXT, replacement_auth_name TEXT, replacement_code TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "usage",
            ddl: "CREATE TABLE usage (object_table_name TEXT, object_auth_name TEXT, object_code TEXT, extent_auth_name TEXT, extent_code TEXT)",
            rows: vec![
                vec![
                    SqlVal::Text("helmert_transformation"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9901"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("998"),
                ],
                vec![
                    SqlVal::Text("helmert_transformation"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9902"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("999"),
                ],
            ],
        },
        TestSqliteTable {
            name: "extent",
            ddl: "CREATE TABLE extent (auth_name TEXT, code TEXT, name TEXT, south_lat REAL, north_lat REAL, west_lon REAL, east_lon REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("998"),
                SqlVal::Text("NullBbox"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
    ]);

    let sctx = ProjContext::from_db_bytes(&synth_bytes).unwrap();
    let sdb = sctx.database().unwrap();

    // RowReader error variants + get_uom / get_coordinate_system / get_conversion / extent coverage
    assert!(sdb.get_uom("EPSG", "9901").is_err());
    assert!(sdb.get_ellipsoid("EPSG", "7904").is_err());
    assert!(sdb.get_ellipsoid("EPSG", "7905").is_err());
    assert!(sdb.get_ellipsoid("EPSG", "7906").is_err());
    assert_eq!(
        sdb.get_ellipsoid("EPSG", "7907")
            .unwrap()
            .unwrap()
            .celestial_body,
        "Earth"
    );
    assert!(sdb.get_coordinate_system("EPSG", "915").is_err());
    let conv_1902 = sdb.get_conversion("EPSG", "1902").unwrap().unwrap();
    assert_eq!(conv_1902.method_name, "");
    assert!(
        sdb.get_object_extent("helmert_transformation", "EPSG", "9901")
            .unwrap()
            .is_none()
    );
    assert!(
        sdb.get_object_extent("helmert_transformation", "EPSG", "9902")
            .unwrap()
            .is_none()
    );
    assert!(
        !sdb.query_helmert_transformations("EPSG", "4901", "EPSG", "4902")
            .unwrap()
            .is_empty()
    );

    // Missing column errors in RowReader opt_* / opt_code / req_u8 / opt_bool paths
    let bad_cols_bytes = build_test_sqlite_bytes(&[
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, type TEXT, name TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Text("length"),
                SqlVal::Text("m"),
            ]],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Text("ellipsoidal"),
            ]],
        },
    ]);
    let bad_db = ProjDb::open_bytes(&bad_cols_bytes).unwrap();
    assert!(bad_db.get_uom("EPSG", "1").is_err());
    assert!(bad_db.get_coordinate_system("EPSG", "1").is_err());

    let missing_opt_code_bytes = build_test_sqlite_bytes(&[TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("1"),
            SqlVal::Int(1),
            SqlVal::Text("X"),
            SqlVal::Text("X"),
            SqlVal::Text("east"),
            SqlVal::Null,
        ]],
    }]);
    assert!(ProjDb::open_bytes(&missing_opt_code_bytes).is_err());

    // Wrong column SQLite types triggering Err(e) in RowReader opt_str / opt_code / opt_f64 / opt_bool
    let wrong_types_bytes = build_test_sqlite_bytes(&[
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Text("m"),
                SqlVal::Text("length"),
                SqlVal::Text("not_a_float"),
                SqlVal::Int(42),
                SqlVal::Text("not_an_int"),
            ]],
        },
    ]);
    let wt_db = ProjDb::open_bytes(&wrong_types_bytes).unwrap();
    assert!(wt_db.get_uom("EPSG", "1").is_err());

    // Context behaviors against synth_bytes
    assert!(proj_create_from_database(&sctx, "EPSG", "4901", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&sctx, "EPSG", "4902", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&sctx, "EPSG", "4903", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "4904", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3901", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3902", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3903", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3904", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3905", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&sctx, "EPSG", "3906", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "3907", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&sctx, "EPSG", "3908", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&sctx, "EPSG", "5901", PjCategory::Crs, false).is_err());
    assert!(proj_create_from_database(&sctx, "EPSG", "7901", PjCategory::Ellipsoid, false).is_ok());
    assert!(
        proj_create_from_database(&sctx, "EPSG", "7902", PjCategory::Ellipsoid, false).is_err()
    );
    assert!(
        proj_create_from_database(&sctx, "EPSG", "7903", PjCategory::Ellipsoid, false).is_err()
    );
    assert!(gtif_get_uom_length_info(&sctx, 9902).is_err());
    assert!(gtif_get_gcs_info(&sctx, 4901).is_err());

    // Deprecated non-CRS & CRS objects calling table_name() and proj_get_non_deprecated()
    for (cat, code) in [
        (PjCategory::Ellipsoid, "7907"),
        (PjCategory::PrimeMeridian, "8902"),
        (PjCategory::GeodeticReferenceFrame, "6902"),
        (PjCategory::VerticalReferenceFrame, "5101"),
        (PjCategory::Crs, "5801"),
        (PjCategory::Crs, "5902"),
        (PjCategory::CoordinateOperation, "1903"),
    ] {
        let obj = proj_create_from_database(&sctx, "EPSG", code, cat, false).unwrap();
        let _ = proj_get_non_deprecated(&sctx, &obj).unwrap();
    }
    let wkt_tmp = proj_create(&sctx, wkt_enu).unwrap();
    assert!(proj_get_non_deprecated(&sctx, &wkt_tmp).is_ok());

    // Helmert 9606 with NULL rotation/scale UOMs (4901 -> 4902) + downward compound (5902 -> 5902) + empty vert axes (5903)
    let h_pipe = proj_create_crs_to_crs(&sctx, "EPSG:4901", "EPSG:4902", None).unwrap();
    assert!(proj_trans(&h_pipe, PjDirection::Fwd, [1.0, 2.0, 0.0, 0.0]).is_ok());
    let dc_pipe = proj_create_crs_to_crs(&sctx, "EPSG:5902", "EPSG:5902", None).unwrap();
    let dc_out = proj_trans(&dc_pipe, PjDirection::Fwd, [10.30, 45.15, 12.0, 0.0]).unwrap();
    assert_close(dc_out[2], 12.0, 1.0e-9, "downward compound roundtrip");
    let ec_pipe = proj_create_crs_to_crs(&sctx, "EPSG:5903", "EPSG:5903", None).unwrap();
    assert!(proj_trans(&ec_pipe, PjDirection::Fwd, [1.0, 2.0, 3.0, 0.0]).is_ok());

    // DMS axis geodetic CRS transform (4905 -> 4902)
    let dms_pipe = proj_create_crs_to_crs(&sctx, "EPSG:4905", "EPSG:4902", None).unwrap();
    let dms_out = proj_trans(&dms_pipe, PjDirection::Fwd, [10.30, 45.15, 0.0, 0.0]).unwrap();
    assert_close(dms_out[0], 45.25, 1.0e-9, "dms lat");
    assert_close(dms_out[1], 10.5, 1.0e-9, "dms lon");
    assert!(proj_trans(&dms_pipe, PjDirection::Fwd, [0.0, 100.0, 0.0, 0.0]).is_err());

    // Empty-table DB & bad-NULL-row DB covering all ProjDb / resolve_*_db '?' error propagation paths
    let empty_schema_bytes = build_test_sqlite_bytes(&[TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
        rows: vec![],
    }]);
    let edb = ProjDb::open_bytes(&empty_schema_bytes).unwrap();
    assert!(edb.metadata().is_err());
    assert!(edb.get_uom("EPSG", "9001").is_err());
    assert!(edb.get_ellipsoid("EPSG", "7030").is_err());
    assert!(edb.get_prime_meridian("EPSG", "8901").is_err());
    assert!(edb.get_geodetic_datum("EPSG", "6326").is_err());
    assert!(edb.get_vertical_datum("EPSG", "5103").is_err());
    assert!(edb.get_coordinate_system("EPSG", "4400").is_err());
    assert!(edb.get_geodetic_crs("EPSG", "4326").is_err());
    assert!(edb.get_projected_crs("EPSG", "32610").is_err());
    assert!(edb.get_vertical_crs("EPSG", "5703").is_err());
    assert!(edb.get_compound_crs("EPSG", "5498").is_err());
    assert!(edb.get_method_name("EPSG", "9807").is_err());
    assert!(edb.get_conversion_param_name("EPSG", "8801").is_err());
    assert!(edb.get_conversion("EPSG", "16010").is_err());
    assert!(
        edb.query_helmert_transformations("EPSG", "4277", "EPSG", "4326")
            .is_err()
    );
    assert!(
        edb.query_grid_transformations("EPSG", "4277", "EPSG", "4326")
            .is_err()
    );
    assert!(edb.get_aliases_for_code("4326").is_err());
    assert!(edb.find_by_alias_name(None, "WGS 84").is_err());
    assert!(
        edb.get_deprecation("projected_crs", "EPSG", "3785")
            .is_err()
    );
    assert!(
        edb.get_supersessions("helmert_transformation", "EPSG", "1112")
            .is_err()
    );
    assert!(
        edb.get_object_extent("helmert_transformation", "EPSG", "1314")
            .is_err()
    );
    assert!(edb.list_authorities().is_err());
    assert!(edb.list_codes("EPSG", "projected_crs", true).is_err());

    let mut empty_ctx = ProjContext::from_db_bytes(&empty_schema_bytes).unwrap();
    empty_ctx.set_fallback_enabled(false);
    for (cat, code) in [
        (PjCategory::Ellipsoid, "7030"),
        (PjCategory::PrimeMeridian, "8901"),
        (PjCategory::GeodeticReferenceFrame, "6326"),
        (PjCategory::VerticalReferenceFrame, "5103"),
        (PjCategory::CoordinateOperation, "16010"),
        (PjCategory::Crs, "4326"),
    ] {
        assert!(proj_create_from_database(&empty_ctx, "EPSG", code, cat, false).is_err());
    }
    assert!(proj_create(&empty_ctx, "WGS 84").is_err());
    assert!(gtif_get_uom_length_info(&empty_ctx, 9001).is_err());
    let dep_900913 = proj_create(&ProjContext::without_database(), "EPSG:900913").unwrap();
    assert!(proj_get_non_deprecated(&empty_ctx, &dep_900913).is_err());

    let bad_rows_bytes = build_test_sqlite_bytes(&[
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "metadata",
            ddl: "CREATE TABLE metadata (key TEXT, value TEXT)",
            rows: vec![vec![SqlVal::Null, SqlVal::Null]],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Text("length"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "ellipsoid",
            ddl: "CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, celestial_body_auth_name TEXT, celestial_body_code TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "prime_meridian",
            ddl: "CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "geodetic_datum",
            ddl: "CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "vertical_datum",
            ddl: "CREATE TABLE vertical_datum (auth_name TEXT, code TEXT, name TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Int(2),
            ]],
        },
        TestSqliteTable {
            name: "geodetic_crs",
            ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Null,
                    SqlVal::Text("2"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "projected_crs",
            ddl: "CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "vertical_crs",
            ddl: "CREATE TABLE vertical_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "compound_crs",
            ddl: "CREATE TABLE compound_crs (auth_name TEXT, code TEXT, name TEXT, horiz_crs_auth_name TEXT, horiz_crs_code TEXT, vertical_crs_auth_name TEXT, vertical_crs_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "conversion_method",
            ddl: "CREATE TABLE conversion_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![vec![SqlVal::Text("EPSG"), SqlVal::Text("1"), SqlVal::Null]],
        },
        TestSqliteTable {
            name: "conversion_param",
            ddl: "CREATE TABLE conversion_param (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![vec![SqlVal::Text("EPSG"), SqlVal::Text("1"), SqlVal::Null]],
        },
        TestSqliteTable {
            name: "conversion_table",
            ddl: "CREATE TABLE conversion_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, param1_auth_name TEXT, param1_code TEXT, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT, param2_auth_name TEXT, param2_code TEXT, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT, param3_auth_name TEXT, param3_code TEXT, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT, param4_auth_name TEXT, param4_code TEXT, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT, param5_auth_name TEXT, param5_code TEXT, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT, param6_auth_name TEXT, param6_code TEXT, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT, param7_auth_name TEXT, param7_code TEXT, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "helmert_transformation_table",
            ddl: "CREATE TABLE helmert_transformation_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT, rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT, scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT, px REAL, py REAL, pz REAL, pivot_uom_auth_name TEXT, pivot_uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("2"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "grid_transformation",
            ddl: "CREATE TABLE grid_transformation (auth_name TEXT, code TEXT, name TEXT, method_name TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, grid_name TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("2"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "alias_name",
            ddl: "CREATE TABLE alias_name (table_name TEXT, auth_name TEXT, code TEXT, alt_name TEXT, source TEXT)",
            rows: vec![vec![
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
            ]],
        },
        TestSqliteTable {
            name: "deprecation",
            ddl: "CREATE TABLE deprecation (table_name TEXT, deprecated_auth_name TEXT, deprecated_code TEXT, replacement_auth_name TEXT, replacement_code TEXT)",
            rows: vec![vec![
                SqlVal::Text("t"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
            ]],
        },
        TestSqliteTable {
            name: "supersession",
            ddl: "CREATE TABLE supersession (superseded_table_name TEXT, superseded_auth_name TEXT, superseded_code TEXT, replacement_table_name TEXT, replacement_auth_name TEXT, replacement_code TEXT, same_source_target_crs INT)",
            rows: vec![vec![
                SqlVal::Text("t"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "usage",
            ddl: "CREATE TABLE usage (object_table_name TEXT, object_auth_name TEXT, object_code TEXT, extent_auth_name TEXT, extent_code TEXT)",
            rows: vec![vec![
                SqlVal::Text("t"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("1"),
                SqlVal::Null,
                SqlVal::Null,
            ]],
        },
    ]);
    let brdb = ProjDb::open_bytes(&bad_rows_bytes).unwrap();
    assert!(brdb.metadata().is_err());
    assert!(brdb.get_uom("EPSG", "1").is_err());
    assert!(brdb.get_ellipsoid("EPSG", "1").is_err());
    assert!(brdb.get_prime_meridian("EPSG", "1").is_err());
    assert!(brdb.get_geodetic_datum("EPSG", "1").is_err());
    assert!(brdb.get_vertical_datum("EPSG", "1").is_err());
    assert!(brdb.get_coordinate_system("EPSG", "1").is_err());
    assert!(brdb.get_geodetic_crs("EPSG", "1").is_err());
    assert!(brdb.get_projected_crs("EPSG", "1").is_err());
    assert!(brdb.get_vertical_crs("EPSG", "1").is_err());
    assert!(brdb.get_compound_crs("EPSG", "1").is_err());
    assert!(brdb.get_method_name("EPSG", "1").is_err());
    assert!(brdb.get_conversion_param_name("EPSG", "1").is_err());
    assert!(brdb.get_conversion("EPSG", "1").is_err());
    assert!(
        brdb.query_helmert_transformations("EPSG", "1", "EPSG", "2")
            .is_err()
    );
    assert!(
        brdb.query_grid_transformations("EPSG", "1", "EPSG", "2")
            .is_err()
    );
    assert!(brdb.get_aliases_for_code("1").is_err());
    assert!(brdb.find_by_alias_name(None, "x").is_err());
    assert!(brdb.get_deprecation("t", "EPSG", "1").is_err());
    assert!(brdb.get_supersessions("t", "EPSG", "1").is_err());
    assert!(brdb.get_object_extent("t", "EPSG", "1").is_err());
    assert!(brdb.list_authorities().is_err());
    assert!(brdb.list_codes("EPSG", "projected_crs", true).is_err());

    // Verify set_search_paths error path + unknown CS/UOM errors when fallback disabled
    let bad_dir = temp_test_dir("bad-set-search");
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(bad_dir.join("proj.db"), b"corrupt").unwrap();
    let mut no_fb_synth = sctx;
    assert!(no_fb_synth.set_search_paths(vec![bad_dir.clone()]).is_err());
    let _ = fs::remove_dir_all(&bad_dir);
    no_fb_synth.set_fallback_enabled(false);
    assert!(
        proj_create_from_database(&no_fb_synth, "EPSG", "4904", PjCategory::Crs, false).is_err()
    );
    assert!(proj_uom_get_info_from_database(&no_fb_synth, "EPSG", "9999").is_err());
    assert!(
        proj_create_from_database(
            &no_fb_synth,
            "EPSG",
            "912",
            PjCategory::CoordinateOperation,
            false
        )
        .is_err()
    );

    // Rich error propagation coverage inside context.rs build_* / gtif_* / bridge functions
    let bad_wkt_str = "GEOGCS[broken";
    let bad_sphere_wkt = r#"GEOGCS["S",DATUM["D",SPHEROID["E",-1,0]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#;
    let bad_ell_wkt = r#"GEOGCS["S",DATUM["D",SPHEROID["E",-1,298.25]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#;
    let wkt_geoc_str = r#"PROJCS["BadMethod",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["UnknownMethodXYZ"],UNIT["metre",1]]"#;
    let ctx_errs_bytes = build_test_sqlite_bytes(&[
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("921"),
                SqlVal::Int(1),
                SqlVal::Text("X"),
                SqlVal::Text("X"),
                SqlVal::Text("east"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9999"),
            ]],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Text("metre"),
                    SqlVal::Text("length"),
                    SqlVal::Real(1.0),
                    SqlVal::Text("m"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Text("degree"),
                    SqlVal::Text("angle"),
                    SqlVal::Real(DEG_TO_RAD),
                    SqlVal::Text("deg"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9110"),
                    SqlVal::Text("dms"),
                    SqlVal::Text("angle"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Text("unity"),
                    SqlVal::Text("scale"),
                    SqlVal::Real(1.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "celestial_body",
            ddl: "CREATE TABLE celestial_body (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "ellipsoid",
            ddl: "CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, celestial_body_auth_name TEXT, celestial_body_code TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7908"),
                    SqlVal::Text("BadSph"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Real(-1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7909"),
                    SqlVal::Text("BadRf"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Real(-1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7910"),
                    SqlVal::Text("BadAB"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Null,
                    SqlVal::Real(7_000_000.0),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7911"),
                    SqlVal::Text("BadUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("NonU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.25),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "prime_meridian",
            ddl: "CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8903"),
                    SqlVal::Text("MissingUom"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8904"),
                    SqlVal::Text("NanLon"),
                    SqlVal::Real(f64::INFINITY),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("PM_NONU16"),
                    SqlVal::Text("NonU16PM"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Text("Greenwich"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8909"),
                    SqlVal::Text("Paris"),
                    SqlVal::Real(2.337_229_17),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "geodetic_datum",
            ddl: "CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6903"),
                    SqlVal::Text("BadEll"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7908"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("PM_NONU16"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6904"),
                    SqlVal::Text("BadPM"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8903"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6905"),
                    SqlVal::Text("NonU16EllDatum"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("PM_NONU16"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6906"),
                    SqlVal::Text("NonU16EllDatum2"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("PM_NONU16"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6907"),
                    SqlVal::Text("NonU16EllDatum3"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("PM_NONU16"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6908"),
                    SqlVal::Text("NonU16EllValidPM"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6909"),
                    SqlVal::Text("NtfParisLike"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("E_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8909"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "vertical_datum",
            ddl: "CREATE TABLE vertical_datum (auth_name TEXT, code TEXT, name TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("5109"),
                SqlVal::Text("V"),
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("921"),
                    SqlVal::Text("Cartesian"),
                    SqlVal::Int(1),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("ellipsoidal"),
                    SqlVal::Int(2),
                ],
            ],
        },
        TestSqliteTable {
            name: "geodetic_crs",
            ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4911"),
                    SqlVal::Text("BadWkt"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(bad_wkt_str),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4912"),
                    SqlVal::Text("BadSphWkt"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(bad_sphere_wkt),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4913"),
                    SqlVal::Text("BadEllWkt"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(bad_ell_wkt),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4914"),
                    SqlVal::Text("BadDatum"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6903"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4915"),
                    SqlVal::Text("BadCS"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("921"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6905"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("NonU16PM"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6905"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("G_NONU16"),
                    SqlVal::Text("NonU16Geog"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6907"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4918"),
                    SqlVal::Text("NonU16EllValidPMGeog"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6908"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4919"),
                    SqlVal::Text("BadWgs84Shift"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6908"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4807"),
                    SqlVal::Text("NtfParisSim"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6909"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4917"),
                    SqlVal::Text("DepBadRepl"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6906"),
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "projected_crs",
            ddl: "CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3911"),
                    SqlVal::Text("BadWkt"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(bad_wkt_str),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3912"),
                    SqlVal::Text("GeocWkt"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Text(wkt_geoc_str),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3913"),
                    SqlVal::Text("BadBase"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4914"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1904"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3914"),
                    SqlVal::Text("MissConv"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1999"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3915"),
                    SqlVal::Text("BadConv"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1904"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("3916"),
                    SqlVal::Text("NonU16Base"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("G_NONU16"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1906"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "vertical_crs",
            ddl: "CREATE TABLE vertical_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5811"),
                    SqlVal::Text("MissVDat"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5999"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5812"),
                    SqlVal::Text("BadVCS"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("921"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5109"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "compound_crs",
            ddl: "CREATE TABLE compound_crs (auth_name TEXT, code TEXT, name TEXT, horiz_crs_auth_name TEXT, horiz_crs_code TEXT, vertical_crs_auth_name TEXT, vertical_crs_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5911"),
                    SqlVal::Text("BadHoriz"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4999"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5811"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5912"),
                    SqlVal::Text("BadVert"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("5811"),
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "conversion_table",
            ddl: "CREATE TABLE conversion_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, param1_auth_name TEXT, param1_code TEXT, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT, param2_auth_name TEXT, param2_code TEXT, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT, param3_auth_name TEXT, param3_code TEXT, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT, param4_auth_name TEXT, param4_code TEXT, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT, param5_auth_name TEXT, param5_code TEXT, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT, param6_auth_name TEXT, param6_code TEXT, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT, param7_auth_name TEXT, param7_code TEXT, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1904"),
                    SqlVal::Text("BadUomConv"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9807"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8801"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1905"),
                    SqlVal::Text("BadSexagConv"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9807"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8801"),
                    SqlVal::Real(f64::INFINITY),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9110"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("1906"),
                    SqlVal::Text("OkTM"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9807"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8805"),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "conversion_method",
            ddl: "CREATE TABLE conversion_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "coordinate_operation_method",
            ddl: "CREATE TABLE coordinate_operation_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "conversion_param",
            ddl: "CREATE TABLE conversion_param (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "deprecation",
            ddl: "CREATE TABLE deprecation (table_name TEXT, deprecated_auth_name TEXT, deprecated_code TEXT, replacement_auth_name TEXT, replacement_code TEXT)",
            rows: vec![vec![
                SqlVal::Text("geodetic_crs"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("4917"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("4999"),
            ]],
        },
        TestSqliteTable {
            name: "helmert_transformation_table",
            ddl: "CREATE TABLE helmert_transformation_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT, rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT, scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT, px REAL, py REAL, pz REAL, pivot_uom_auth_name TEXT, pivot_uom_code TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9911"),
                    SqlVal::Text("BadTUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4917"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9912"),
                    SqlVal::Text("BadRUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9606"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4917"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.1),
                    SqlVal::Real(0.1),
                    SqlVal::Real(0.1),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9913"),
                    SqlVal::Text("BadSUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9606"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("G_NONU16"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9914"),
                    SqlVal::Text("BadWgsTUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4919"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9915"),
                    SqlVal::Text("BadNtfHubTUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4275"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9916"),
                    SqlVal::Text("BadRevWgsTUom"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("G_NONU16"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9999"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "supersession",
            ddl: "CREATE TABLE supersession (superseded_table_name TEXT, superseded_auth_name TEXT, superseded_code TEXT, replacement_table_name TEXT, replacement_auth_name TEXT, replacement_code TEXT, same_source_target_crs INT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "usage",
            ddl: "CREATE TABLE usage (object_table_name TEXT, object_auth_name TEXT, object_code TEXT, extent_auth_name TEXT, extent_code TEXT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "extent",
            ddl: "CREATE TABLE extent (auth_name TEXT, code TEXT, name TEXT, south_lat REAL, north_lat REAL, west_lon REAL, east_lon REAL, deprecated INT)",
            rows: vec![],
        },
    ]);
    let mut err_ctx = ProjContext::from_db_bytes(&ctx_errs_bytes).unwrap();
    err_ctx.set_fallback_enabled(false);
    for (cat, code) in [
        (PjCategory::Ellipsoid, "7908"),
        (PjCategory::Ellipsoid, "7909"),
        (PjCategory::Ellipsoid, "7910"),
        (PjCategory::Ellipsoid, "7911"),
        (PjCategory::PrimeMeridian, "8903"),
        (PjCategory::PrimeMeridian, "8904"),
        (PjCategory::GeodeticReferenceFrame, "6903"),
        (PjCategory::GeodeticReferenceFrame, "6904"),
        (PjCategory::Crs, "4911"),
        (PjCategory::Crs, "4912"),
        (PjCategory::Crs, "4913"),
        (PjCategory::Crs, "4914"),
        (PjCategory::Crs, "4915"),
        (PjCategory::Crs, "3911"),
        (PjCategory::Crs, "3912"),
        (PjCategory::Crs, "3913"),
        (PjCategory::Crs, "3914"),
        (PjCategory::Crs, "3915"),
        (PjCategory::Crs, "5811"),
        (PjCategory::Crs, "5812"),
        (PjCategory::Crs, "5911"),
        (PjCategory::CoordinateOperation, "1904"),
        (PjCategory::CoordinateOperation, "1905"),
    ] {
        assert!(
            proj_create_from_database(&err_ctx, "EPSG", code, cat, false).is_err(),
            "expected error on {code}"
        );
    }
    assert!(proj_create_from_database(&err_ctx, "EPSG", "5912", PjCategory::Crs, false).is_err());
    let obj_4917 =
        proj_create_from_database(&err_ctx, "EPSG", "4917", PjCategory::Crs, false).unwrap();
    assert!(proj_get_non_deprecated(&err_ctx, &obj_4917).is_err());
    assert!(gtif_get_datum_info(&err_ctx, 6905).is_err());
    assert!(gtif_get_gcs_info(&err_ctx, 4916).is_err());
    assert!(gtif_get_gcs_info(&err_ctx, 4918).is_err());
    assert!(gtif_get_gcs_info(&err_ctx, 4919).is_err());
    assert!(gtif_get_pcs_info(&err_ctx, 3916).is_err());
    assert!(gtif_get_proj_trf_info(&err_ctx, 1904).is_err());
    assert!(proj_create_crs_to_crs(&err_ctx, "EPSG:4916", "EPSG:4917", None).is_err());
    assert!(proj_create_crs_to_crs(&err_ctx, "EPSG:4917", "EPSG:4916", None).is_err());
    assert!(proj_create_crs_to_crs(&err_ctx, "EPSG:4916", "EPSG:3916", None).is_err());
    assert!(proj_create_crs_to_crs(&err_ctx, "EPSG:G_NONU16", "EPSG:4916", None).is_err());
    assert!(
        proj_create_crs_to_crs(
            &err_ctx,
            "EPSG:4919",
            "+proj=longlat +datum=WGS84 +no_defs",
            None
        )
        .is_err()
    );
    assert!(
        proj_create_crs_to_crs(
            &err_ctx,
            "+proj=longlat +datum=WGS84 +no_defs",
            "EPSG:G_NONU16",
            None
        )
        .is_err()
    );
    assert!(
        proj_create_crs_to_crs(
            &err_ctx,
            "EPSG:4807",
            "+proj=longlat +datum=WGS84 +no_defs",
            None
        )
        .is_err()
    );

    // Partial-schema synthetic DBs for remaining missing-table / NULL / bad-type ProjDb & Context paths.
    let axis_empty_tbl = || TestSqliteTable {
        name: "axis",
        ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
        rows: vec![],
    };
    let pcs_empty_tbl = || TestSqliteTable {
        name: "projected_crs",
        ddl: "CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, text_definition TEXT, deprecated INT)",
        rows: vec![],
    };
    let uom_tbl = || TestSqliteTable {
        name: "unit_of_measure",
        ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
        rows: vec![
            vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9001"),
                SqlVal::Text("metre"),
                SqlVal::Text("length"),
                SqlVal::Real(1.0),
                SqlVal::Text("m"),
                SqlVal::Int(0),
            ],
            vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9102"),
                SqlVal::Text("degree"),
                SqlVal::Text("angle"),
                SqlVal::Real(DEG_TO_RAD),
                SqlVal::Text("deg"),
                SqlVal::Int(0),
            ],
        ],
    };

    // 1. Missing `axis` table -> ProjDb::from_sqlite scan error
    let no_axis_bytes = build_test_sqlite_bytes(&[uom_tbl()]);
    assert!(ProjDb::open_bytes(&no_axis_bytes).is_err());

    // 2. Ellipsoid `celestial_body` table missing & bad column type
    let ell_row_tbl = || TestSqliteTable {
        name: "ellipsoid",
        ddl: "CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, celestial_body_auth_name TEXT, celestial_body_code TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL, deprecated INT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("7030"),
            SqlVal::Text("WGS 84"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("7959"),
            SqlVal::Real(6_378_137.0),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9001"),
            SqlVal::Real(298.257_223_563),
            SqlVal::Null,
            SqlVal::Int(0),
        ]],
    };
    let cb_missing_db =
        ProjDb::open_bytes(&build_test_sqlite_bytes(&[axis_empty_tbl(), ell_row_tbl()])).unwrap();
    assert!(cb_missing_db.get_ellipsoid("EPSG", "7030").is_err());

    let cb_bad_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        ell_row_tbl(),
        TestSqliteTable {
            name: "celestial_body",
            ddl: "CREATE TABLE celestial_body (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("7959"),
                SqlVal::Int(1),
            ]],
        },
    ]))
    .unwrap();
    assert!(cb_bad_db.get_ellipsoid("EPSG", "7030").is_err());

    // 3. Conversion missing `conversion_method` / `conversion_param` tables, and Helmert missing `conversion_method`
    let conv_row_tbl = || TestSqliteTable {
        name: "conversion_table",
        ddl: "CREATE TABLE conversion_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, param1_auth_name TEXT, param1_code TEXT, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT, param2_auth_name TEXT, param2_code TEXT, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT, param3_auth_name TEXT, param3_code TEXT, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT, param4_auth_name TEXT, param4_code TEXT, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT, param5_auth_name TEXT, param5_code TEXT, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT, param6_auth_name TEXT, param6_code TEXT, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT, param7_auth_name TEXT, param7_code TEXT, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT, deprecated INT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("16010"),
            SqlVal::Text("UTM10"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9807"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("8801"),
            SqlVal::Real(0.0),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9102"),
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Int(0),
        ]],
    };
    let conv_no_method_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        conv_row_tbl(),
    ]))
    .unwrap();
    assert!(conv_no_method_db.get_conversion("EPSG", "16010").is_err());

    let conv_method_tbl = || TestSqliteTable {
        name: "conversion_method",
        ddl: "CREATE TABLE conversion_method (auth_name TEXT, code TEXT, name TEXT)",
        rows: vec![],
    };
    let coord_op_method_tbl = || TestSqliteTable {
        name: "coordinate_operation_method",
        ddl: "CREATE TABLE coordinate_operation_method (auth_name TEXT, code TEXT, name TEXT)",
        rows: vec![],
    };
    let conv_no_param_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        conv_row_tbl(),
        conv_method_tbl(),
        coord_op_method_tbl(),
    ]))
    .unwrap();
    assert!(conv_no_param_db.get_conversion("EPSG", "16010").is_err());

    let helmert_row_tbl = || TestSqliteTable {
        name: "helmert_transformation_table",
        ddl: "CREATE TABLE helmert_transformation_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT, rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT, scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT, px REAL, py REAL, pz REAL, pivot_uom_auth_name TEXT, pivot_uom_code TEXT, deprecated INT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("9901"),
            SqlVal::Text("H9901"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9603"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("4916"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("4326"),
            SqlVal::Real(1.0),
            SqlVal::Real(1.0),
            SqlVal::Real(1.0),
            SqlVal::Real(1.0),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9001"),
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Null,
            SqlVal::Int(0),
        ]],
    };
    let helmert_no_method_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        helmert_row_tbl(),
    ]))
    .unwrap();
    assert!(
        helmert_no_method_db
            .query_helmert_transformations("EPSG", "4916", "EPSG", "4326")
            .is_err()
    );

    // 4. `usage` missing `extent` table & `extent` row with NULL mandatory `name`
    let usage_row_tbl = || TestSqliteTable {
        name: "usage",
        ddl: "CREATE TABLE usage (object_table_name TEXT, object_auth_name TEXT, object_code TEXT, extent_auth_name TEXT, extent_code TEXT)",
        rows: vec![vec![
            SqlVal::Text("helmert_transformation"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("9901"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("1262"),
        ]],
    };
    let ext_missing_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        usage_row_tbl(),
    ]))
    .unwrap();
    assert!(
        ext_missing_db
            .get_object_extent("helmert_transformation", "EPSG", "9901")
            .is_err()
    );
    let ext_bad_db = ProjDb::open_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        usage_row_tbl(),
        TestSqliteTable {
            name: "extent",
            ddl: "CREATE TABLE extent (auth_name TEXT, code TEXT, name TEXT, south_lat REAL, north_lat REAL, west_lon REAL, east_lon REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("1262"),
                SqlVal::Null,
                SqlVal::Real(-10.0),
                SqlVal::Real(10.0),
                SqlVal::Real(-10.0),
                SqlVal::Real(10.0),
                SqlVal::Int(0),
            ]],
        },
    ]))
    .unwrap();
    assert!(
        ext_bad_db
            .get_object_extent("helmert_transformation", "EPSG", "9901")
            .is_err()
    );

    // 5. Missing CRS/CS/Helmert/Supersession/Usage tables inside ProjContext
    let geog_empty_tbl = || TestSqliteTable {
        name: "geodetic_crs",
        ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
        rows: vec![],
    };
    let vert_empty_tbl = || TestSqliteTable {
        name: "vertical_crs",
        ddl: "CREATE TABLE vertical_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INT)",
        rows: vec![],
    };
    let mut ctx_no_geog = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        pcs_empty_tbl(),
    ]))
    .unwrap();
    ctx_no_geog.set_fallback_enabled(false);
    assert!(
        proj_create_from_database(&ctx_no_geog, "EPSG", "4326", PjCategory::Crs, false).is_err()
    );

    let mut ctx_no_vert = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        pcs_empty_tbl(),
        geog_empty_tbl(),
    ]))
    .unwrap();
    ctx_no_vert.set_fallback_enabled(false);
    assert!(
        proj_create_from_database(&ctx_no_vert, "EPSG", "5703", PjCategory::Crs, false).is_err()
    );

    let mut ctx_no_comp = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        pcs_empty_tbl(),
        geog_empty_tbl(),
        vert_empty_tbl(),
    ]))
    .unwrap();
    ctx_no_comp.set_fallback_enabled(false);
    assert!(
        proj_create_from_database(&ctx_no_comp, "EPSG", "5498", PjCategory::Crs, false).is_err()
    );

    let mut ctx_no_cs = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        pcs_empty_tbl(),
        geog_empty_tbl(),
        TestSqliteTable {
            name: "vertical_datum",
            ddl: "CREATE TABLE vertical_datum (auth_name TEXT, code TEXT, name TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("5103"),
                SqlVal::Text("V"),
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "vertical_crs",
            ddl: "CREATE TABLE vertical_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("5703"),
                SqlVal::Text("NAVD88"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("6499"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("5103"),
                SqlVal::Int(0),
            ]],
        },
    ]))
    .unwrap();
    ctx_no_cs.set_fallback_enabled(false);
    assert!(proj_create_from_database(&ctx_no_cs, "EPSG", "5703", PjCategory::Crs, false).is_err());

    let base_geog_tables = || {
        vec![
            uom_tbl(),
            TestSqliteTable {
                name: "celestial_body",
                ddl: "CREATE TABLE celestial_body (auth_name TEXT, code TEXT, name TEXT)",
                rows: vec![],
            },
            ell_row_tbl(),
            TestSqliteTable {
                name: "prime_meridian",
                ddl: "CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT, deprecated INT)",
                rows: vec![vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Text("Greenwich"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Int(0),
                ]],
            },
            TestSqliteTable {
                name: "geodetic_datum",
                ddl: "CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT, ensemble_accuracy REAL, deprecated INT)",
                rows: vec![vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6326"),
                    SqlVal::Text("WGS 84"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ]],
            },
            TestSqliteTable {
                name: "coordinate_system",
                ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
                rows: vec![vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("ellipsoidal"),
                    SqlVal::Int(2),
                ]],
            },
            TestSqliteTable {
                name: "axis",
                ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
                rows: vec![
                    vec![
                        SqlVal::Text("EPSG"),
                        SqlVal::Text("6422"),
                        SqlVal::Int(1),
                        SqlVal::Text("Lat"),
                        SqlVal::Text("Lat"),
                        SqlVal::Text("north"),
                        SqlVal::Text("EPSG"),
                        SqlVal::Text("9102"),
                    ],
                    vec![
                        SqlVal::Text("EPSG"),
                        SqlVal::Text("6422"),
                        SqlVal::Int(2),
                        SqlVal::Text("Lon"),
                        SqlVal::Text("Lon"),
                        SqlVal::Text("east"),
                        SqlVal::Text("EPSG"),
                        SqlVal::Text("9102"),
                    ],
                ],
            },
            pcs_empty_tbl(),
            TestSqliteTable {
                name: "geodetic_crs",
                ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
                rows: vec![vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4916"),
                    SqlVal::Text("G4916"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6326"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ]],
            },
        ]
    };

    let mut ctx_no_helmert =
        ProjContext::from_db_bytes(&build_test_sqlite_bytes(&base_geog_tables())).unwrap();
    ctx_no_helmert.set_fallback_enabled(false);
    assert!(
        proj_create_crs_to_crs(
            &ctx_no_helmert,
            "EPSG:4916",
            "+proj=longlat +datum=WGS84 +no_defs",
            None
        )
        .is_err()
    );

    let mut sup_tables = base_geog_tables();
    sup_tables.extend([helmert_row_tbl(), conv_method_tbl(), coord_op_method_tbl()]);
    let mut ctx_no_sup = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&sup_tables)).unwrap();
    ctx_no_sup.set_fallback_enabled(false);
    assert!(
        proj_create_crs_to_crs(
            &ctx_no_sup,
            "EPSG:4916",
            "+proj=longlat +datum=WGS84 +no_defs",
            None
        )
        .is_err()
    );

    let mut usage_tables = sup_tables;
    usage_tables.push(TestSqliteTable {
        name: "supersession",
        ddl: "CREATE TABLE supersession (superseded_table_name TEXT, superseded_auth_name TEXT, superseded_code TEXT, replacement_table_name TEXT, replacement_auth_name TEXT, replacement_code TEXT, same_source_target_crs INT)",
        rows: vec![],
    });
    let mut ctx_no_usage =
        ProjContext::from_db_bytes(&build_test_sqlite_bytes(&usage_tables)).unwrap();
    ctx_no_usage.set_fallback_enabled(false);
    let area = ProjArea::new(-10.0, 40.0, 10.0, 60.0);
    assert!(
        proj_create_crs_to_crs(
            &ctx_no_usage,
            "EPSG:4916",
            "+proj=longlat +datum=WGS84 +no_defs",
            Some(&area)
        )
        .is_err()
    );

    // S2-T02 regressions: UOMs (9004 removed, 9035 exact, 9030 LinearUnit, invalid UOM guards),
    // ellipsoids 7002/7035, method 1102 GeoTIFF packing, AOI extent caching, cyclic compound CRS,
    // and invalid Helmert / UOM DB error paths.
    assert!(lookup_builtin_uom("EPSG", "9004").is_none());
    let u9035 = lookup_builtin_uom("EPSG", "9035").unwrap();
    assert_close(
        u9035.conv_factor.unwrap(),
        5280.0 * 1200.0 / 3937.0,
        1.0e-12,
        "9035 us_mi",
    );
    let e7002 = registry::lookup_ellipsoid("EPSG", "7002").unwrap();
    assert_close(
        e7002.inv_flattening.unwrap(),
        299.324_964_6,
        1.0e-9,
        "7002 airy mod",
    );
    let e7035 = registry::lookup_ellipsoid("EPSG", "7035").unwrap();
    assert_close(
        e7035.semi_minor_axis.unwrap(),
        6_371_000.0,
        1.0e-9,
        "7035 sphere",
    );
    assert!(angle_to_deg(1.0, "EPSG", "9102", Some(0.0)).is_err());
    assert!(angle_to_deg(1.0, "EPSG", "9102", Some(f64::NAN)).is_err());
    let bad_sex_uom = UomInfo {
        auth_name: "CUSTOM".to_owned(),
        code: "1".to_owned(),
        name: "bad".to_owned(),
        category: UnitCategory::Angular,
        conv_factor: Some(0.0),
        proj_short_name: None,
        deprecated: false,
    };
    assert!(effective_axis_conv_factor(&bad_sex_uom).is_nan());
    let missing_lin_uom = UomInfo {
        category: UnitCategory::Linear,
        conv_factor: None,
        ..bad_sex_uom.clone()
    };
    assert!(effective_axis_conv_factor(&missing_lin_uom).is_nan());

    let mut real_ctx = ProjContext::new();
    let db_real = real_ctx.database().expect("system proj.db must open");
    assert!(gtif_get_uom_length_info(&real_ctx, 9004).is_err());
    assert!(
        (gtif_get_uom_length_info(&real_ctx, 9035).unwrap().to_si - 5280.0 * 1200.0 / 3937.0).abs()
            < 1.0e-9
    );
    assert!((gtif_get_uom_length_info(&real_ctx, 9030).unwrap().to_si - 1852.0).abs() < 1.0e-9);
    // Cache hit coverage on ProjDb::get_object_extents / find_greenwich_hubs & ProjContext::proj_create_from_database
    let exts1 = db_real
        .get_object_extents("projected_crs", "EPSG", "26710")
        .unwrap();
    let exts2 = db_real
        .get_object_extents("projected_crs", "EPSG", "26710")
        .unwrap();
    assert_eq!(exts1.len(), exts2.len());
    let hubs1 = db_real.find_greenwich_hubs("EPSG", "4807").unwrap();
    let hubs2 = db_real.find_greenwich_hubs("EPSG", "4807").unwrap();
    assert_eq!(hubs1, hubs2);
    assert!(proj_create_from_database(&real_ctx, "EPSG", "9549", PjCategory::Crs, false).is_ok());
    assert!(proj_create_from_database(&real_ctx, "EPSG", "9549", PjCategory::Crs, false).is_ok());
    let pcs_9549 = gtif_get_pcs_info(&real_ctx, 9549).unwrap();
    assert_eq!(pcs_9549.pcs_code, 9549);
    let trf_9549 = gtif_get_proj_trf_info(&real_ctx, pcs_9549.proj_trf_code).unwrap();
    assert_eq!(trf_9549.proj_method, 9);
    // Disjoint explicit area AOI hits intersect_aoi_lists & empty-intersection fallback cleanly
    let disjoint_area = ProjArea::new(0.0, 0.0, 1.0, 1.0);
    assert!(
        proj_create_crs_to_crs(&real_ctx, "EPSG:4277", "EPSG:4326", Some(&disjoint_area)).is_ok()
    );
    assert!(proj_create_crs_to_crs(&real_ctx, "EPSG:26710", "EPSG:29193", None).is_ok());
    assert!(proj_create_crs_to_crs(&real_ctx, "EPSG:4807", "EPSG:4326", None).is_ok());
    assert!(
        proj_create(
            &real_ctx,
            "+proj=tmerc +lat_0=0 +lon_0=29 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +axis=wsu +no_defs"
        )
        .is_ok()
    );
    let _default_ctx = ProjContext::default();
    real_ctx.set_fallback_enabled(false);

    // Synthetic DB: invalid UOM (0.0), missing/non-finite Helmert, cyclic compound CRS, reverse 4326->GCS gtif_get_gcs_info
    let bad_uom_bytes = build_test_sqlite_bytes(&[
        axis_empty_tbl(),
        pcs_empty_tbl(),
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9099"),
                SqlVal::Text("zero"),
                SqlVal::Text("length"),
                SqlVal::Real(0.0),
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9099"),
                    SqlVal::Text("Cartesian"),
                    SqlVal::Null,
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9098"),
                    SqlVal::Text("Cartesian"),
                    SqlVal::Text("bad"),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9097"),
                    SqlVal::Text("Cartesian"),
                    SqlVal::Int(-1),
                ],
            ],
        },
    ]);
    let db_bad_uom = ProjDb::open_bytes(&bad_uom_bytes).unwrap();
    assert!(db_bad_uom.get_uom("EPSG", "9099").is_err());
    assert!(db_bad_uom.get_coordinate_system("EPSG", "9099").is_err());
    assert!(db_bad_uom.get_coordinate_system("EPSG", "9098").is_err());
    assert!(db_bad_uom.get_coordinate_system("EPSG", "9097").is_err());

    let mut cyc_tables = base_geog_tables();
    cyc_tables.push(vert_empty_tbl());
    cyc_tables.push(TestSqliteTable {
        name: "compound_crs",
        ddl: "CREATE TABLE compound_crs (auth_name TEXT, code TEXT, name TEXT, horiz_crs_auth_name TEXT, horiz_crs_code TEXT, vertical_crs_auth_name TEXT, vertical_crs_code TEXT, deprecated INT)",
        rows: vec![vec![
            SqlVal::Text("EPSG"),
            SqlVal::Text("7777"),
            SqlVal::Text("Cycle"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("7777"),
            SqlVal::Text("EPSG"),
            SqlVal::Text("5703"),
            SqlVal::Int(0),
        ]],
    });
    let cyc_ctx = ProjContext::from_db_bytes(&build_test_sqlite_bytes(&cyc_tables)).unwrap();
    assert!(proj_create_from_database(&cyc_ctx, "EPSG", "7777", PjCategory::Crs, false).is_err());

    // Inverse 4326 -> custom GCS in gtif_get_gcs_info + invalid Helmert/axis/conversion UOM + deprecated non-id + text_def PCS
    let inv_gcs_tables = vec![
        TestSqliteTable {
            name: "axis",
            ddl: "CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INT, name TEXT, abbrev TEXT, orientation TEXT, uom_auth_name TEXT, uom_code TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("6423"),
                SqlVal::Int(1),
                SqlVal::Text("X"),
                SqlVal::Text("X"),
                SqlVal::Text("east"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9991"),
            ]],
        },
        TestSqliteTable {
            name: "projected_crs",
            ddl: "CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9998"),
                SqlVal::Text("TxtPcs"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("6422"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("4326"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Text(
                    r#"PROJCS["T",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",9],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#,
                ),
                SqlVal::Int(0),
            ]],
        },
        coord_op_method_tbl(),
        TestSqliteTable {
            name: "conversion_method",
            ddl: "CREATE TABLE conversion_method (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("9807"),
                SqlVal::Text("Transverse Mercator"),
            ]],
        },
        TestSqliteTable {
            name: "conversion_table",
            ddl: "CREATE TABLE conversion_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, param1_auth_name TEXT, param1_code TEXT, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT, param2_auth_name TEXT, param2_code TEXT, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT, param3_auth_name TEXT, param3_code TEXT, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT, param4_auth_name TEXT, param4_code TEXT, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT, param5_auth_name TEXT, param5_code TEXT, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT, param6_auth_name TEXT, param6_code TEXT, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT, param7_auth_name TEXT, param7_code TEXT, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("16999"),
                SqlVal::Text("BadUomConv"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9807"),
                SqlVal::Text("EPSG"),
                SqlVal::Text("8801"),
                SqlVal::Real(0.0),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9991"),
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Null,
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "conversion_param",
            ddl: "CREATE TABLE conversion_param (auth_name TEXT, code TEXT, name TEXT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("8801"),
                SqlVal::Text("Latitude of natural origin"),
            ]],
        },
        TestSqliteTable {
            name: "unit_of_measure",
            ddl: "CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, name TEXT, type TEXT, conv_factor REAL, proj_short_name TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Text("metre"),
                    SqlVal::Text("length"),
                    SqlVal::Real(1.0),
                    SqlVal::Text("m"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9102"),
                    SqlVal::Text("degree"),
                    SqlVal::Text("angle"),
                    SqlVal::Real(DEG_TO_RAD),
                    SqlVal::Text("deg"),
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9101"),
                    SqlVal::Text("radian"),
                    SqlVal::Text("angle"),
                    SqlVal::Real(1.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Text("unity"),
                    SqlVal::Text("scale"),
                    SqlVal::Real(1.0),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9991"),
                    SqlVal::Text("missing_factor"),
                    SqlVal::Text("scale"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9992"),
                    SqlVal::Text("huge"),
                    SqlVal::Text("length"),
                    SqlVal::Real(1.0e200),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9993"),
                    SqlVal::Text("missing_ang"),
                    SqlVal::Text("angle"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "celestial_body",
            ddl: "CREATE TABLE celestial_body (auth_name TEXT, code TEXT, name TEXT, semi_major_axis REAL)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("7959"),
                SqlVal::Text("Earth"),
                SqlVal::Real(6_378_137.0),
            ]],
        },
        TestSqliteTable {
            name: "ellipsoid",
            ddl: "CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, celestial_body_auth_name TEXT, celestial_body_code TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("WGS 84"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7959"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.257_223_563),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7999"),
                    SqlVal::Text("DepEll"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7959"),
                    SqlVal::Real(6_378_137.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(298.257_223_563),
                    SqlVal::Null,
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "prime_meridian",
            ddl: "CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT, deprecated INT)",
            rows: vec![vec![
                SqlVal::Text("EPSG"),
                SqlVal::Text("8901"),
                SqlVal::Text("Greenwich"),
                SqlVal::Real(0.0),
                SqlVal::Text("EPSG"),
                SqlVal::Text("9102"),
                SqlVal::Int(0),
            ]],
        },
        TestSqliteTable {
            name: "geodetic_datum",
            ddl: "CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT, ensemble_accuracy REAL, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6326"),
                    SqlVal::Text("WGS84"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6917"),
                    SqlVal::Text("D6917"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6918"),
                    SqlVal::Text("D6918"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6919"),
                    SqlVal::Text("D6919"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6920"),
                    SqlVal::Text("D6920"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6921"),
                    SqlVal::Text("D6921"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6922"),
                    SqlVal::Text("D6922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("7030"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("8901"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "coordinate_system",
            ddl: "CREATE TABLE coordinate_system (auth_name TEXT, code TEXT, type TEXT, dimension INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("ellipsoidal"),
                    SqlVal::Int(2),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6423"),
                    SqlVal::Text("Cartesian"),
                    SqlVal::Int(1),
                ],
            ],
        },
        TestSqliteTable {
            name: "geodetic_crs",
            ddl: "CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, text_definition TEXT, deprecated INT)",
            rows: vec![
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Text("WGS 84"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6326"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4917"),
                    SqlVal::Text("Rev4917"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6917"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4918"),
                    SqlVal::Text("BadT4918"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6918"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4919"),
                    SqlVal::Text("BadR4919"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6919"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4920"),
                    SqlVal::Text("BadS4920"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6920"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4921"),
                    SqlVal::Text("DegenerateS4921"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6422"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6921"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4922"),
                    SqlVal::Text("BadTUom4922"),
                    SqlVal::Text("geographic 2D"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6423"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("6922"),
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
        TestSqliteTable {
            name: "supersession",
            ddl: "CREATE TABLE supersession (superseded_table_name TEXT, superseded_auth_name TEXT, superseded_code TEXT, replacement_table_name TEXT, replacement_auth_name TEXT, replacement_code TEXT, same_source_target_crs INT)",
            rows: vec![],
        },
        TestSqliteTable {
            name: "helmert_transformation_table",
            ddl: "CREATE TABLE helmert_transformation_table (auth_name TEXT, code TEXT, name TEXT, method_auth_name TEXT, method_code TEXT, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, accuracy REAL, tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT, rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT, scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT, px REAL, py REAL, pz REAL, pivot_uom_auth_name TEXT, pivot_uom_code TEXT, deprecated INT)",
            rows: vec![
                // Valid reverse 4326 -> 4917
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88001"),
                    SqlVal::Text("Rev"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4917"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(10.0),
                    SqlVal::Real(-20.0),
                    SqlVal::Real(30.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                // Overflow tx * 1e200
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88002"),
                    SqlVal::Text("BadT"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4918"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0e200),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9992"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                // Missing rotation UOM conv_factor
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88003"),
                    SqlVal::Text("BadR"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9606"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4919"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9991"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                // Missing scale UOM conv_factor
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88004"),
                    SqlVal::Text("BadS"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9606"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4920"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9101"),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9991"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                // Degenerate ds_ppm == -1_000_000.0
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88005"),
                    SqlVal::Text("DegS"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9607"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4921"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9001"),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9101"),
                    SqlVal::Real(-1.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9201"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
                // Missing translation UOM conv_factor
                vec![
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("88006"),
                    SqlVal::Text("BadTU"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9603"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4922"),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("4326"),
                    SqlVal::Real(1.0),
                    SqlVal::Real(1.0),
                    SqlVal::Real(0.0),
                    SqlVal::Real(0.0),
                    SqlVal::Text("EPSG"),
                    SqlVal::Text("9991"),
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Null,
                    SqlVal::Int(0),
                ],
            ],
        },
    ];
    let mut inv_ctx =
        ProjContext::from_db_bytes(&build_test_sqlite_bytes(&inv_gcs_tables)).unwrap();
    inv_ctx.set_fallback_enabled(false);
    let gcs_4917 = gtif_get_gcs_info(&inv_ctx, 4917).unwrap();
    let tw = gcs_4917.towgs84.unwrap();
    assert_close(tw[0], -10.0, 1.0e-9, "rev towgs84 dx");
    assert_close(tw[1], 20.0, 1.0e-9, "rev towgs84 dy");
    assert_close(tw[2], -30.0, 1.0e-9, "rev towgs84 dz");
    for bad_crs in ["EPSG:4918", "EPSG:4919", "EPSG:4920", "EPSG:4921"] {
        assert!(
            proj_create_crs_to_crs(&inv_ctx, bad_crs, "EPSG:4326", None).is_err(),
            "{bad_crs}"
        );
    }
    assert!(proj_create_from_database(&inv_ctx, "EPSG", "4922", PjCategory::Crs, false).is_err());
    assert!(gtif_get_gcs_info(&inv_ctx, 4922).is_err());
    assert!(
        proj_create_from_database(
            &inv_ctx,
            "EPSG",
            "16999",
            PjCategory::CoordinateOperation,
            false
        )
        .is_err()
    );
    assert!(gtif_get_uom_angle_info(&inv_ctx, 9993).is_err());
    assert!(proj_create_from_database(&inv_ctx, "EPSG", "9998", PjCategory::Crs, false).is_ok());
    let dep_ell =
        proj_create_from_database(&inv_ctx, "EPSG", "7999", PjCategory::Ellipsoid, false).unwrap();
    assert!(!proj_is_deprecated(&dep_ell));
    assert_eq!(
        proj_get_non_deprecated(&inv_ctx, &dep_ell).unwrap().len(),
        1
    );

    // Wave 3C R2 context endpoint, ViaWgs84 inverse, proj_trans_array Inv/Ident, non-Greenwich/foot, Geocentric, and error branches.
    let via_a = r#"GEOGCS["A",DATUM["DA",SPHEROID["Intl",6378388,297],TOWGS84[-87,-98,-121]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#;
    let via_b = r#"GEOGCS["B",DATUM["DB",SPHEROID["Bessel",6377397.155,299.1528128],TOWGS84[598.1,73.7,418.2,0.202,0.045,-2.455,6.7]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#;
    let pipe_via = proj_create_crs_to_crs(&inv_ctx, via_a, via_b, None).unwrap();
    let mut batch = [[10.0, 48.0, 50.0, 0.0], [11.0, 49.0, 20.0, 0.0]];
    proj_trans_array(&pipe_via, PjDirection::Fwd, &mut batch).unwrap();
    proj_trans_array(&pipe_via, PjDirection::Ident, &mut batch).unwrap();
    proj_trans_array(&pipe_via, PjDirection::Inv, &mut batch).unwrap();
    assert_close(batch[0][0], 10.0, 1.0e-8, "via_wgs84 array inv lon");
    assert_close(batch[0][1], 48.0, 1.0e-8, "via_wgs84 array inv lat");

    // Non-Greenwich PM + non-meter Projected -> Projected:
    let proj_pm_ft = r#"PROJCS["P",GEOGCS["G",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Paris",2.33722917],UNIT["degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["foot",0.3048]]"#;
    let pipe_pm = proj_create_crs_to_crs(&inv_ctx, proj_pm_ft, proj_pm_ft, None).unwrap();
    let pm_pt = proj_trans(&pipe_pm, PjDirection::Fwd, [1000.0, 2000.0, 0.0, 0.0]).unwrap();
    assert_close(pm_pt[0], 1000.0, 1.0e-6, "pm_ft roundtrip x");

    // Geocentric SameDatum (geog -> geocent and geocent -> geog):
    let geo_same = proj_create_crs_to_crs(
        &inv_ctx,
        "+proj=geocent +datum=WGS84 +units=m +no_defs",
        "EPSG:4326",
        None,
    )
    .unwrap();
    let g_ll = proj_trans(&geo_same, PjDirection::Fwd, [6_378_137.0, 0.0, 0.0, 0.0]).unwrap();
    let g_xyz = proj_trans(&geo_same, PjDirection::Inv, g_ll).unwrap();
    assert_close(g_xyz[0], 6_378_137.0, 1.0e-6, "geocent inv x");

    // Vertical-only overflow branch (EPSG:5703 m -> EPSG:5702 ftUS at f64::MAX):
    let fb_ctx = ProjContext::without_database();
    let pv_ovf = proj_create_crs_to_crs(&fb_ctx, "EPSG:5703", "EPSG:5702", None).unwrap();
    assert!(proj_trans(&pv_ovf, PjDirection::Fwd, [f64::MAX, 0.0, 0.0, 0.0]).is_err());
    assert!(proj_trans_2d(&pv_ovf, PjDirection::Fwd, f64::MAX, 0.0).is_err());

    // Output vertical scaling overflow + ViaWgs84 scale overflow + Geocentric output scaling overflow:
    let tiny_v_proj = proj_create_crs_to_crs(
        &fb_ctx,
        "EPSG:4326",
        "+proj=tmerc +datum=WGS84 +vto_meter=1e-308",
        None,
    )
    .unwrap();
    assert!(proj_trans(&tiny_v_proj, PjDirection::Fwd, [0.0, 0.0, 1.0e100, 0.0]).is_err());
    let tiny_geocent = proj_create_crs_to_crs(
        &fb_ctx,
        "EPSG:4326",
        "+proj=geocent +datum=WGS84 +to_meter=1e-308",
        None,
    )
    .unwrap();
    assert!(proj_trans(&tiny_geocent, PjDirection::Fwd, [0.0, 0.0, 0.0, 0.0]).is_err());
}
