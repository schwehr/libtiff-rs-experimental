// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, fallback (`ProjContext::without_database()`), error, and branch-coverage tests
//! for `geotiff-normalize`.

#![allow(clippy::float_cmp)]

use std::error::Error;

use libgeotiff_core::dict::{KV_UNDEFINED, KV_USER_DEFINED, key_ids};
use libgeotiff_core::normalize::{
    GtifDefn, MAPSYS_STATE_PLANE_27, MAPSYS_STATE_PLANE_83, MAPSYS_UTM_NORTH, MAPSYS_UTM_SOUTH,
    ModelType, NormalizeError, epsg_method_to_ct, gtif_angle_string_to_dd,
    gtif_angle_string_to_dd_with_context, gtif_angle_to_dd, gtif_angle_to_dd_with_context,
    gtif_dec_to_dms, gtif_get_datum_info, gtif_get_datum_info_ex, gtif_get_defn,
    gtif_get_defn_with_context, gtif_get_ellipsoid_info, gtif_get_ellipsoid_info_ex,
    gtif_get_gcs_info, gtif_get_gcs_info_ex, gtif_get_pcs_info, gtif_get_pcs_info_ex,
    gtif_get_pm_info, gtif_get_pm_info_ex, gtif_get_proj_trf_info, gtif_get_proj_trf_info_ex,
    gtif_get_proj4_defn, gtif_get_uom_angle_info, gtif_get_uom_angle_info_ex,
    gtif_get_uom_length_info, gtif_get_uom_length_info_ex, gtif_map_sys_to_pcs,
    gtif_map_sys_to_proj, gtif_print_defn, gtif_print_defn_ex, gtif_print_defn_with_context,
    gtif_proj4_from_latlong, gtif_proj4_to_latlong, gtif_set_from_proj4,
    info::pack_libgeotiff_parms,
};
use libgeotiff_core::{GeoTiff, GeoTiffError, SimpleTags};
use proj_lite_rs::{ProjContext, ProjError, ProjLiteError, ProjParamInfo};

#[test]
fn fallback_mode_without_proj_db() {
    let ctx = ProjContext::without_database();

    assert_eq!(
        gtif_get_uom_length_info_ex(&ctx, 9001).unwrap().in_meters,
        1.0
    );
    assert!(gtif_get_uom_length_info_ex(&ctx, 0).is_err());
    assert!(gtif_get_uom_length_info_ex(&ctx, 32767).is_err());
    assert!(gtif_get_uom_length_info_ex(&ctx, 64999).is_err());

    assert!((gtif_get_uom_angle_info_ex(&ctx, 9105).unwrap().in_degrees - 0.9).abs() < 1e-12);
    assert_eq!(
        gtif_get_uom_angle_info_ex(&ctx, 9110).unwrap().in_degrees,
        1.0
    );
    assert_eq!(
        gtif_get_uom_angle_info_ex(&ctx, 9108).unwrap().uom_name,
        "degree"
    );
    assert!(gtif_get_uom_angle_info_ex(&ctx, 0).is_err());

    assert_eq!(gtif_get_pm_info_ex(&ctx, 8901).unwrap().offset_deg, 0.0);
    assert!(gtif_get_pm_info_ex(&ctx, 0).is_err());

    assert!(
        (gtif_get_ellipsoid_info_ex(&ctx, 7030).unwrap().semi_major_m - 6_378_137.0).abs() < 1e-9
    );
    assert!(gtif_get_ellipsoid_info_ex(&ctx, 0).is_err());

    assert_eq!(
        gtif_get_datum_info_ex(&ctx, 6326).unwrap().ellipsoid_code,
        7030
    );
    assert!(gtif_get_datum_info_ex(&ctx, 0).is_err());

    assert_eq!(gtif_get_gcs_info_ex(&ctx, 4326).unwrap().datum_code, 6326);
    assert!(gtif_get_gcs_info_ex(&ctx, 0).is_err());

    let trf = gtif_get_proj_trf_info_ex(&ctx, 16010).unwrap();
    assert_eq!(trf.proj_method, 9807);
    assert!((trf.parms[1] - (-123.0)).abs() < 1e-12);
    assert!(gtif_get_proj_trf_info_ex(&ctx, 0).is_err());

    let pcs = gtif_get_pcs_info_ex(&ctx, 32610).unwrap();
    assert_eq!(pcs.gcs_code, 4326);
    assert!(gtif_get_pcs_info_ex(&ctx, 0).is_err());

    // Unsupported method without database returns Err(Unsupported) rather than panicking
    let mut g = GeoTiff::new(SimpleTags::create()).unwrap();
    g.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g.key_set_short(key_ids::ProjectedCSTypeGeoKey, 32610)
        .unwrap();
    let d = gtif_get_defn_with_context(&g, &ctx);
    assert_eq!(d.ct_projection, 1);
    assert_eq!(d.zone, 10);
    let printed = gtif_print_defn_with_context(Some(&g), &d, &ctx);
    assert!(printed.contains("PCS = 32610"));
    assert!(gtif_get_pcs_info_ex(&ctx, 6933).is_err());
}

#[test]
fn model_types_methods_and_error_conversions() {
    assert_eq!(ModelType::from_code(1), Some(ModelType::Projected));
    assert_eq!(ModelType::from_code(2), Some(ModelType::Geographic));
    assert_eq!(ModelType::from_code(3), Some(ModelType::Geocentric));
    assert_eq!(ModelType::from_code(32767), Some(ModelType::UserDefined));
    assert_eq!(ModelType::from_code(99), None);

    let mut d = GtifDefn::default();
    assert_eq!(d.model_type(), Some(ModelType::UserDefined));
    d.model = 2;
    assert_eq!(d.model_type(), Some(ModelType::Geographic));

    // epsg_method_to_ct branches
    assert_eq!(epsg_method_to_ct(9807), 1);
    assert_eq!(epsg_method_to_ct(9812), 3);
    assert_eq!(epsg_method_to_ct(9813), 4);
    assert_eq!(epsg_method_to_ct(9805), 7);
    assert_eq!(epsg_method_to_ct(9802), 8);
    assert_eq!(epsg_method_to_ct(9801), 9);
    assert_eq!(epsg_method_to_ct(9820), 10);
    assert_eq!(epsg_method_to_ct(9822), 11);
    assert_eq!(epsg_method_to_ct(9829), 15);
    assert_eq!(epsg_method_to_ct(9809), 16);
    assert_eq!(epsg_method_to_ct(9823), 17);
    assert_eq!(epsg_method_to_ct(9806), 18);
    assert_eq!(epsg_method_to_ct(9840), 21);
    assert_eq!(epsg_method_to_ct(9818), 22);
    assert_eq!(epsg_method_to_ct(9811), 26);
    assert_eq!(epsg_method_to_ct(9808), 27);
    assert_eq!(epsg_method_to_ct(9834), 28);
    assert_eq!(epsg_method_to_ct(9815), 9815);

    // pack_libgeotiff_parms for methods less common in sample list (9829, 9834, 9840, unknown)
    let param = |code: &str, value: f64, cf: f64| ProjParamInfo {
        name: String::new(),
        auth_name: "EPSG".to_owned(),
        code: code.to_owned(),
        value,
        value_string: String::new(),
        unit_conv_factor: cf,
        unit_name: String::new(),
        unit_auth_name: "EPSG".to_owned(),
        unit_code: String::new(),
        unit_category: String::new(),
    };
    let deg_to_rad = core::f64::consts::PI / 180.0;
    let grad_to_rad = core::f64::consts::PI / 200.0;
    let p_9829 = pack_libgeotiff_parms(
        9829,
        &[
            param("8832", -71.0, deg_to_rad),
            param("8833", 0.0, deg_to_rad),
        ],
    );
    assert!((p_9829[0] - (-71.0)).abs() < 1e-12);
    assert_eq!(p_9829[4], 1.0);
    let p_9834 = pack_libgeotiff_parms(
        9834,
        &[
            param("8823", 30.0, deg_to_rad),
            param("8802", 10.0, deg_to_rad),
        ],
    );
    assert!((p_9834[0] - 30.0).abs() < 1e-12);
    assert!((p_9834[1] - 10.0).abs() < 1e-12);
    let p_9840 = pack_libgeotiff_parms(
        9840,
        &[
            param("8801", 52.0, grad_to_rad),
            param("8802", -5.0, deg_to_rad),
        ],
    );
    assert!((p_9840[0] - 46.8).abs() < 1e-12);
    assert!((p_9840[1] - (-5.0)).abs() < 1e-12);
    assert_eq!(pack_libgeotiff_parms(9999, &[]), [0.0; 7]);

    // MapSys overflow checks (SAFE-S2T09-001)
    assert_eq!(
        gtif_map_sys_to_proj(MAPSYS_UTM_NORTH, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_proj(MAPSYS_UTM_SOUTH, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_proj(MAPSYS_STATE_PLANE_27, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_proj(MAPSYS_STATE_PLANE_83, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_pcs(MAPSYS_UTM_NORTH, 4326, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_pcs(MAPSYS_UTM_SOUTH, 4326, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_pcs(MAPSYS_STATE_PLANE_27, 4267, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );
    assert_eq!(
        gtif_map_sys_to_pcs(MAPSYS_STATE_PLANE_83, 4269, i32::MAX),
        i32::from(KV_USER_DEFINED)
    );

    // NormalizeError coverage
    let errs = [
        NormalizeError::from(ProjLiteError::NotFound("nf".to_owned())),
        NormalizeError::from(ProjLiteError::InvalidArgument("ia".to_owned())),
        NormalizeError::from(ProjLiteError::Unsupported("us".to_owned())),
        NormalizeError::from(ProjLiteError::DatabaseUnavailable("db".to_owned())),
        NormalizeError::from(ProjLiteError::Math(ProjError::ParseError("m".to_owned()))),
        NormalizeError::from(ProjError::UnsupportedMethod("um".to_owned())),
        NormalizeError::from(ProjError::UnknownIdentifier("ui".to_owned())),
        NormalizeError::from(ProjError::InvalidParameter("ip".to_owned())),
        NormalizeError::from(ProjError::ParseError("pe".to_owned())),
        NormalizeError::from(ProjError::OutOfDomain("ood".to_owned())),
        NormalizeError::from(GeoTiffError::KeyNotFound(1024)),
    ];
    for e in &errs {
        assert!(!e.to_string().is_empty());
        assert!(e.source().is_none());
    }

    // Default context info error & success branches (including unsupported/unknown codes)
    assert!(gtif_get_pcs_info(64999).is_err());
    assert!(gtif_get_proj_trf_info(64999).is_err());
    assert!(gtif_get_gcs_info(64999).is_err());
    assert!(gtif_get_datum_info(64999).is_err());
    assert!(gtif_get_ellipsoid_info(64999).is_err());
    assert!(gtif_get_pm_info(64999).is_err());
    assert!(gtif_get_uom_length_info(9111).is_err());
    assert!(gtif_get_uom_length_info(64999).is_err());
    assert!(gtif_get_uom_angle_info(9111).is_err());
    assert!(gtif_get_uom_angle_info(64999).is_err());
    assert!(gtif_get_pcs_info(32610).is_ok());
    assert!(gtif_get_proj_trf_info(16010).is_ok());
    assert!(gtif_get_gcs_info(4326).is_ok());
    assert!(gtif_get_datum_info(6326).is_ok());
    assert!(gtif_get_ellipsoid_info(7030).is_ok());
    assert!(gtif_get_pm_info(8901).is_ok());
    assert!(gtif_get_uom_length_info(9001).is_ok());
    assert!(gtif_get_uom_angle_info(9102).is_ok());
}

#[test]
fn angle_and_dms_edge_cases() {
    let ctx = ProjContext::without_database();
    assert!(gtif_angle_to_dd(f64::NAN, 9102).is_nan());
    assert_eq!(gtif_angle_to_dd_with_context(&ctx, 12.0, -5), 12.0);
    assert_eq!(gtif_angle_to_dd_with_context(&ctx, 12.0, 99999), 12.0);
    assert_eq!(gtif_angle_to_dd(12.0, 70000), 12.0);
    assert_eq!(gtif_angle_to_dd(12.0, 64999), 12.0);
    assert_eq!(gtif_angle_to_dd_with_context(&ctx, 0.0, 9110), 0.0);
    assert!((gtif_angle_string_to_dd("1e-2", 9102) - 0.01).abs() < 1e-15);
    assert!((gtif_angle_string_to_dd("1e", 9102) - 1.0).abs() < 1e-14);
    assert!((gtif_angle_string_to_dd("  +42.5x", 9102) - 42.5).abs() < 1e-13);
    assert_eq!(gtif_angle_string_to_dd_with_context(&ctx, ".", 9102), 0.0);
    assert_eq!(gtif_angle_string_to_dd("-0d 0' 0\"", 9110), 0.0);

    assert_eq!(gtif_dec_to_dms(f64::INFINITY, "Lat", 2), "");
    assert_eq!(gtif_dec_to_dms(400.0, "Long", 2), "");
    assert_eq!(gtif_dec_to_dms(-0.000_01, "Long", 2), "  0d 0' 0.04\"W");
    assert_eq!(gtif_dec_to_dms(89.999_999_9, "Lat", 0), " 90d 0'  0\"N");
    assert_eq!(gtif_dec_to_dms(12.499_999_9, "Lat", 2), " 12d30' 0.00\"N");
    assert_eq!(gtif_dec_to_dms(12.5, "Lat", 3), " 12d30' 0.000\"N");
}

#[test]
fn defn_print_and_proj4_edge_cases() {
    // GeogLinearUnitsGeoKey fallback when Projected units absent + User-Defined PM/Ellipsoid/Citation/Version 1.1
    let mut g = GeoTiff::new(SimpleTags::create()).unwrap();
    g.set_version_1_1().unwrap();
    g.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
    g.key_set_short(key_ids::GeogGeodeticDatumGeoKey, 6326)
        .unwrap();
    g.key_set_short(key_ids::GeogLinearUnitsGeoKey, 9002)
        .unwrap();
    g.key_set_short(key_ids::GeogPrimeMeridianGeoKey, 8903)
        .unwrap();
    let d = gtif_get_defn(&g);
    assert_eq!(d.uom_length, 9002);
    assert_eq!(d.pm, 8903);
    assert!(gtif_get_proj4_defn(&d).starts_with("+proj=latlong "));
    let s = gtif_print_defn(&d);
    assert!(s.contains("9002/foot"));

    // Geographic round-trip transform via gtif_proj4_from_latlong / to_latlong
    let mut coords = [(-122.0, 37.5), (10.0, -20.0)];
    gtif_proj4_from_latlong(&d, &mut coords).unwrap();
    gtif_proj4_to_latlong(&d, &mut coords).unwrap();
    assert!((coords[0].0 - (-122.0)).abs() < 1e-9);

    // Non-standard ProjParmId fallback formatting in gtif_print_defn & unrecognized CT/Projection
    let mut custom = GtifDefn {
        defn_set: true,
        pcs: 65000,
        proj_code: 65000,
        gcs: 65000,
        datum: 65000,
        ellipsoid: 65000,
        pm: 65000,
        uom_length: 64999,
        uom_length_in_meters: 2.0,
        semi_major: 6_378_000.0,
        semi_minor: 6_356_000.0,
        n_parms: 1,
        ..GtifDefn::default()
    };
    custom.proj_parm_id[0] = 3099;
    custom.proj_parm[0] = 1.25;
    let out = gtif_print_defn(&custom);
    assert!(out.contains("Unknown-3099: 1.250000"));
    assert!(out.contains("Unknown-64999"));

    // Empty / unsupported PROJ.4 transform errors
    let empty_defn = GtifDefn::default();
    assert_eq!(gtif_get_proj4_defn(&empty_defn), "");
    assert!(gtif_proj4_to_latlong(&empty_defn, &mut [(-1.0, 1.0)]).is_err());
    assert!(gtif_proj4_from_latlong(&empty_defn, &mut [(-1.0, 1.0)]).is_err());
    assert_eq!(
        gtif_get_proj4_defn(&GtifDefn {
            defn_set: true,
            ct_projection: 27,
            ..GtifDefn::default()
        }),
        ""
    );
    assert_eq!(
        gtif_get_proj4_defn(&GtifDefn {
            defn_set: true,
            model: 1,
            ct_projection: 32767,
            ..GtifDefn::default()
        }),
        ""
    );

    // gtif_set_from_proj4 error branches & KV_UNDEFINED edge keys
    let mut g2 = GeoTiff::new(SimpleTags::create()).unwrap();
    assert!(gtif_set_from_proj4(&mut g2, "+datum=WGS84").is_err());
    assert!(gtif_set_from_proj4(&mut g2, "+proj=utm +datum=WGS84").is_err());
    assert!(gtif_set_from_proj4(&mut g2, "+proj=tmerc +a=6378388").is_ok());

    let mut g3 = GeoTiff::new(SimpleTags::create()).unwrap();
    g3.key_set_short(key_ids::GTModelTypeGeoKey, KV_UNDEFINED)
        .unwrap();
    g3.key_set_short(key_ids::ProjectedCSTypeGeoKey, KV_USER_DEFINED)
        .unwrap();
    let d3 = gtif_get_defn(&g3);
    assert!(d3.defn_set);
    assert_eq!(d3.model, 32767);

    // gtif_print_defn_ex with Some(gtif) and unknown/partial codes
    let mut g4 = GeoTiff::new(SimpleTags::create()).unwrap();
    g4.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g4.key_set_short(key_ids::ProjCoordTransGeoKey, 7).unwrap();
    g4.key_set_double(key_ids::ProjNatOriginLatGeoKey, 10.0)
        .unwrap();
    g4.key_set_double(key_ids::ProjNatOriginLongGeoKey, 20.0)
        .unwrap();
    let mut d4 = gtif_get_defn(&g4);
    assert!(gtif_print_defn_ex(Some(&g4), &d4).contains("Projection Method: CT_Mercator"));
    let p_merc = gtif_get_proj4_defn(&d4);
    assert!(
        p_merc.contains("+proj=merc")
            && p_merc.contains("+lat_ts=10.000000000")
            && p_merc.contains("+k=1.000000")
    );

    // CT=9815 format_g16 normal / integer-dot / no-dot(1.5e15) / tiny / zero / huge numbers
    d4.ct_projection = 9815;
    d4.n_parms = 7;
    d4.proj_parm = [46.95, 100.0, 1e-6, 0.0, 1e17, 0.0, 1.5e15, 0.0, 0.0, 0.0];
    let p_9815 = gtif_get_proj4_defn(&d4);
    assert!(p_9815.contains("+proj=omerc"));
    assert!(p_9815.contains("+lonc=100 ") && p_9815.contains("+alpha=1e-06 "));
    assert!(p_9815.contains("+x_0=0 ") && p_9815.contains("+k=1e+17 "));
    assert!(p_9815.contains("+y_0=1500000000000000 "));

    // S2-T09-CONF-W3C2-003: exact %.16g scientific bounds at 1e-5, -1.234567890123456e-6, 1e16
    d4.proj_parm = [
        1e-5,
        -1.234_567_890_123_456e-6,
        45.0,
        0.0,
        1.0,
        1e-5,
        1e16,
        0.0,
        0.0,
        0.0,
    ];
    let p_9815_sci = gtif_get_proj4_defn(&d4);
    assert!(p_9815_sci.contains("+lat_0=1e-05 "));
    assert!(p_9815_sci.contains("+lonc=-1.234567890123456e-06 "));
    assert!(p_9815_sci.contains("+x_0=1e-05 "));
    assert!(p_9815_sci.contains("+y_0=1e+16 "));

    // Zero TOWGS84 formatting + unknown pcs=64999
    let mut g5 = GeoTiff::new(SimpleTags::create()).unwrap();
    g5.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
    g5.key_set_short(key_ids::GeographicTypeGeoKey, 4326)
        .unwrap();
    g5.key_set_doubles(key_ids::GeogTOWGS84GeoKey, &[0.0, 0.0, 0.0])
        .unwrap();
    let d5 = gtif_get_defn(&g5);
    assert!(gtif_print_defn(&d5).contains("TOWGS84"));

    // MAX_KEYS capacity error propagation in gtif_set_from_proj4 (shorts & doubles)
    let mut g_full = GeoTiff::new(SimpleTags::create()).unwrap();
    for k in 40000_u16..40100 {
        g_full.key_set_short(k, 1).unwrap();
    }
    assert!(gtif_set_from_proj4(&mut g_full, "+proj=utm +zone=10 +datum=WGS84").is_err());

    let mut g_near_full = GeoTiff::new(SimpleTags::create()).unwrap();
    for k in 40000_u16..40097 {
        g_near_full.key_set_short(k, 1).unwrap();
    }
    assert!(
        gtif_set_from_proj4(
            &mut g_near_full,
            "+proj=tmerc +lat_0=0 +lon_0=-123 +k=0.9996 +x_0=500000 +y_0=0 +datum=WGS84"
        )
        .is_err()
    );

    // Additional coverage for unknown CT/UOMs, unrecognized datum/units, GRS80, and math errors
    let mut g_unk = GeoTiff::new(SimpleTags::create()).unwrap();
    g_unk.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g_unk
        .key_set_short(key_ids::ProjCoordTransGeoKey, 99)
        .unwrap();
    g_unk
        .key_set_short(key_ids::ProjLinearUnitsGeoKey, 64999)
        .unwrap();
    g_unk
        .key_set_short(key_ids::GeogAngularUnitsGeoKey, 64999)
        .unwrap();
    let d_unk = gtif_get_defn(&g_unk);
    assert_eq!(d_unk.ct_projection, 99);
    assert_eq!(d_unk.uom_length, 64999);
    assert_eq!(d_unk.uom_angle, 64999);

    let mut g_gl = GeoTiff::new(SimpleTags::create()).unwrap();
    g_gl.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
    g_gl.key_set_short(key_ids::GeogLinearUnitsGeoKey, 64999)
        .unwrap();
    assert_eq!(gtif_get_defn(&g_gl).uom_length, 64999);

    let mut g_p4 = GeoTiff::new(SimpleTags::create()).unwrap();
    assert!(gtif_set_from_proj4(&mut g_p4, "+proj=tmerc +lat_0=bad").is_err());
    gtif_set_from_proj4(&mut g_p4, "+proj=utm +zone=10 +ellps=GRS80 +units=mm").unwrap();
    assert_eq!(gtif_get_defn(&g_p4).ellipsoid, 7019);
    gtif_set_from_proj4(&mut g_p4, "+proj=utm +zone=10 +datum=GDA94").unwrap();

    let bad_defn = GtifDefn {
        defn_set: true,
        model: 1,
        ct_projection: 1,
        uom_length: 64999,
        uom_length_in_meters: 0.0,
        ..GtifDefn::default()
    };
    assert!(gtif_proj4_to_latlong(&bad_defn, &mut [(0.0, 0.0)]).is_err());
    assert!(gtif_proj4_from_latlong(&bad_defn, &mut [(0.0, 0.0)]).is_err());
}

#[test]
fn remediation_s2_t09_degree_uom_9816_clrk80_and_uom_length_9122() {
    // S2-T09-CONF-W3C2-001: degree units 9102 / 9122 avoid conv_factor * RAD_TO_DEG rounding drift
    let make_deg_param = |code: &str, value: f64, unit_code: &str| ProjParamInfo {
        name: String::new(),
        auth_name: "EPSG".to_owned(),
        code: code.to_owned(),
        value,
        value_string: String::new(),
        unit_conv_factor: 0.017_453_292_519_943_278,
        unit_name: "degree".to_owned(),
        unit_auth_name: "EPSG".to_owned(),
        unit_code: unit_code.to_owned(),
        unit_category: "angular".to_owned(),
    };
    let parms_9102 = pack_libgeotiff_parms(
        9815,
        &[
            make_deg_param("8811", 45.0, "9102"),
            make_deg_param("8813", 45.0, "9122"),
        ],
    );
    assert_eq!(parms_9102[0].to_bits(), 45.0_f64.to_bits());
    assert_eq!(parms_9102[2].to_bits(), 45.0_f64.to_bits());

    // S2-T09-CONF-W3C2-002: EPSG method 9816 maps to 32767 (KvUserDefined)
    assert_eq!(epsg_method_to_ct(9816), 32767);

    // S2-T09-CONF-W3C2-004: ellipsoid 7034 emits +ellps=clrk80
    let clrk80_defn = GtifDefn {
        defn_set: true,
        model: 1,
        ct_projection: 1,
        ellipsoid: 7034,
        uom_length: 9001,
        uom_length_in_meters: 1.0,
        ..GtifDefn::default()
    };
    assert!(gtif_get_proj4_defn(&clrk80_defn).contains("+ellps=clrk80 "));

    // S2-T09-CONF-W3C2-005: UOM 9122 / 9102 via default context return "degree" and PI/180
    let uom_9122 = gtif_get_uom_length_info(9122).unwrap();
    assert_eq!(uom_9122.uom_name, "degree");
    assert_eq!(
        uom_9122.in_meters.to_bits(),
        (core::f64::consts::PI / 180.0).to_bits()
    );
    let uom_9102 = gtif_get_uom_length_info(9102).unwrap();
    assert_eq!(
        uom_9102.in_meters.to_bits(),
        (core::f64::consts::PI / 180.0).to_bits()
    );

    let ctx = ProjContext::new();
    if ctx.database().is_some() {
        let mut g_8065 = GeoTiff::new(SimpleTags::create()).unwrap();
        g_8065.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        g_8065
            .key_set_short(key_ids::ProjectedCSTypeGeoKey, 8065)
            .unwrap();
        let d_8065 = gtif_get_defn_with_context(&g_8065, &ctx);
        assert_eq!(d_8065.proj_parm[2].to_bits(), 45.0_f64.to_bits());
        assert!(gtif_get_proj4_defn(&d_8065).contains("+alpha=45 "));

        let mut g_22300 = GeoTiff::new(SimpleTags::create()).unwrap();
        g_22300
            .key_set_short(key_ids::GTModelTypeGeoKey, 1)
            .unwrap();
        g_22300
            .key_set_short(key_ids::ProjectedCSTypeGeoKey, 22300)
            .unwrap();
        let d_22300 = gtif_get_defn_with_context(&g_22300, &ctx);
        assert_eq!(d_22300.ct_projection, 32767);

        let mut g_24100 = GeoTiff::new(SimpleTags::create()).unwrap();
        g_24100
            .key_set_short(key_ids::GTModelTypeGeoKey, 1)
            .unwrap();
        g_24100
            .key_set_short(key_ids::ProjectedCSTypeGeoKey, 24100)
            .unwrap();
        let d_24100 = gtif_get_defn_with_context(&g_24100, &ctx);
        assert!(gtif_get_proj4_defn(&d_24100).contains("+ellps=clrk80 "));
    }
}
