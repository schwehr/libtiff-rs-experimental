// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! OGC `GeoTIFF` 1.1 (`19-008r4`) conformance suite and deterministic seed+mutation
//! fuzzing across `GeoKey` directory parsing, `gtif_import`, `PROJ.4` / WKT parsing,
//! and `proj-lite-rs` / `sqlite3-readonly-rs` DB integration paths.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use libgeotiff_core::dict::{
    EpsgDomain, EpsgNameResolver, GeoKeyEntry, GeoKeyValue as DictKeyVal, GeoTiffMetadata,
    GeoTiffVersion, KV_USER_DEFINED, PRIVATE_BASE_GEO_KEY, gtif_import, gtif_import_lines,
    gtif_print, gtif_print_with_resolver, key_code, key_ids, key_name_ex, tag_code, type_code,
    value_code, value_name_ex,
};
use libgeotiff_core::normalize::{
    gtif_angle_string_to_dd_with_context, gtif_angle_to_dd_with_context, gtif_get_datum_info_ex,
    gtif_get_defn_with_context, gtif_get_ellipsoid_info_ex, gtif_get_gcs_info_ex,
    gtif_get_pcs_info_ex, gtif_get_pm_info_ex, gtif_get_proj_trf_info_ex, gtif_get_proj4_defn,
    gtif_get_uom_angle_info_ex, gtif_get_uom_length_info_ex, gtif_print_defn_with_context,
    gtif_set_from_proj4,
};
use libgeotiff_core::{
    GeoTiff, GeoTiffHost, MemoryTiffHost, RasterType, SimpleTags, TagData, TiffFileHost,
    active_transform_method, format_geotiff_directory, image_to_pcs, image_to_pcs_3d, pcs_to_image,
    pcs_to_image_3d, pcs_to_pixel_center, pixel_center_to_pcs, raster_type, tags,
};
use libtiff_core::{IfdReadOptions, MemIo, OpenOptions, TagValue, TiffFile};
use proj_lite_rs::{
    PjCategory, PjDirection, PjType, Proj4Def, ProjContext, ProjDb, WktCrs, WktNode,
    proj_coordoperation_get_method_info, proj_create, proj_create_crs_to_crs,
    proj_create_from_database, proj_crs_get_coordinate_system, proj_crs_get_coordoperation,
    proj_crs_get_sub_crs, proj_cs_get_axis_count, proj_cs_get_axis_info, proj_get_id_code,
    proj_get_name, proj_get_type, proj_normalize_for_visualization, proj_trans, proj_trans_2d,
};

struct ContextEpsgResolver<'a>(&'a ProjContext);

impl EpsgNameResolver for ContextEpsgResolver<'_> {
    fn resolve_epsg_name(&self, domain: EpsgDomain, code: i32) -> Option<String> {
        let code_u16 = u16::try_from(code).ok()?;
        match domain {
            EpsgDomain::Crs => gtif_get_pcs_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.pcs_name)
                .or_else(|| {
                    gtif_get_gcs_info_ex(self.0, code_u16)
                        .ok()
                        .map(|i| i.gcs_name)
                }),
            EpsgDomain::Datum => gtif_get_datum_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.datum_name),
            EpsgDomain::PrimeMeridian => gtif_get_pm_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.pm_name),
            EpsgDomain::Ellipsoid => gtif_get_ellipsoid_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.ellipsoid_name),
            EpsgDomain::UnitOfMeasure => gtif_get_uom_length_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.uom_name)
                .or_else(|| {
                    gtif_get_uom_angle_info_ex(self.0, code_u16)
                        .ok()
                        .map(|i| i.uom_name)
                }),
            EpsgDomain::CoordinateOperation => gtif_get_proj_trf_info_ex(self.0, code_u16)
                .ok()
                .map(|i| i.proj_name),
        }
    }
}

fn db_context() -> ProjContext {
    let p = Path::new("/usr/share/proj/proj.db");
    assert!(p.is_file(), "/usr/share/proj/proj.db must exist");
    ProjContext::from_db_path(p).expect("open /usr/share/proj/proj.db")
}

fn build_ogc11_tiff_roundtrip(setup: impl FnOnce(&mut GeoTiff<'_>)) -> Vec<u8> {
    let io = MemIo::new();
    let mut tif = TiffFile::open(io, "w").expect("create MemIo TIFF");
    tif.set_field(256, TagValue::Longs(vec![16])).unwrap();
    tif.set_field(257, TagValue::Longs(vec![16])).unwrap();
    tif.set_field(258, TagValue::Shorts(vec![8])).unwrap();
    tif.set_field(259, TagValue::Shorts(vec![1])).unwrap();
    tif.set_field(262, TagValue::Shorts(vec![1])).unwrap();
    tif.set_field(277, TagValue::Shorts(vec![1])).unwrap();
    tif.set_field(278, TagValue::Longs(vec![16])).unwrap();
    tif.set_field(284, TagValue::Shorts(vec![1])).unwrap();
    {
        let mut gtif = GeoTiff::new(TiffFileHost(&mut tif)).expect("init GeoTiff");
        gtif.set_version_1_1().expect("set OGC 1.1");
        setup(&mut gtif);
        gtif.write_keys().expect("write GeoKeys");
    }
    let zeros = vec![0u8; 256];
    tif.write_encoded_strip(0, &zeros).unwrap();
    let mem = tif.close().expect("flush TIFF");
    mem.into_vec()
}

#[test]
fn ogc11_geographic_2d_vectors() {
    let db_ctx = db_context();
    let fb_ctx = ProjContext::without_database();

    // OGC GeoTIFF 1.1 key symbolic names differ from GeoTIFF 1.0
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::GeodeticCRSGeoKey),
        "GeodeticCRSGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::GeodeticCitationGeoKey),
        "GeodeticCitationGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::GeodeticDatumGeoKey),
        "GeodeticDatumGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::PrimeMeridianGeoKey),
        "PrimeMeridianGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::EllipsoidGeoKey),
        "EllipsoidGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::ProjectedCRSGeoKey),
        "ProjectedCRSGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::ProjMethodGeoKey),
        "ProjMethodGeoKey"
    );
    assert_eq!(
        key_name_ex(GeoTiffVersion::GEOTIFF_1_1, key_ids::VerticalGeoKey),
        "VerticalGeoKey"
    );

    for (epsg, expected_datum, expected_ell) in [
        (4326_u16, 6326_i32, 7030_i32), // WGS 84
        (4269_u16, 6269_i32, 7019_i32), // NAD83
        (4258_u16, 6258_i32, 7019_i32), // ETRS89
    ] {
        let tiff_bytes = build_ogc11_tiff_roundtrip(|gtif| {
            gtif.key_set_short(key_ids::GTModelTypeGeoKey, 2).unwrap();
            gtif.key_set_short(key_ids::GTRasterTypeGeoKey, 1).unwrap();
            gtif.key_set_short(key_ids::GeodeticCRSGeoKey, epsg)
                .unwrap();
            gtif.key_set_ascii(key_ids::GeodeticCitationGeoKey, &format!("EPSG:{epsg}"))
                .unwrap();
        });

        let mut reopened = TiffFile::open(MemIo::from_vec(tiff_bytes), "r").unwrap();
        let gtif = GeoTiff::new(TiffFileHost(&mut reopened)).unwrap();
        let (ver, count) = gtif.directory_info();
        assert_eq!(ver, [1, 1, 1]);
        assert_eq!(count, 4);

        let defn_db = gtif_get_defn_with_context(&gtif, &db_ctx);
        let defn_fb = gtif_get_defn_with_context(&gtif, &fb_ctx);
        assert_eq!(defn_db.model, 2);
        assert_eq!(defn_db.gcs, i32::from(epsg));
        assert_eq!(defn_db.datum, expected_datum);
        assert_eq!(defn_db.ellipsoid, expected_ell);
        assert_eq!(defn_db.datum, defn_fb.datum);
        assert_eq!(defn_db.ellipsoid, defn_fb.ellipsoid);
        assert!((defn_db.semi_major - defn_fb.semi_major).abs() < 1e-9);
        assert!((defn_db.semi_minor - defn_fb.semi_minor).abs() < 1e-9);

        // Print + import round-trip under OGC 1.1 naming
        let mut meta = GeoTiffMetadata {
            version: GeoTiffVersion::GEOTIFF_1_1,
            ..GeoTiffMetadata::default()
        };
        meta.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 2));
        meta.set_key(GeoKeyEntry::short(key_ids::GTRasterTypeGeoKey, 1));
        meta.set_key(GeoKeyEntry::short(key_ids::GeodeticCRSGeoKey, epsg));
        meta.set_key(GeoKeyEntry::ascii(
            key_ids::GeodeticCitationGeoKey,
            format!("EPSG:{epsg}"),
        ));
        let resolver = ContextEpsgResolver(&db_ctx);
        let printed = gtif_print_with_resolver(&meta, Some(&resolver));
        assert!(printed.contains("Key_Revision: 1.1"));
        assert!(printed.contains("GeodeticCRSGeoKey"));
        let imported = gtif_import(&printed).expect("re-import OGC 1.1 text");
        assert_eq!(imported.version, GeoTiffVersion::GEOTIFF_1_1);
        assert_eq!(imported.keys.len(), 4);
    }
}

#[test]
fn ogc11_projected_crs_families_and_db_vs_fallback_parity() {
    let db_ctx = db_context();
    let fb_ctx = ProjContext::without_database();

    // Shared DB + fallback EPSG projected CRSs + DB-only EPSG:3035 (ETRS89-extended / LAEA Europe)
    let shared_pcs = [
        ("EPSG:4326", 32610_u16, 1_i32, (-122.4, 37.8)), // UTM 10N (TM)
        ("EPSG:4326", 32633_u16, 1_i32, (14.5, 48.2)),   // UTM 33N (TM)
        ("EPSG:4326", 3857_u16, 7_i32, (-122.4, 37.8)),  // Pseudo-Mercator
        ("EPSG:4269", 5070_u16, 11_i32, (-96.0, 39.0)), // NAD83 / Conus Albers (CT_AlbersEqualArea)
        ("EPSG:4326", 2154_u16, 8_i32, (2.35, 48.85)), // RGF93 / Lambert-93 (CT_LambertConfConic_2SP)
        ("EPSG:4326", 27700_u16, 1_i32, (-1.5, 52.5)), // OSGB36 / BNG (CT_TransverseMercator)
        ("EPSG:4326", 3031_u16, 15_i32, (15.0, -75.0)), // Antarctic Polar Stereographic (CT_PolarStereographic)
        ("EPSG:4326", 3413_u16, 15_i32, (-45.0, 72.0)), // NSIDC North Polar Stereographic
    ];

    for (src_crs, pcs_code, expected_ct, (lon, lat)) in shared_pcs {
        let mut st = SimpleTags::create();
        let mut gtif = GeoTiff::new(&mut st).unwrap();
        gtif.set_version_1_1().unwrap();
        gtif.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        gtif.key_set_short(key_ids::ProjectedCRSGeoKey, pcs_code)
            .unwrap();
        gtif.write_keys().unwrap();

        let d_db = gtif_get_defn_with_context(&gtif, &db_ctx);
        let d_fb = gtif_get_defn_with_context(&gtif, &fb_ctx);

        assert_eq!(d_db.ct_projection, expected_ct, "PCS {pcs_code}");
        assert_eq!(
            d_db.ct_projection, d_fb.ct_projection,
            "CT parity {pcs_code}"
        );
        assert_eq!(d_db.pcs, d_fb.pcs);
        assert_eq!(d_db.gcs, d_fb.gcs);
        assert_eq!(d_db.datum, d_fb.datum);
        assert_eq!(d_db.ellipsoid, d_fb.ellipsoid);
        assert_eq!(d_db.uom_length, d_fb.uom_length);
        assert_eq!(d_db.map_sys, d_fb.map_sys);
        assert_eq!(d_db.zone, d_fb.zone);
        for idx in 0..7 {
            assert!(
                (d_db.proj_parm[idx] - d_fb.proj_parm[idx]).abs() < 1e-9,
                "PCS {pcs_code} parm[{idx}]: {} vs {}",
                d_db.proj_parm[idx],
                d_fb.proj_parm[idx]
            );
        }

        assert_eq!(
            gtif_print_defn_with_context(Some(&gtif), &d_db, &db_ctx),
            gtif_print_defn_with_context(Some(&gtif), &d_fb, &fb_ctx),
            "GTIFPrintDefn parity for PCS {pcs_code}"
        );

        // Coordinate pipeline parity (DB vs fallback)
        let crs_id = format!("EPSG:{pcs_code}");
        let pipe_db = proj_normalize_for_visualization(
            &db_ctx,
            &proj_create_crs_to_crs(&db_ctx, src_crs, &crs_id, None).unwrap(),
        );
        let pipe_fb = proj_normalize_for_visualization(
            &fb_ctx,
            &proj_create_crs_to_crs(&fb_ctx, src_crs, &crs_id, None).unwrap(),
        );
        let (x_db, y_db) = proj_trans_2d(&pipe_db, PjDirection::Fwd, lon, lat).unwrap();
        let (x_fb, y_fb) = proj_trans_2d(&pipe_fb, PjDirection::Fwd, lon, lat).unwrap();
        assert!(
            (x_db - x_fb).abs() < 1e-6 && (y_db - y_fb).abs() < 1e-6,
            "proj_trans parity for PCS {pcs_code}: ({x_db}, {y_db}) vs ({x_fb}, {y_fb})"
        );
        let (lon2, lat2) = proj_trans_2d(&pipe_db, PjDirection::Inv, x_db, y_db).unwrap();
        assert!((lon2 - lon).abs() < 1e-6 && (lat2 - lat).abs() < 1e-6);
    }

    // DB-backed WGS 84 (EPSG:4326) -> NAD83 Conus Albers (EPSG:5070) also applies WGS84<->NAD83 datum shift
    let pipe_4326_5070 = proj_normalize_for_visualization(
        &db_ctx,
        &proj_create_crs_to_crs(&db_ctx, "EPSG:4326", "EPSG:5070", None).unwrap(),
    );
    let (e_5070, n_5070) = proj_trans_2d(&pipe_4326_5070, PjDirection::Fwd, -96.0, 39.0).unwrap();
    let (lon_back, lat_back) =
        proj_trans_2d(&pipe_4326_5070, PjDirection::Inv, e_5070, n_5070).unwrap();
    assert!((lon_back + 96.0).abs() < 1e-6 && (lat_back - 39.0).abs() < 1e-6);

    // DB-backed EPSG:3035 (ETRS89-extended / LAEA Europe) and 1SP LCC (`CT_LambertConfConic_1SP = 9`)
    let mut st_3035 = SimpleTags::create();
    let mut g_3035 = GeoTiff::new(&mut st_3035).unwrap();
    g_3035.set_version_1_1().unwrap();
    g_3035.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g_3035
        .key_set_short(key_ids::ProjectedCRSGeoKey, 3035)
        .unwrap();
    let d_3035 = gtif_get_defn_with_context(&g_3035, &db_ctx);
    assert_eq!(d_3035.pcs, 3035);
    assert_eq!(d_3035.ct_projection, 10); // CT_LambertAzimEqualArea
    assert_eq!(d_3035.uom_length, 9001);
    assert!(gtif_get_pcs_info_ex(&fb_ctx, 3035).is_err());

    let p_3035 = proj_normalize_for_visualization(
        &db_ctx,
        &proj_create_crs_to_crs(&db_ctx, "EPSG:4326", "EPSG:3035", None).unwrap(),
    );
    let (e_3035, n_3035) = proj_trans_2d(&p_3035, PjDirection::Fwd, 10.0, 52.0).unwrap();
    assert!((e_3035 - 4_321_000.0).abs() < 1.0);
    assert!((n_3035 - 3_210_000.0).abs() < 1.0);

    // Explicit LCC 1SP user-defined GeoTIFF check (`CT = 9`)
    let mut g_lcc1 = GeoTiff::new(SimpleTags::create()).unwrap();
    g_lcc1.set_version_1_1().unwrap();
    g_lcc1.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g_lcc1
        .key_set_short(key_ids::GeodeticCRSGeoKey, 4326)
        .unwrap();
    g_lcc1
        .key_set_short(key_ids::ProjectedCRSGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_lcc1.key_set_short(key_ids::ProjMethodGeoKey, 9).unwrap();
    g_lcc1
        .key_set_double(key_ids::ProjNatOriginLatGeoKey, 46.5)
        .unwrap();
    g_lcc1
        .key_set_double(key_ids::ProjNatOriginLongGeoKey, 3.0)
        .unwrap();
    g_lcc1
        .key_set_double(key_ids::ProjScaleAtNatOriginGeoKey, 0.9999)
        .unwrap();
    g_lcc1
        .key_set_double(key_ids::ProjFalseEastingGeoKey, 700_000.0)
        .unwrap();
    g_lcc1
        .key_set_double(key_ids::ProjFalseNorthingGeoKey, 6_600_000.0)
        .unwrap();
    let d_lcc1 = gtif_get_defn_with_context(&g_lcc1, &fb_ctx);
    assert_eq!(d_lcc1.ct_projection, 9);
    let p4_lcc1 = gtif_get_proj4_defn(&d_lcc1);
    assert!(p4_lcc1.contains("+proj=lcc") && p4_lcc1.contains("+k_0=0.9999"));
}

#[test]
fn ogc11_vertical_compound_3d_and_user_defined_vectors() {
    let db_ctx = db_context();
    let fb_ctx = ProjContext::without_database();

    // Vertical CRSs: 5703 (NAVD88), 5773 (EGM96), plus 7855 (GDA2020 / MGA zone 55 in proj.db)
    for vert_code in ["5703", "5773"] {
        let obj_db =
            proj_create_from_database(&db_ctx, "EPSG", vert_code, PjCategory::Crs, false).unwrap();
        let obj_fb =
            proj_create_from_database(&fb_ctx, "EPSG", vert_code, PjCategory::Crs, false).unwrap();
        assert_eq!(proj_get_type(&obj_db), PjType::VerticalCrs);
        assert_eq!(proj_get_name(&obj_db), proj_get_name(&obj_fb));
        let cs = proj_crs_get_coordinate_system(&db_ctx, &obj_db).unwrap();
        assert_eq!(proj_cs_get_axis_count(&db_ctx, &cs), 1);
        let ax = proj_cs_get_axis_info(&db_ctx, &cs, 0).unwrap();
        assert_eq!(ax.direction, "up");
        assert!((ax.unit_conv_factor - 1.0).abs() < 1e-12);
    }

    // EPSG:7855 from /usr/share/proj/proj.db (GDA2020 / MGA zone 55) + fallback graceful Err
    let obj_7855 =
        proj_create_from_database(&db_ctx, "EPSG", "7855", PjCategory::Crs, false).unwrap();
    assert_eq!(proj_get_type(&obj_7855), PjType::ProjectedCrs);
    let pcs_7855 = gtif_get_pcs_info_ex(&db_ctx, 7855).unwrap();
    assert!(pcs_7855.pcs_name.contains("MGA zone 55"));
    assert!(gtif_get_pcs_info_ex(&fb_ctx, 7855).is_err());

    // 3D Geographic (4979) and Compound 3D (5498 in fallback+DB, 5500 in DB)
    let obj_4979_db =
        proj_create_from_database(&db_ctx, "EPSG", "4979", PjCategory::Crs, false).unwrap();
    let obj_4979_fb =
        proj_create_from_database(&fb_ctx, "EPSG", "4979", PjCategory::Crs, false).unwrap();
    assert_eq!(proj_get_type(&obj_4979_db), PjType::Geographic3dCrs);
    assert_eq!(proj_get_type(&obj_4979_fb), PjType::Geographic3dCrs);
    let cs_4979 = proj_crs_get_coordinate_system(&db_ctx, &obj_4979_db).unwrap();
    assert_eq!(proj_cs_get_axis_count(&db_ctx, &cs_4979), 3);

    let obj_5500 =
        proj_create_from_database(&db_ctx, "EPSG", "5500", PjCategory::Crs, false).unwrap();
    assert_eq!(proj_get_type(&obj_5500), PjType::CompoundCrs);
    assert_eq!(
        proj_get_id_code(&proj_crs_get_sub_crs(&obj_5500, 1).unwrap(), 0),
        Some("5703")
    );

    // 3D Geodetic -> 3D Projected + Vertical compound transform (with 3D datum round-trip + same-datum Z preservation)
    let pipe_3d = proj_normalize_for_visualization(
        &db_ctx,
        &proj_create_crs_to_crs(&db_ctx, "EPSG:4979", "EPSG:5500", None).unwrap(),
    );
    let out_3d = proj_trans(&pipe_3d, PjDirection::Fwd, [-74.0, 40.7, 123.45, 0.0]).unwrap();
    assert!((out_3d[2] - 123.45).abs() < 5.0);
    let back_3d = proj_trans(&pipe_3d, PjDirection::Inv, out_3d).unwrap();
    assert!((back_3d[0] + 74.0).abs() < 1e-6 && (back_3d[1] - 40.7).abs() < 1e-6);
    assert!((back_3d[2] - 123.45).abs() < 1e-4);

    let pipe_same_datum_3d = proj_normalize_for_visualization(
        &db_ctx,
        &proj_create_crs_to_crs(&db_ctx, "EPSG:4269", "EPSG:5498", None).unwrap(),
    );
    let out_same_3d = proj_trans(
        &pipe_same_datum_3d,
        PjDirection::Fwd,
        [-122.3, 47.6, 123.45, 0.0],
    )
    .unwrap();
    assert!((out_same_3d[2] - 123.45).abs() < 1e-6);

    // OGC 1.1 Compound GeoTIFF directory with VerticalGeoKey + CoordinateEpochGeoKey + 3D 4x4 matrix
    let bytes = build_ogc11_tiff_roundtrip(|gtif| {
        gtif.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        gtif.key_set_short(key_ids::GTRasterTypeGeoKey, 1).unwrap();
        gtif.key_set_short(key_ids::ProjectedCRSGeoKey, 26918)
            .unwrap();
        gtif.key_set_short(key_ids::VerticalGeoKey, 5703).unwrap();
        gtif.key_set_ascii(key_ids::VerticalCitationGeoKey, "NAVD88 height")
            .unwrap();
        gtif.key_set_short(key_ids::VerticalUnitsGeoKey, 9001)
            .unwrap();
        gtif.key_set_double(key_ids::CoordinateEpochGeoKey, 2021.25)
            .unwrap();
        gtif.key_set_ascii(PRIVATE_BASE_GEO_KEY, "PrivateTagValue")
            .unwrap();
        let mat = [
            10.0,
            0.0,
            0.0,
            580_000.0, //
            0.0,
            -10.0,
            0.0,
            4_510_000.0, //
            0.0,
            0.0,
            2.5,
            100.0, //
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        gtif.host_mut()
            .set_tag(tags::TIFFTAG_GEOTRANSMATRIX, TagData::Double(mat.to_vec()))
            .unwrap();
    });
    let mut reopened = TiffFile::open(MemIo::from_vec(bytes), "r").unwrap();
    let mut gtif = GeoTiff::new(TiffFileHost(&mut reopened)).unwrap();
    assert_eq!(
        gtif.key_get_short(key_ids::VerticalGeoKey, 0, 1).unwrap(),
        vec![5703]
    );
    assert!(
        (gtif
            .key_get_double(key_ids::CoordinateEpochGeoKey, 0, 1)
            .unwrap()[0]
            - 2021.25)
            .abs()
            < 1e-12
    );
    assert_eq!(
        gtif.key_get_ascii(PRIVATE_BASE_GEO_KEY).unwrap(),
        "PrivateTagValue"
    );
    let p3 = image_to_pcs_3d(gtif.host_mut(), 2.0, 3.0, 4.0).unwrap();
    assert!((p3.0 - 580_020.0).abs() < 1e-9);
    assert!((p3.1 - 4_509_970.0).abs() < 1e-9);
    assert!((p3.2 - 110.0).abs() < 1e-9);
    let r3 = pcs_to_image_3d(gtif.host_mut(), p3.0, p3.1, p3.2).unwrap();
    assert!((r3.0 - 2.0).abs() < 1e-9 && (r3.1 - 3.0).abs() < 1e-9 && (r3.2 - 4.0).abs() < 1e-9);

    // User-defined GCS/Ellipsoid/PM/Units/TOWGS84/Projection in OGC 1.1
    let mut g_ud = GeoTiff::new(SimpleTags::create()).unwrap();
    g_ud.set_version_1_1().unwrap();
    g_ud.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
    g_ud.key_set_short(key_ids::GeodeticCRSGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_ud.key_set_short(key_ids::EllipsoidGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_ud.key_set_double(key_ids::EllipsoidSemiMajorAxisGeoKey, 6_378_137.0)
        .unwrap();
    g_ud.key_set_double(key_ids::EllipsoidInvFlatteningGeoKey, 298.257_223_563)
        .unwrap();
    g_ud.key_set_short(key_ids::PrimeMeridianGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_ud.key_set_double(key_ids::PrimeMeridianLongitudeGeoKey, 2.337_229_17)
        .unwrap();
    g_ud.key_set_short(key_ids::ProjectedCRSGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_ud.key_set_short(key_ids::ProjMethodGeoKey, 1).unwrap(); // CT_TransverseMercator
    g_ud.key_set_short(key_ids::ProjLinearUnitsGeoKey, KV_USER_DEFINED)
        .unwrap();
    g_ud.key_set_double(key_ids::ProjLinearUnitSizeGeoKey, 0.3048)
        .unwrap();
    g_ud.key_set_short(key_ids::GeogAngularUnitsGeoKey, 9105) // grad (0.9 deg)
        .unwrap();
    g_ud.key_set_double(key_ids::ProjNatOriginLatGeoKey, 50.0) // 45 deg
        .unwrap();
    g_ud.key_set_double(key_ids::ProjNatOriginLongGeoKey, 0.0)
        .unwrap();
    g_ud.key_set_double(key_ids::ProjScaleAtNatOriginGeoKey, 0.9996)
        .unwrap();
    g_ud.key_set_double(key_ids::ProjFalseEastingGeoKey, 1_000_000.0)
        .unwrap();
    g_ud.key_set_doubles(
        key_ids::GeogTOWGS84GeoKey,
        &[1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 1.5],
    )
    .unwrap();

    let d_ud = gtif_get_defn_with_context(&g_ud, &db_ctx);
    assert!((d_ud.proj_parm[0] - 45.0).abs() < 1e-12); // normalized from grads to degrees!
    assert!((d_ud.proj_parm[5] - 304_800.0).abs() < 1e-9); // normalized to meters!
    assert!((d_ud.pm_long_to_greenwich - 2.337_229_17 * 0.9).abs() < 1e-12);
    assert_eq!(d_ud.towgs84_count, 7);
}

#[test]
fn ogc11_pixel_is_area_vs_pixel_is_point_and_angles() {
    let db_ctx = db_context();
    let fb_ctx = ProjContext::without_database();

    for (raster_code, expected_type, expected_offset) in [
        (1_u16, RasterType::PixelIsArea, 0.5_f64),
        (2_u16, RasterType::PixelIsPoint, 0.0_f64),
    ] {
        let mut st = SimpleTags::create();
        st.set_doubles(tags::TIFFTAG_GEOPIXELSCALE, &[10.0, 10.0, 0.0])
            .unwrap();
        st.set_doubles(
            tags::TIFFTAG_GEOTIEPOINTS,
            &[0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0],
        )
        .unwrap();
        let mut gtif = GeoTiff::new(&mut st).unwrap();
        gtif.set_version_1_1().unwrap();
        gtif.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
        gtif.key_set_short(key_ids::GTRasterTypeGeoKey, raster_code)
            .unwrap();
        gtif.key_set_short(key_ids::ProjectedCRSGeoKey, 32610)
            .unwrap();
        gtif.write_keys().unwrap();

        assert_eq!(raster_type(&mut gtif), expected_type);
        assert!((expected_type.center_offset() - expected_offset).abs() < 1e-12);

        let corner = image_to_pcs(gtif.host_mut(), 0.0, 0.0).unwrap();
        assert!((corner.0 - 500_000.0).abs() < 1e-12);
        assert!((corner.1 - 4_200_000.0).abs() < 1e-12);

        let center = pixel_center_to_pcs(&mut gtif, 0.0, 0.0).unwrap();
        let expected_cx = 500_000.0 + expected_offset * 10.0;
        let expected_cy = 4_200_000.0 - expected_offset * 10.0;
        assert!((center.0 - expected_cx).abs() < 1e-12);
        assert!((center.1 - expected_cy).abs() < 1e-12);

        let (back_c, back_r) = pcs_to_pixel_center(&mut gtif, center.0, center.1).unwrap();
        assert!(back_c.abs() < 1e-12 && back_r.abs() < 1e-12);

        let (back_i, back_j) = pcs_to_image(gtif.host_mut(), corner.0, corner.1).unwrap();
        assert!(back_i.abs() < 1e-12 && back_j.abs() < 1e-12);
    }

    // Angular helpers DB vs fallback parity
    for uom in [9101_i32, 9102, 9103, 9104, 9105] {
        let a = gtif_angle_to_dd_with_context(&db_ctx, 1.5, uom);
        let b = gtif_angle_to_dd_with_context(&fb_ctx, 1.5, uom);
        assert!((a - b).abs() < 1e-12, "uom {uom}: {a} vs {b}");
    }
    let s1 = gtif_angle_string_to_dd_with_context(&db_ctx, "122d30'15.5\"W", 9102);
    let s2 = gtif_angle_string_to_dd_with_context(&fb_ctx, "122d30'15.5\"W", 9102);
    assert!((s1 - s2).abs() < 1e-12);

    // CoordOperation & MethodInfo inspection parity
    let crs_db =
        proj_create_from_database(&db_ctx, "EPSG", "32610", PjCategory::Crs, false).unwrap();
    let crs_fb =
        proj_create_from_database(&fb_ctx, "EPSG", "32610", PjCategory::Crs, false).unwrap();
    let op_db = proj_crs_get_coordoperation(&db_ctx, &crs_db).unwrap();
    let op_fb = proj_crs_get_coordoperation(&fb_ctx, &crs_fb).unwrap();
    assert_eq!(
        proj_coordoperation_get_method_info(&db_ctx, &op_db).unwrap(),
        proj_coordoperation_get_method_info(&fb_ctx, &op_fb).unwrap()
    );
}

// ============================================================================
// Deterministic seed + mutation fuzzing across GeoKey, GTIFImport, PROJ.4/WKT, DB
// ============================================================================

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn mutate(&mut self, seed: &[u8], max_len: usize) -> Vec<u8> {
        let mut out = seed.to_vec();
        if out.is_empty() {
            out.extend_from_slice(&[0u8; 16]);
        }
        let ops = 1 + usize::try_from(self.next_u64() % 6).unwrap_or(1);
        for _ in 0..ops {
            match self.next_u64() % 4 {
                0 => {
                    let idx = usize::try_from(self.next_u64()).unwrap_or(0) % out.len();
                    out[idx] ^= u8::try_from(self.next_u64() & 0xFF).unwrap_or(1);
                }
                1 if out.len() < max_len => {
                    let idx = usize::try_from(self.next_u64()).unwrap_or(0) % (out.len() + 1);
                    out.insert(idx, u8::try_from(self.next_u64() & 0xFF).unwrap_or(0));
                }
                2 if out.len() > 1 => {
                    let idx = usize::try_from(self.next_u64()).unwrap_or(0) % out.len();
                    out.remove(idx);
                }
                _ => {
                    let new_len = usize::try_from(self.next_u64()).unwrap_or(0) % (out.len() + 1);
                    out.truncate(new_len);
                    if out.is_empty() {
                        out.push(0);
                    }
                }
            }
        }
        out
    }
}

fn fuzz_geokey_bytes(data: &[u8]) {
    let mut mem = MemoryTiffHost::new();
    let split1 = data.len() / 2;
    let split2 = split1 + (data.len() - split1) / 2;

    let mut shorts = Vec::new();
    for pair in data[..split1].chunks_exact(2) {
        shorts.push(u16::from_le_bytes([pair[0], pair[1]]));
    }
    mem.set_tag(tags::TIFFTAG_GEOKEYDIRECTORY, TagData::Short(shorts))
        .unwrap();

    if split2 > split1 {
        let mut doubles = Vec::new();
        for ch in data[split1..split2].chunks_exact(8) {
            doubles.push(f64::from_le_bytes([
                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
            ]));
        }
        if !doubles.is_empty() {
            mem.set_tag(tags::TIFFTAG_GEODOUBLEPARAMS, TagData::Double(doubles))
                .unwrap();
        }
    }
    if split2 < data.len() {
        mem.set_tag(
            tags::TIFFTAG_GEOASCIIPARAMS,
            TagData::Ascii(data[split2..].to_vec()),
        )
        .unwrap();
    }

    if let Ok(mut gtif) = GeoTiff::new_with_error_handler(mem, Some(Box::new(|_, _| {}))) {
        let _ = gtif.directory_info();
        let keys: Vec<u16> = gtif.keys().map(|(k, _)| k).collect();
        for k in keys {
            let _ = gtif.key_info(k);
            let _ = gtif.key_get(k, 0, 8);
            let _ = gtif.key_get_short(k, 0, 4);
            let _ = gtif.key_get_double(k, 0, 4);
            let _ = gtif.key_get_ascii(k);
        }
        let _ = raster_type(&mut gtif);
        let _ = active_transform_method(gtif.host_mut());
        let _ = format_geotiff_directory(gtif.host_mut(), 0);
        let defn = gtif_get_defn_with_context(&gtif, &ProjContext::without_database());
        let _ = gtif_get_proj4_defn(&defn);
        let _ = gtif.write_keys();
    }

    // Also attempt raw container open -> TiffFileHost -> GeoTiff
    let opts = OpenOptions {
        max_single_mem_alloc: Some(1024 * 1024),
        max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
        ..OpenOptions::default()
    };
    if let Ok(mut tif) = TiffFile::open_with_options(
        MemIo::from_vec(data.to_vec()),
        "r",
        opts,
        IfdReadOptions::default(),
    ) && let Ok(mut gtif) = GeoTiff::new(TiffFileHost(&mut tif))
    {
        let _ = gtif.directory_info();
        let _ = active_transform_method(gtif.host_mut());
    }
}

fn minimal_sqlite_page_seed() -> Vec<u8> {
    // 1024-byte single-page SQLite v3 file with empty leaf table B-tree on page 1
    let mut page = vec![0u8; 1024];
    page[0..16].copy_from_slice(b"SQLite format 3\0");
    page[16..18].copy_from_slice(&1024_u16.to_be_bytes());
    page[18] = 1;
    page[19] = 1;
    page[20] = 0;
    page[21] = 64;
    page[22] = 32;
    page[23] = 32;
    page[28..32].copy_from_slice(&1_u32.to_be_bytes());
    page[44..48].copy_from_slice(&4_u32.to_be_bytes());
    page[56..60].copy_from_slice(&1_u32.to_be_bytes());
    page[100] = 0x0D; // leaf table B-tree at byte 100
    page[103..105].copy_from_slice(&0_u16.to_be_bytes());
    page[105..107].copy_from_slice(&1024_u16.to_be_bytes());
    page
}

#[test]
fn deterministic_fuzz_all_stage2_parsers_zero_panics() {
    let mut rng = Rng(0x5EED_2026_1124_0014);

    // 1. GeoKey directory + raw TIFF GeoKey seeds (320 runs)
    let geokey_seeds: Vec<Vec<u8>> = vec![
        vec![
            1, 0, 1, 0, 1, 0, 2, 0, 0, 4, 0, 0, 1, 0, 1, 0, 0, 12, 0, 0, 1, 0, 102, 127,
        ],
        build_ogc11_tiff_roundtrip(|gtif| {
            gtif.key_set_short(key_ids::GTModelTypeGeoKey, 1).unwrap();
            gtif.key_set_short(key_ids::ProjectedCRSGeoKey, 32610)
                .unwrap();
            gtif.key_set_ascii(key_ids::GTCitationGeoKey, "SeedCitation")
                .unwrap();
            gtif.key_set_doubles(key_ids::GeogTOWGS84GeoKey, &[1.0, 2.0, 3.0])
                .unwrap();
        }),
    ];
    for s in &geokey_seeds {
        fuzz_geokey_bytes(s);
    }
    for i in 0..320 {
        let mutated = rng.mutate(&geokey_seeds[i % geokey_seeds.len()], 2048);
        fuzz_geokey_bytes(&mutated);
    }

    // 2. GTIFImport text parser + dict/angle lookup seeds (320 runs)
    let mut sample_meta = GeoTiffMetadata {
        version: GeoTiffVersion::GEOTIFF_1_1,
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        tiepoints: Some(vec![0.0, 0.0, 0.0, 500_000.0, 4_200_000.0, 0.0]),
        ..GeoTiffMetadata::default()
    };
    sample_meta.set_key(GeoKeyEntry::short(key_ids::GTModelTypeGeoKey, 1));
    sample_meta.set_key(GeoKeyEntry::short(key_ids::ProjectedCRSGeoKey, 32610));
    sample_meta.set_key(GeoKeyEntry::ascii(key_ids::GTCitationGeoKey, "FuzzSeed"));
    let printed_seed = gtif_print(&sample_meta);
    let import_seeds = [printed_seed.as_bytes(), b"Geotiff_Information:\n"];
    for (idx, s) in import_seeds.iter().enumerate() {
        if idx == 0 {
            let parsed = gtif_import(&String::from_utf8_lossy(s)).expect("clean printed_seed");
            assert_eq!(parsed.version, GeoTiffVersion::GEOTIFF_1_1);
            assert_eq!(parsed.keys.len(), 3);
        } else {
            assert!(gtif_import(&String::from_utf8_lossy(s)).is_err());
        }
    }
    for i in 0..320 {
        let mut_bytes = rng.mutate(import_seeds[i % import_seeds.len()], 2048);
        let text = String::from_utf8_lossy(&mut_bytes);
        if let Ok(parsed) = gtif_import(&text) {
            let re = gtif_print(&parsed);
            let _ = gtif_import(&re);
        }
        let lines: Vec<&str> = text.lines().collect();
        let _ = gtif_import_lines(lines);
        let _ = key_code(&text);
        let _ = tag_code(&text);
        let _ = type_code(&text);
        let _ = value_code(key_ids::GTModelTypeGeoKey, &text);
    }

    // 3. PROJ.4 / WKT parser + proj-lite-rs pipeline fuzzing (320 runs)
    let proj_seeds: &[&[u8]] = &[
        b"+proj=utm +zone=10 +datum=WGS84 +units=m +no_defs",
        b"+proj=lcc +lat_1=33 +lat_2=45 +lat_0=39 +lon_0=-96 +x_0=0 +y_0=0 +datum=NAD83",
        b"GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563]],PRIMEM[\"Greenwich\",0],UNIT[\"degree\",0.0174532925199433]]",
        b"PROJCRS[\"WGS 84 / UTM zone 10N\",BASEGEOGCRS[\"WGS 84\"],CONVERSION[\"UTM\",METHOD[\"Transverse Mercator\"]],CS[Cartesian,2],AXIS[\"E\",east],AXIS[\"N\",north]]",
    ];
    let fb_ctx = ProjContext::without_database();
    for (idx, &seed) in proj_seeds.iter().enumerate() {
        let seed_str = core::str::from_utf8(seed).expect("valid utf8 seed");
        if idx < 3 {
            assert!(proj_create(&fb_ctx, seed_str).is_ok());
        } else {
            assert!(WktNode::parse(seed_str).is_ok());
            assert!(proj_create(&fb_ctx, seed_str).is_err());
        }
    }
    for i in 0..320 {
        let mut_bytes = rng.mutate(proj_seeds[i % proj_seeds.len()], 1024);
        let s = String::from_utf8_lossy(&mut_bytes);
        let _ = Proj4Def::parse(&s);
        let _ = WktNode::parse(&s);
        let _ = WktCrs::parse(&s);
        let _ = proj_create(&fb_ctx, &s);
        let mut g = GeoTiff::new(SimpleTags::create()).unwrap();
        let _ = gtif_set_from_proj4(&mut g, &s);
    }

    // 4. proj-lite-rs / sqlite3-readonly-rs DB fuzzing (300 runs)
    let db_seed = minimal_sqlite_page_seed();
    assert!(ProjDb::open_bytes(&db_seed).is_err());
    assert!(ProjContext::from_db_bytes(&db_seed).is_err());
    for _ in 0..300 {
        let mutated = rng.mutate(&db_seed, 4096);
        if let Ok(pdb) = ProjDb::open_bytes(&mutated) {
            let _ = pdb.metadata();
            let _ = pdb.get_uom("EPSG", "9001");
            let _ = pdb.get_projected_crs("EPSG", "32610");
        }
        if let Ok(ctx) = ProjContext::from_db_bytes(&mutated) {
            let _ = gtif_get_pcs_info_ex(&ctx, 32610);
            let _ = gtif_get_gcs_info_ex(&ctx, 4326);
        }
    }

    // Keep unused warning clean on BTreeMap if not used elsewhere
    let _: BTreeMap<u16, DictKeyVal> = BTreeMap::new();
    let _ = value_name_ex(
        GeoTiffVersion::GEOTIFF_1_1,
        key_ids::GTModelTypeGeoKey,
        1,
        None,
    );
}
