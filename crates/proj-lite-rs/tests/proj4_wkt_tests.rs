// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive tests for PROJ.4 and WKT1/WKT2 parsing, formatting, and transforms (`S2-T04`).

use proj_lite_rs::ellipsoid::Ellipsoid;
use proj_lite_rs::proj4::{
    Proj4Crs, Proj4Def, builtin_epsg_proj4, lonlat_to_proj4, parse_dms_deg, proj4_to_lonlat,
    proj4_transform,
};
use proj_lite_rs::projections::{
    AlaskaConformal, AlbersEqualArea, AzimuthalEquidistant, CassiniSoldner, CylindricalEqualArea,
    EckertIV, EckertVI, EquidistantConic, Equirectangular, Gnomonic, Laborde,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Miller, Mollweide,
    NewZealandMapGrid, ObliqueMercator, ObliqueStereographic, Orthographic, PolarStereographic,
    Polyconic, Projection, ProjectionSpec, Robinson, Sinusoidal, Stereographic,
    SwissObliqueCylindrical, TransverseMercator, TransverseMercatorSouthOrientated, Utm,
    VanDerGrinten, WebMercator,
};
use proj_lite_rs::wkt::{WktArg, WktCrs, WktDialect, WktNode};
use proj_lite_rs::{DEG_TO_RAD, ProjError};

#[test]
fn dms_and_proj4_parsing_and_formatting_roundtrip() {
    assert!((parse_dms_deg("45.25").unwrap() - 45.25).abs() < 1e-12);
    assert!(
        (parse_dms_deg("45d30'15.5\"N").unwrap() - (45.0 + 30.0 / 60.0 + 15.5 / 3600.0)).abs()
            < 1e-12
    );
    assert!((parse_dms_deg("-122d40'W").unwrap() - (122.0 + 40.0 / 60.0)).abs() < 1e-12);
    assert!((parse_dms_deg("+2D30\"S").unwrap() - -(2.0 + 30.0 / 3600.0)).abs() < 1e-12);
    assert!((parse_dms_deg("10dE").unwrap() - 10.0).abs() < 1e-12);
    assert!((parse_dms_deg("10d30'").unwrap() - 10.5).abs() < 1e-12);

    assert!(matches!(parse_dms_deg(""), Err(ProjError::ParseError(_))));
    assert!(matches!(
        parse_dms_deg("NaN"),
        Err(ProjError::ParseError(_))
    ));
    assert!(matches!(
        parse_dms_deg("abc"),
        Err(ProjError::ParseError(_))
    ));
    assert!(matches!(
        parse_dms_deg("xxd"),
        Err(ProjError::ParseError(_))
    ));
    assert!(matches!(
        parse_dms_deg("10dxx"),
        Err(ProjError::ParseError(_))
    ));
    assert!(matches!(
        parse_dms_deg("10dxx'"),
        Err(ProjError::ParseError(_))
    ));
    assert!(matches!(
        parse_dms_deg("10d10'xx\""),
        Err(ProjError::ParseError(_))
    ));
    assert!(parse_dms_deg("1e308d").is_ok());
    assert!(parse_dms_deg("1e309d").is_err());

    let full = "+proj=omerc +lat_0=45d30'N +lonc=2d20'E +alpha=30d15' +gamma=30 +k_0=0.9996 \
                +x_0=500000 +y_0=100000 +no_uoff +no_rot +datum=WGS84 +ellps=WGS84 +a=6378137 \
                +rf=298.257223563 +R_A +pm=paris +towgs84=1,2,3,0.1,0.2,0.3,1.5 +nadgrids=@null \
                +units=km +to_meter=1000 +vunits=ft +vto_meter=0.3048 +axis=neu +over +geoc +wktext \
                +no_defs +type=crs";
    let parsed = Proj4Def::parse(full).unwrap();
    let formatted = parsed.format();
    let reparsed = Proj4Def::parse(&formatted).unwrap();
    assert_eq!(parsed.proj, reparsed.proj);
    assert_eq!(parsed.no_uoff, reparsed.no_uoff);
    assert_eq!(parsed.no_rot, reparsed.no_rot);
    assert_eq!(parsed.r_a, reparsed.r_a);
    assert_eq!(parsed.over, reparsed.over);
    assert_eq!(parsed.geoc, reparsed.geoc);
    assert_eq!(parsed.wktext, reparsed.wktext);
    assert_eq!(parsed.no_defs, reparsed.no_defs);
    assert_eq!(parsed.is_crs, reparsed.is_crs);
    assert_eq!(parsed.to_string(), formatted);

    // Zero towgs84 and all ellipsoid parameter branches
    for s in [
        "+proj=tmerc +a=6378137 +b=6356752.314245 +pm=1.5",
        "+proj=tmerc +a=6378137 +f=0.0033528106647475",
        "+proj=tmerc +a=6378137 +es=0.00669437999014",
        "+proj=tmerc +a=6378137 +e=0.0818191908426",
        "+proj=tmerc +a=6371000",
        "+proj=tmerc +R=6371000 +towgs84=10,20,30",
        "+proj=tmerc +datum=OSGB36 +units=ft +vunits=m",
        "+proj=omerc +lat_1=40 +lon_1=-80 +lat_2=50 +lon_2=-60 +k=0.999",
    ] {
        let def = Proj4Def::parse(s).unwrap();
        assert!(def.resolve_ellipsoid().is_ok());
        assert!(def.resolve_helmert().is_ok());
        assert!(def.resolve_pm().is_ok());
        assert!(def.resolve_linear_unit().is_ok());
        assert!(def.resolve_vertical_unit().is_ok());
        assert!(def.resolve_axis_order().is_ok());
        assert!(def.to_projection().is_ok());
    }

    // Parse error branches
    for bad in [
        "",
        "proj=tmerc",
        "+",
        "+proj=",
        "+proj",
        "+zone=0",
        "+zone=61",
        "+zone=abc",
        "+a=NaN",
        "+a=bad",
        "+towgs84=1,2",
        "+init=nad27:2001",
        "+init=epsg:bad",
        "+init=epsg:99999999",
        "+axis=bad",
        "+type=other",
        "+unknown_key=1",
    ] {
        assert!(Proj4Def::parse(bad).is_err(), "expected error for '{bad}'");
    }

    let custom = Proj4Def::parse_with_init("+init=epsg:777 +x_0=100", |c| {
        (c == 777).then(|| "+proj=merc +ellps=WGS84".to_owned())
    })
    .unwrap();
    assert_eq!(custom.proj.as_deref(), Some("merc"));
    assert_eq!(custom.init.as_deref(), Some("epsg:777"));

    // All builtin EPSG codes
    for code in [
        4326, 4269, 4267, 4322, 4978, 4979, 3857, 900_913, 3395, 3413, 3031, 27200, 21781, 31370,
        32601, 32660, 32701, 32760, 26901, 26923,
    ] {
        let s = builtin_epsg_proj4(code).unwrap();
        assert!(Proj4Crs::parse(&s).is_ok());
    }
    assert!(builtin_epsg_proj4(1).is_none());

    // Resolve failures
    let bad_datum = Proj4Def::parse("+proj=tmerc +datum=nonexistent").unwrap();
    assert!(bad_datum.resolve_ellipsoid().is_err());
    assert!(bad_datum.resolve_helmert().is_err());
    assert!(
        Proj4Def::parse("+proj=longlat")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=geocent")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+ellps=WGS84")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=unknownproj")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=utm")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=omerc")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=eqdc")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=lcc")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=lcc +lat_0=45")
            .unwrap()
            .to_projection()
            .is_ok()
    );
    assert!(
        Proj4Def::parse("+proj=lcc +lat_1=45")
            .unwrap()
            .to_projection()
            .is_ok()
    );
    assert!(
        Proj4Def::parse("+proj=lcc +lat_2=45")
            .unwrap()
            .to_projection()
            .is_ok()
    );
    assert!(
        Proj4Def::parse("+proj=nzmg")
            .unwrap()
            .to_projection()
            .is_ok()
    );
    assert!(
        Proj4Def::parse("+proj=stere +lat_0=90")
            .unwrap()
            .to_projection()
            .is_ok()
    );
    assert!(
        Proj4Def::parse("+proj=stere +lat_0=45")
            .unwrap()
            .to_projection()
            .is_ok()
    );
}

#[test]
fn projection_spec_and_proj4_def_all_variants() {
    let wgs = Ellipsoid::wgs84();
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();
    let specs: Vec<ProjectionSpec> = vec![
        ProjectionSpec::TransverseMercator(
            TransverseMercator::new(wgs, 0.1, 0.2, 0.9996, 500_000.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Utm(Utm::new(wgs, 32, true).unwrap()),
        ProjectionSpec::Utm(Utm::new(wgs, 18, false).unwrap()),
        ProjectionSpec::TransverseMercatorSouthOrientated(
            TransverseMercatorSouthOrientated::new(wgs, 19.0 * DEG_TO_RAD, 0.0, 1.0, 0.0, 0.0)
                .unwrap(),
        ),
        ProjectionSpec::AlaskaConformal(AlaskaConformal::new(wgs, 100.0, 200.0).unwrap()),
        ProjectionSpec::Mercator(Mercator::new_1sp(wgs, 0.1, 0.9996, 10.0, 20.0).unwrap()),
        ProjectionSpec::Mercator(
            Mercator::new_2sp(wgs, 0.1, 30.0 * DEG_TO_RAD, 10.0, 20.0).unwrap(),
        ),
        ProjectionSpec::WebMercator(WebMercator::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::ObliqueMercator(
            ObliqueMercator::new_azimuth(
                wgs,
                0.2,
                0.5,
                0.4,
                Some(0.35),
                0.9996,
                100.0,
                200.0,
                true,
                false,
            )
            .unwrap(),
        ),
        ProjectionSpec::Laborde(
            Laborde::new(
                Ellipsoid::from_name("intl").unwrap(),
                46.4 * DEG_TO_RAD,
                -18.9 * DEG_TO_RAD,
                18.9 * DEG_TO_RAD,
                0.9995,
                400_000.0,
                800_000.0,
            )
            .unwrap(),
        ),
        ProjectionSpec::SwissObliqueCylindrical(
            SwissObliqueCylindrical::new(wgs, 0.13, 0.82, 1.0, 600_000.0, 200_000.0).unwrap(),
        ),
        ProjectionSpec::LambertConformalConic(
            LambertConformalConic::new_2sp(
                wgs,
                -1.6,
                0.4,
                33.0 * DEG_TO_RAD,
                45.0 * DEG_TO_RAD,
                0.0,
                0.0,
            )
            .unwrap(),
        ),
        ProjectionSpec::LambertAzimuthalEqualArea(
            LambertAzimuthalEqualArea::new(wgs, 0.1, 0.8, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::AlbersEqualArea(
            AlbersEqualArea::new(
                wgs,
                -96.0 * DEG_TO_RAD,
                23.0 * DEG_TO_RAD,
                29.5 * DEG_TO_RAD,
                45.5 * DEG_TO_RAD,
                0.0,
                0.0,
            )
            .unwrap(),
        ),
        ProjectionSpec::CylindricalEqualArea(
            CylindricalEqualArea::new(wgs, 0.0, 30.0 * DEG_TO_RAD, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Stereographic(Stereographic::new(wgs, 0.1, 0.9, 0.9998, 0.0, 0.0).unwrap()),
        ProjectionSpec::PolarStereographic(
            PolarStereographic::new_variant_b(wgs, -45.0 * DEG_TO_RAD, 70.0 * DEG_TO_RAD, 0.0, 0.0)
                .unwrap(),
        ),
        ProjectionSpec::PolarStereographic(
            PolarStereographic::new_variant_a(wgs, 0.0, false, 0.994, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::ObliqueStereographic(
            ObliqueStereographic::new(wgs, 0.09, 0.91, 0.999_907_9, 155_000.0, 463_000.0).unwrap(),
        ),
        ProjectionSpec::Equirectangular(
            Equirectangular::new(wgs, 0.0, 0.1, 0.5, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::CassiniSoldner(CassiniSoldner::new(wgs, 0.1, 0.8, 0.0, 0.0).unwrap()),
        ProjectionSpec::Polyconic(Polyconic::new(wgs, 0.1, 0.7, 0.0, 0.0).unwrap()),
        ProjectionSpec::EquidistantConic(
            EquidistantConic::new(wgs, 0.0, 0.6, 0.5, 0.8, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Miller(Miller::new(sph, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::AzimuthalEquidistant(
            AzimuthalEquidistant::new(wgs, 0.1, 0.8, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Orthographic(Orthographic::new(wgs, 0.1, 0.8, 0.0, 0.0).unwrap()),
        ProjectionSpec::Gnomonic(Gnomonic::new(sph, 0.1, 0.8, 0.0, 0.0).unwrap()),
        ProjectionSpec::Sinusoidal(Sinusoidal::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Robinson(Robinson::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Mollweide(Mollweide::new(sph, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::EckertIV(EckertIV::new(sph, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::EckertVI(EckertVI::new(sph, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::NewZealandMapGrid(NewZealandMapGrid::nzgd49().unwrap()),
        ProjectionSpec::VanDerGrinten(VanDerGrinten::new(sph, 0.0, 0.0, 0.0).unwrap()),
    ];

    for spec in &specs {
        let def = Proj4Def::from_projection_spec(spec);
        let formatted = def.format();
        assert!(!formatted.is_empty());
        let recomp = Proj4Def::parse(&formatted)
            .unwrap()
            .to_projection()
            .unwrap();
        let (lon, lat) = match spec {
            ProjectionSpec::AlaskaConformal(_) => (-150.0 * DEG_TO_RAD, 61.5 * DEG_TO_RAD),
            ProjectionSpec::NewZealandMapGrid(_) => (174.0 * DEG_TO_RAD, -41.5 * DEG_TO_RAD),
            ProjectionSpec::Laborde(_) => (46.8 * DEG_TO_RAD, -18.5 * DEG_TO_RAD),
            ProjectionSpec::PolarStereographic(p) if !p.is_north() => (0.2, -75.0 * DEG_TO_RAD),
            ProjectionSpec::PolarStereographic(_) => (-44.0 * DEG_TO_RAD, 75.0 * DEG_TO_RAD),
            ProjectionSpec::Utm(u) if !u.is_north() => (-75.0 * DEG_TO_RAD, -20.0 * DEG_TO_RAD),
            ProjectionSpec::Utm(_) => (9.0 * DEG_TO_RAD, 48.0 * DEG_TO_RAD),
            ProjectionSpec::TransverseMercatorSouthOrientated(_) => {
                (19.5 * DEG_TO_RAD, -30.0 * DEG_TO_RAD)
            }
            _ => (0.12, 0.65),
        };
        let (x, y) = spec.forward(lon, lat).unwrap();
        let (rlon, rlat) = spec.inverse(x, y).unwrap();
        assert!((rlon - lon).abs() < 1e-8);
        assert!((rlat - lat).abs() < 1e-8);
        let (x2, y2) = recomp.forward(lon, lat).unwrap();
        assert!((x - x2).abs() < 1e-5, "spec mismatch x for {formatted}");
        assert!((y - y2).abs() < 1e-5, "spec mismatch y for {formatted}");
    }

    // Custom non-named ellipsoid via from_projection_spec
    let custom_ell = Ellipsoid::from_a_rf(6_378_000.0, 299.0).unwrap();
    let custom_sph = Ellipsoid::sphere(6_378_000.0).unwrap();
    let d1 = Proj4Def::from_projection_spec(&ProjectionSpec::Miller(
        Miller::new(custom_ell, 0.0, 0.0, 0.0).unwrap(),
    ));
    assert!(d1.rf.is_some());
    let d2 = Proj4Def::from_projection_spec(&ProjectionSpec::Miller(
        Miller::new(custom_sph, 0.0, 0.0, 0.0).unwrap(),
    ));
    assert!(d2.b.is_some());
}

#[test]
fn proj4_crs_and_transform_helpers() {
    let geo_xy = lonlat_to_proj4("+proj=longlat +datum=WGS84 +axis=neu", &[(11.5, 48.1)]).unwrap();
    assert!((geo_xy[0].0 - 48.1).abs() < 1e-12);
    assert!((geo_xy[0].1 - 11.5).abs() < 1e-12);
    let back = proj4_to_lonlat("+proj=longlat +datum=WGS84 +axis=neu", &geo_xy).unwrap();
    assert!((back[0].0 - 11.5).abs() < 1e-12);
    assert!((back[0].1 - 48.1).abs() < 1e-12);

    assert!(proj4_to_lonlat("+proj=geocent +datum=WGS84", &[(0.0, 0.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=geocent +datum=WGS84", &[(0.0, 0.0)]).is_err());

    let pts3 = proj4_transform(
        "+proj=longlat +datum=WGS84",
        "+proj=geocent +datum=WGS84 +units=km",
        &[(10.0, 45.0, 500.0)],
    )
    .unwrap();
    let back3 = proj4_transform(
        "+proj=geocent +datum=WGS84 +units=km",
        "+proj=longlat +datum=WGS84",
        &pts3,
    )
    .unwrap();
    assert!((back3[0].0 - 10.0).abs() < 1e-9);
    assert!((back3[0].1 - 45.0).abs() < 1e-9);
    assert!((back3[0].2 - 500.0).abs() < 1e-6);

    // Same datum projected -> projected
    let same_proj = proj4_transform(
        "+proj=utm +zone=32 +datum=WGS84",
        "+proj=merc +datum=WGS84",
        &[(500_000.0, 5_300_000.0, 120.0)],
    )
    .unwrap();
    let same_back = proj4_transform(
        "+proj=merc +datum=WGS84",
        "+proj=utm +zone=32 +datum=WGS84",
        &same_proj,
    )
    .unwrap();
    assert!((same_back[0].0 - 500_000.0).abs() < 1e-6);
    assert!((same_back[0].1 - 5_300_000.0).abs() < 1e-6);

    // Non-WGS84 same datum geographic -> geocentric
    let bessel_cart = proj4_transform(
        "+proj=longlat +ellps=bessel",
        "+proj=geocent +ellps=bessel",
        &[(9.0, 50.0, 100.0)],
    )
    .unwrap();
    let bessel_back = proj4_transform(
        "+proj=geocent +ellps=bessel",
        "+proj=longlat +ellps=bessel",
        &bessel_cart,
    )
    .unwrap();
    assert!((bessel_back[0].0 - 9.0).abs() < 1e-9);

    // Cross-datum Helmert shift with PM + linear/vertical units + NEU axis
    let cross = proj4_transform(
        "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +datum=OSGB36 +units=ft +vunits=ft",
        "+proj=longlat +datum=WGS84 +pm=paris +axis=neu",
        &[(1_312_335.958, 328_083.989, 328.084)],
    )
    .unwrap();
    let cross_back = proj4_transform(
        "+proj=longlat +datum=WGS84 +pm=paris +axis=neu",
        "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +datum=OSGB36 +units=ft +vunits=ft",
        &cross,
    )
    .unwrap();
    assert!((cross_back[0].0 - 1_312_335.958).abs() < 1e-4);
    assert!((cross_back[0].1 - 328_083.989).abs() < 1e-4);
    assert!((cross_back[0].2 - 328.084).abs() < 1e-4);
}

#[test]
fn wkt_parser_formatter_and_roundtrips() {
    // Low-level WktNode tests including quotes, whitespace, pretty-print, accessors
    let node = WktNode::parse(
        r#"  PROJCS [ "My ""Quoted"" CRS" , GEOGCS [ "WGS 84", DATUM["WGS_1984", SPHEROID["WGS 84", 6378137, 298.257223563], AUTHORITY["EPSG","6326"]], PRIMEM["Greenwich", 0], UNIT["degree", 0.0174532925199433] ], AXIS["E", EAST] ] "#,
    )
    .unwrap();
    assert_eq!(node.str_arg(0), Some(r#"My "Quoted" CRS"#));
    assert!(node.find_child("geogcs").is_some());
    assert!(node.find_child("missing").is_none());
    assert_eq!(node.find_children("axis").len(), 1);
    assert!(node.num_arg(0).is_none());
    let pretty = node.format_pretty();
    assert!(pretty.contains('\n'));
    let reparsed = WktNode::parse(&pretty).unwrap();
    assert_eq!(node, reparsed);

    let leaf = WktNode::new(
        "TEST",
        vec![WktArg::Ident("east".to_owned()), WktArg::Number(-0.0)],
    );
    assert_eq!(leaf.format(), "TEST[east,0]");

    for bad in [
        "",
        "NO_BRACKETS",
        "FOO[bar",
        r#"FOO["unterminated]"#,
        "FOO[1, ]",
        "FOO[1 2]",
        "FOO[1] trailing",
    ] {
        assert!(
            WktNode::parse(bad).is_err(),
            "expected WKT error for '{bad}'"
        );
    }

    // All CRS dialects & projections through from_proj4 -> format(Wkt1/2015/2019, compact/pretty) -> parse -> to_proj4
    let proj_strings = [
        "+proj=longlat +datum=WGS84 +no_defs",
        "+proj=longlat +ellps=GRS80 +pm=paris +towgs84=1,2,3 +axis=neu +no_defs",
        "+proj=geocent +datum=WGS84 +units=km +no_defs",
        "+proj=utm +zone=32 +datum=WGS84 +no_defs",
        "+proj=utm +zone=18 +south +datum=WGS84 +no_defs",
        "+proj=tmerc +lat_0=0 +lon_0=19 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +axis=wsu +no_defs",
        "+proj=merc +lon_0=0 +lat_ts=30 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=merc +lon_0=0 +k=0.9996 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=webmerc +a=6378137 +b=6378137 +no_defs",
        "+proj=omerc +lat_0=45 +lonc=10 +alpha=30 +gamma=30 +k=0.9996 +x_0=0 +y_0=0 +no_uoff +datum=WGS84 +no_defs",
        "+proj=omerc +lat_0=45 +lonc=10 +alpha=30 +gamma=25 +k=0.9996 +x_0=500 +y_0=600 +datum=WGS84 +no_defs",
        "+proj=labrd +lat_0=-18.9 +lon_0=46.4 +azi=18.9 +k=0.9995 +x_0=400000 +y_0=800000 +ellps=intl +no_defs",
        "+proj=somerc +lat_0=46.95 +lon_0=7.43 +k=1 +x_0=600000 +y_0=200000 +ellps=bessel +no_defs",
        "+proj=alsk +x_0=0 +y_0=0 +ellps=clrk66 +no_defs",
        "+proj=lcc +lat_0=39 +lon_0=-96 +lat_1=33 +lat_2=45 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=lcc +lat_0=45 +lon_0=0 +k=0.9996 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=laea +lat_0=45 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=cea +lon_0=0 +lat_ts=30 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=stere +lat_0=90 +lon_0=-45 +lat_ts=70 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=stere +lat_0=52 +lon_0=5 +k=0.9998 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=sterea +lat_0=52.156 +lon_0=5.387 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +no_defs",
        "+proj=eqc +lat_0=0 +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=cass +lat_0=50 +lon_0=10 +x_0=0 +y_0=0 +ellps=airy +no_defs",
        "+proj=poly +lat_0=30 +lon_0=-90 +x_0=0 +y_0=0 +ellps=clrk66 +no_defs",
        "+proj=eqdc +lat_0=30 +lon_0=0 +lat_1=20 +lat_2=50 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=mill +lon_0=0 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=aeqd +lat_0=48 +lon_0=11 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=ortho +lat_0=45 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=gnom +lat_0=45 +lon_0=10 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=robin +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +no_defs",
        "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=eck6 +lon_0=0 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 +ellps=intl +no_defs",
        "+proj=vandg +lon_0=0 +x_0=0 +y_0=0 +R=6371000 +no_defs",
        "+proj=tmerc +lat_0=0 +lon_0=9 +k=0.9996 +x_0=500000 +y_0=0 +datum=WGS84 +units=us-ft +no_defs",
    ];
    for ps in proj_strings {
        let def = Proj4Def::parse(ps).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        for dialect in [
            WktDialect::Wkt1Gdal,
            WktDialect::Wkt2_2015,
            WktDialect::Wkt2_2019,
        ] {
            let txt = wkt.format(dialect, dialect == WktDialect::Wkt2_2019);
            let parsed_back = WktCrs::parse(&txt).unwrap();
            let def_back = parsed_back.to_proj4().unwrap();
            assert!(Proj4Crs::from_def(&def_back).is_ok());
        }
    }

    // WKT2 specific features: ANGLEUNIT grad, LENGTHUNIT ft, SCALEUNIT, EXTENSION["PROJ4"], BOUNDCRS, AUTHORITY/ID, invalid roots
    let wkt2_grad = r#"PROJCRS["GradTest",
        BASEGEOGCRS["WGS 84",
            DATUM["World Geodetic System 1984", ELLIPSOID["WGS 84", 6378137, 298.257223563, LENGTHUNIT["metre", 1]]],
            PRIMEM["Paris", 2.5969213, ANGLEUNIT["grad", 0.015707963267948966]],
            ID["EPSG", 4326]],
        CONVERSION["TM",
            METHOD["Transverse Mercator"],
            PARAMETER["Latitude of natural origin", 50, ANGLEUNIT["grad", 0.015707963267948966]],
            PARAMETER["Longitude of natural origin", 0, ANGLEUNIT["grad", 0.015707963267948966]],
            PARAMETER["Scale factor at natural origin", 0.9996, SCALEUNIT["unity", 1]],
            PARAMETER["False easting", 1000, LENGTHUNIT["kilometre", 1000]],
            PARAMETER["False northing", 0, LENGTHUNIT["foot", 0.3048]]],
        CS[Cartesian, 2],
        AXIS["N", north, ORDER[1]],
        AXIS["E", east, ORDER[2]],
        LENGTHUNIT["foot", 0.3048],
        ID["EPSG", 9999]]"#;
    let grad_crs = WktCrs::parse(wkt2_grad).unwrap();
    let grad_def = grad_crs.to_proj4().unwrap();
    assert!((grad_def.lat_0.unwrap() - 45.0).abs() < 1e-9);
    assert!((grad_def.x_0.unwrap() - 1_000_000.0).abs() < 1e-6);
    assert_eq!(grad_def.axis.as_deref(), Some("neu"));
    assert!(
        grad_crs
            .format(WktDialect::Wkt2_2015, false)
            .contains(r#"ID["EPSG",9999]"#)
    );

    // Unknown WKT root / missing children / unsupported method / EXTENSION["PROJ4"] error paths
    assert!(matches!(
        WktCrs::parse(r#"VERTCRS["V",DATUM["D"]]"#),
        Err(ProjError::UnsupportedMethod(_))
    ));
    assert!(WktCrs::parse(r#"GEOGCS["G"]"#).is_err());
    assert!(WktCrs::parse(r#"GEOGCS["G",DATUM["D"]]"#).is_err());
    assert!(WktCrs::parse(r"PROJCS[]").is_err());
    assert!(WktCrs::parse(r#"PROJCS["P"]"#).is_err());
    assert!(
        WktCrs::parse(r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]]]]"#).is_err()
    );
    assert!(
        WktCrs::parse(
            r#"PROJCRS["P",BASEGEOGCRS["G",DATUM["D",ELLIPSOID["S",6378137,298]]],CONVERSION["C"]]"#
        )
        .is_err()
    );
    assert!(WktCrs::parse(r#"GEOCCS["C"]"#).is_err());
    assert!(WktCrs::parse(r#"GEOCCS["C",DATUM["D"]]"#).is_err());
    let unk_method = WktCrs::parse(
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,0]]],PROJECTION["WeirdProjection"]]"#,
    )
    .unwrap();
    assert!(unk_method.to_proj4().is_err());

    // Extension + Unknown PROJ method via from_proj4
    let mut bad_def = Proj4Def::parse("+proj=custom").unwrap();
    assert!(WktCrs::from_proj4(&bad_def).is_ok()); // builds WKT with PROJECTION["Unknown"]
    bad_def.proj = None;
    assert!(WktCrs::from_proj4(&bad_def).is_err());
}

#[test]
fn proj4_and_wkt_error_and_edge_branches() {
    use proj_lite_rs::helmert::HelmertParams;
    use proj_lite_rs::wkt::{
        WktAuthority, WktAxis, WktGeocentricCrs, WktGeogCrs, WktParameter, WktProjCrs,
    };

    // 1. DMS and PROJ.4 parsing error cases
    assert!(parse_dms_deg(" \t ").is_err());
    assert!(parse_dms_deg("-1e999").is_err());
    assert!((parse_dms_deg("45d30'\"").unwrap() - 45.5).abs() < 1e-12);

    for bad in [
        "+a",
        "+a=bad",
        "+a=NaN",
        "+lat_0",
        "+lat_0=bad",
        "+datum",
        "+towgs84",
        "+towgs84=1,bad,3",
        "+towgs84=1,2",
        "+init",
        "+init=nad83",
        "+init=epsg:bad",
        "+init=epsg:99999999",
        "+axis",
        "+axis=enx",
        "+type",
        "+type=grid",
        "+bogus",
    ] {
        assert!(Proj4Def::parse(bad).is_err(), "expected Err for {bad}");
    }

    // 2. Ellipsoid/datum/format coverage in Proj4Def
    let fmt_all = Proj4Def::parse(
        "+proj=omerc +lat_0=45 +lat_1=40 +lon_1=-70 +lat_2=50 +lon_2=-60 \
         +k_0=0.9996 +x_0=100 +y_0=200 +a=6378137 +f=0.00335281066474748 \
         +pm=2.5 +units=m +vunits=m +vto_meter=0.3048 +R_A +no_defs +type=crs",
    )
    .unwrap();
    let fmt_str = fmt_all.format();
    assert!(fmt_str.contains("+lon_1=-70"));
    assert!(fmt_str.contains("+lon_2=-60"));
    assert!(fmt_str.contains("+f="));
    assert!(fmt_str.contains("+vto_meter="));
    assert!(fmt_str.contains("+R_A"));
    assert!(fmt_str.contains("+no_defs"));
    assert!(fmt_str.contains("+type=crs"));
    assert!(fmt_all.to_projection().is_ok());

    for s in [
        "+proj=merc +a=6378137 +es=0.00669438",
        "+proj=merc +a=6378137 +e=0.08181919",
        "+proj=merc +R=6371000",
        "+proj=merc +a=6378137",
        "+proj=longlat +datum=ggrs87",
        "+proj=longlat +datum=carthage",
        "+proj=longlat +datum=hermannskogel",
        "+proj=longlat +datum=ire65",
    ] {
        let d = Proj4Def::parse(s).unwrap();
        let _ = d.format();
        let _ = d.resolve_ellipsoid().unwrap();
        let _ = d.resolve_helmert().unwrap();
        let _ = d.resolve_vertical_unit().unwrap();
    }
    assert!(
        Proj4Def::parse("+proj=tmerc +datum=bad_dat")
            .unwrap()
            .resolve_ellipsoid()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=tmerc +ellps=bad_ell")
            .unwrap()
            .resolve_ellipsoid()
            .is_err()
    );

    // 3. ProjectionSpec build error propagation across all to_projection arms
    assert!(Proj4Def::default().to_projection().is_err());
    assert!(
        Proj4Def::parse("+proj=utm")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=omerc +lat_0=45")
            .unwrap()
            .to_projection()
            .is_err()
    );
    assert!(
        Proj4Def::parse("+proj=eqdc +lat_0=45")
            .unwrap()
            .to_projection()
            .is_err()
    );
    for s in [
        "+proj=tmerc",
        "+proj=etmerc",
        "+proj=merc",
        "+proj=merc +lat_ts=10",
        "+proj=webmerc",
        "+proj=omerc +alpha=30",
        "+proj=omerc +lat_1=10 +lon_1=0 +lat_2=20 +lon_2=10",
        "+proj=labrd +azi=18",
        "+proj=somerc",
        "+proj=alsk",
        "+proj=lcc +lat_1=33 +lat_2=45",
        "+proj=lcc +lat_1=45",
        "+proj=lcc +lat_2=45",
        "+proj=lcc +lat_0=45",
        "+proj=laea",
        "+proj=aea",
        "+proj=cea",
        "+proj=stere +lat_0=45",
        "+proj=stere +lat_0=90",
        "+proj=stere +lat_0=90 +lat_ts=71",
        "+proj=sterea",
        "+proj=eqc",
        "+proj=cass",
        "+proj=poly",
        "+proj=eqdc +lat_1=30 +lat_2=45",
        "+proj=mill",
        "+proj=aeqd",
        "+proj=ortho",
        "+proj=gnom",
        "+proj=sinu",
        "+proj=robin",
        "+proj=moll",
        "+proj=eck4",
        "+proj=eck6",
        "+proj=nzmg",
        "+proj=vandg",
    ] {
        let mut bad = Proj4Def::parse(s).unwrap();
        bad.x_0 = Some(f64::NAN);
        assert!(
            bad.to_projection().is_err(),
            "expected to_projection Err for {s}"
        );
    }
    let mut bad_utm = Proj4Def::parse("+proj=utm +zone=32").unwrap();
    bad_utm.zone = Some(61);
    assert!(bad_utm.to_projection().is_err());

    // 4. Proj4Crs, proj4_to_lonlat, lonlat_to_proj4, proj4_transform edge/error paths
    assert!(Proj4Crs::from_def(&Proj4Def::default()).is_err());
    for bad_crs in [
        "+bad",
        "+proj=tmerc +datum=bad",
        "+proj=tmerc +ellps=bad",
        "+proj=tmerc +pm=bad",
        "+proj=tmerc +units=bad",
        "+proj=tmerc +vunits=bad",
    ] {
        assert!(Proj4Crs::parse(bad_crs).is_err());
    }
    let wgs_geo = Proj4Crs::parse("+proj=longlat +datum=WGS84").unwrap();
    assert!(wgs_geo.to_wgs84_lonlat(f64::NAN, 0.0, 0.0).is_err());
    assert!(wgs_geo.to_wgs84_lonlat(0.0, 95.0, 0.0).is_err());
    assert!(wgs_geo.from_wgs84_lonlat(f64::NAN, 0.0, 0.0).is_err());
    assert!(wgs_geo.from_wgs84_lonlat(0.0, 95.0, 0.0).is_err());

    let nad_geo = Proj4Crs::parse("+proj=longlat +datum=NAD27").unwrap();
    let (wx, wy, wz) = nad_geo.to_wgs84_lonlat(-100.0, 40.0, 10.0).unwrap();
    assert!(nad_geo.from_wgs84_lonlat(wx, wy, wz).is_ok());

    let une_proj = Proj4Crs::parse("+proj=ortho +datum=WGS84 +axis=une").unwrap();
    assert!(une_proj.to_wgs84_lonlat(0.0, 0.0, 0.0).is_err());
    assert!(une_proj.from_wgs84_lonlat(0.0, 0.0, 0.0).is_err());
    let ortho_nad = Proj4Crs::parse("+proj=ortho +datum=NAD27").unwrap();
    assert!(ortho_nad.to_wgs84_lonlat(1.0e8, 0.0, 0.0).is_err());
    assert!(ortho_nad.from_wgs84_lonlat(180.0, 0.0, 0.0).is_err());

    let geoc = Proj4Crs::parse("+proj=geocent +datum=WGS84").unwrap();
    let (gx, gy, gz) = geoc.from_wgs84_lonlat(10.0, 45.0, 100.0).unwrap();
    assert!(geoc.to_wgs84_lonlat(gx, gy, gz).is_ok());
    assert!(proj4_to_lonlat("+proj=geocent +datum=WGS84", &[(gx, gy)]).is_err());
    assert!(lonlat_to_proj4("+proj=geocent +datum=WGS84", &[(10.0, 45.0)]).is_err());

    assert!(proj4_to_lonlat("+proj=longlat +datum=WGS84", &[(f64::NAN, 0.0)]).is_err());
    assert!(proj4_to_lonlat("+proj=longlat +datum=WGS84", &[(0.0, 95.0)]).is_err());
    assert!(proj4_to_lonlat("+proj=longlat +datum=WGS84 +axis=une", &[(0.0, 0.0)]).is_err());
    assert!(proj4_to_lonlat("+proj=ortho +datum=WGS84 +axis=une", &[(0.0, 0.0)]).is_err());
    assert!(proj4_to_lonlat("+proj=ortho +datum=WGS84", &[(1.0e8, 0.0)]).is_err());

    assert!(lonlat_to_proj4("+proj=longlat +datum=WGS84", &[(f64::NAN, 0.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=longlat +datum=WGS84", &[(0.0, 95.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=longlat +datum=WGS84 +axis=une", &[(0.0, 0.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=ortho +datum=WGS84 +axis=une", &[(0.0, 0.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=ortho +datum=WGS84", &[(180.0, 0.0)]).is_err());

    // proj4_transform same-datum and cross-datum error & mode combinations
    assert!(proj4_transform("+bad", "+proj=longlat", &[(0.0, 0.0, 0.0)]).is_err());
    assert!(proj4_transform("+proj=longlat", "+bad", &[(0.0, 0.0, 0.0)]).is_err());
    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=merc +datum=WGS84",
            &[(f64::NAN, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=merc +datum=WGS84",
            &[(0.0, 95.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=ortho +datum=WGS84 +axis=une",
            "+proj=longlat +datum=WGS84",
            &[(0.0, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=ortho +datum=WGS84",
            "+proj=longlat +datum=WGS84",
            &[(1.0e8, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=merc +datum=WGS84",
            "+proj=longlat +datum=WGS84 +axis=neu +pm=paris",
            &[(0.0, 0.0, 10.0)]
        )
        .is_ok()
    );
    assert!(
        proj4_transform(
            "+proj=merc +datum=WGS84",
            "+proj=geocent +datum=WGS84",
            &[(0.0, 0.0, 10.0)]
        )
        .is_ok()
    );
    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=ortho +datum=WGS84",
            &[(180.0, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=ortho +datum=WGS84 +axis=une",
            &[(0.0, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=ortho +datum=NAD27",
            "+proj=longlat +datum=WGS84",
            &[(1.0e8, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=ortho +datum=NAD27",
            &[(180.0, 0.0, 0.0)]
        )
        .is_err()
    );
    assert!(
        proj4_transform(
            "+proj=geocent +datum=WGS84",
            "+proj=longlat +datum=NAD27",
            &[(gx, gy, gz)]
        )
        .is_ok()
    );

    // 5. WKT parser/formatter/converter edge cases
    let paren = WktCrs::parse(
        r#"GEOGCS("G",DATUM("D",SPHEROID("S",6378137,298.257223563)),AUTHORITY("EPSG","4326"))"#,
    )
    .unwrap();
    assert!(matches!(paren, WktCrs::Geographic(ref g) if g.authority.is_some()));
    assert!(
        paren
            .format(WktDialect::Wkt1Gdal, false)
            .contains(r#"AUTHORITY["EPSG","4326"]"#)
    );

    let id_str = WktCrs::parse(
        r#"GEOGCRS["G",DATUM["D",ELLIPSOID["S",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["Lat",north,ORDER[1]],AXIS["Lon",east,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433],ID["EPSG","4326"]]"#,
    )
    .unwrap();
    assert_eq!(id_str.to_proj4().unwrap().axis.as_deref(), Some("neu"));
    assert!(
        id_str
            .format(WktDialect::Wkt2_2015, false)
            .contains("ID[\"EPSG\",4326]")
    );

    // ID without second arg, numeric AXIS ident fallback, PARAMETER unit conversions
    assert!(
        WktCrs::parse(r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]],AXIS[123,456],ID[123]]"#)
            .is_ok()
    );
    let param_units = WktCrs::parse(
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,0]]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",50,ANGLEUNIT["grad",0.015707963267948966]],PARAMETER["central_meridian",10,UNIT["degree",0.017453292519943295]],PARAMETER["false_easting",1,LENGTHUNIT["km",1000]],PARAMETER["false_northing",2,UNIT["km",1000]],UNIT["metre",1]]"#,
    )
    .unwrap();
    let pu_def = param_units.to_proj4().unwrap();
    assert!((pu_def.lat_0.unwrap() - 45.0).abs() < 1e-9);
    assert!((pu_def.x_0.unwrap() - 1000.0).abs() < 1e-9);
    assert!((pu_def.y_0.unwrap() - 2000.0).abs() < 1e-9);

    // Geocentric WKT parse & format with TOWGS84, PRIMEM, UNIT, AUTHORITY
    let geocc_full = WktCrs::parse(
        r#"GEOCCS["Geocentric",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563],TOWGS84[1,2,3]],PRIMEM["Paris",2.33722917],UNIT["km",1000],AUTHORITY["EPSG","4978"]]"#,
    )
    .unwrap();
    let gc_def = geocc_full.to_proj4().unwrap();
    assert!((gc_def.to_meter.unwrap() - 1000.0).abs() < 1e-9);
    let gc_fmt = geocc_full.format(WktDialect::Wkt1Gdal, false);
    assert!(gc_fmt.contains("TOWGS84[1,2,3]"));
    assert!(gc_fmt.contains(r#"AUTHORITY["EPSG","4978"]"#));
    let geocc_default = WktCrs::Geocentric(WktGeocentricCrs {
        name: "Geo".to_owned(),
        datum_name: "D".to_owned(),
        ellipsoid_name: "WGS 84".to_owned(),
        semi_major: 6_378_137.0,
        inv_flattening: 298.257_223_563,
        towgs84: Some(HelmertParams::Identity),
        pm_name: "Greenwich".to_owned(),
        pm_lon_deg: 0.0,
        linear_unit_name: "metre".to_owned(),
        linear_unit_to_meter: 1.0,
        authority: None,
    });
    assert_eq!(
        geocc_default.to_proj4().unwrap().units.as_deref(),
        Some("m")
    );
    assert!(
        !geocc_default
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );

    // Projected WKT with Polar_Stereographic variant A + authority formatting
    let ps_var_a = WktCrs::Projected(Box::new(WktProjCrs {
        name: "PS A".to_owned(),
        base_geog: WktGeogCrs {
            name: "WGS 84".to_owned(),
            datum_name: "WGS_1984".to_owned(),
            ellipsoid_name: "WGS 84".to_owned(),
            semi_major: 6_378_137.0,
            inv_flattening: 298.257_223_563,
            towgs84: None,
            pm_name: "Greenwich".to_owned(),
            pm_lon_deg: 0.0,
            angular_unit_name: "degree".to_owned(),
            angular_unit_rad: DEG_TO_RAD,
            axes: vec![],
            authority: None,
        },
        conversion_name: "PS Conv".to_owned(),
        method_name: "Polar_Stereographic".to_owned(),
        params: vec![
            WktParameter {
                name: "latitude_of_origin".to_owned(),
                value: 90.0,
            },
            WktParameter {
                name: "central_meridian".to_owned(),
                value: 0.0,
            },
            WktParameter {
                name: "scale_factor".to_owned(),
                value: 0.994,
            },
        ],
        linear_unit_name: "metre".to_owned(),
        linear_unit_to_meter: 1.0,
        axes: vec![WktAxis {
            name: "E".to_owned(),
            orientation: "EAST".to_owned(),
        }],
        authority: Some(WktAuthority {
            authority: "EPSG".to_owned(),
            code: "ABC".to_owned(),
        }),
        extension_proj4: None,
    }));
    assert!(ps_var_a.to_proj4().is_ok());
    assert!(
        ps_var_a
            .format(WktDialect::Wkt2_2015, false)
            .contains("Polar Stereographic (variant A)")
    );
    assert!(
        ps_var_a
            .format(WktDialect::Wkt1Gdal, false)
            .contains(r#"AUTHORITY["EPSG","ABC"]"#)
    );

    // WKT parse error cases
    for bad_wkt in [
        "NOT_WKT",
        "FOO[1e999]",
        "FOO[1.2.3]",
        "GEOGCS[]",
        r#"GEOGCS["G",DATUM["D",SPHEROID["S"]]]"#,
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137]]]"#,
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137,0],TOWGS84[1,2]]]"#,
        r#"PROJCS["P",GEOGCS["G"]]"#,
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,0]]],PROJECTION["Transverse_Mercator"],PARAMETER[]]"#,
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,0]]],PROJECTION["Transverse_Mercator"],PARAMETER["scale_factor"]]"#,
        r#"GEOCCS["C",DATUM["D",SPHEROID["S",6378137,0],TOWGS84[1,2]]]"#,
    ] {
        assert!(
            WktCrs::parse(bad_wkt).is_err(),
            "expected Err for {bad_wkt}"
        );
    }

    // WktCrs::from_proj4 error cases
    for bad_p in [
        "+proj=utm",
        "+proj=tmerc +ellps=bad_ellps",
        "+proj=tmerc +pm=bad_pm",
        "+proj=tmerc +units=bad_unit",
    ] {
        let def = Proj4Def::parse(bad_p).unwrap();
        assert!(
            WktCrs::from_proj4(&def).is_err(),
            "expected from_proj4 Err for {bad_p}"
        );
    }
    let mut bad_tw = Proj4Def::parse("+proj=tmerc").unwrap();
    bad_tw.towgs84 = Some(vec![1.0, 2.0]);
    assert!(WktCrs::from_proj4(&bad_tw).is_err());

    // 6. Final PROJ.4 & WKT branch completions
    assert!((parse_dms_deg("10d0'0\"N").unwrap() - 10.0).abs() < 1e-12);
    assert!(Proj4Def::parse("+").is_err());
    assert!(Proj4Def::parse("+zone").is_err());
    assert!(Proj4Def::parse_with_init("+init=epsg:4326", |_| Some("+bad".to_owned())).is_err());
    assert_eq!(Proj4Def::default().format(), "");
    for bad_ell in [
        "+R=-1",
        "+a=-1 +b=6356752",
        "+a=-1 +rf=298",
        "+a=-1 +f=0.003",
        "+a=-1 +es=0.006",
        "+a=-1 +e=0.08",
        "+a=-1",
        "+ellps=nope +R_A",
    ] {
        assert!(
            Proj4Def::parse(bad_ell)
                .unwrap()
                .resolve_ellipsoid()
                .is_err()
        );
    }
    let vtm_def = Proj4Def::parse("+proj=merc +vto_meter=0.3048").unwrap();
    assert!((vtm_def.resolve_vertical_unit().unwrap().to_meter() - 0.3048).abs() < 1e-12);
    let mut bad_axis_def = Proj4Def::parse("+proj=tmerc").unwrap();
    bad_axis_def.axis = Some("xyz".to_owned());
    assert!(Proj4Crs::from_def(&bad_axis_def).is_err());
    bad_axis_def.axis = None;
    bad_axis_def.towgs84 = Some(vec![1.0]);
    assert!(Proj4Crs::from_def(&bad_axis_def).is_err());
    assert!(Proj4Crs::from_def(&Proj4Def::parse("+proj=utm").unwrap()).is_err());

    let wgs_merc = Proj4Crs::parse("+proj=merc +datum=WGS84").unwrap();
    assert!(wgs_merc.to_wgs84_lonlat(0.0, 0.0, 10.0).is_ok());
    assert!(Proj4Crs::parse("+proj=tmerc +ellps=clrk66 +towgs84=0,0,0,0,0,0,-1000000").is_err());

    assert!(proj4_to_lonlat("+bad", &[(0.0, 0.0)]).is_err());
    assert!(proj4_to_lonlat("+proj=utm", &[(0.0, 0.0)]).is_err());
    let ll = proj4_to_lonlat(
        "+proj=utm +zone=32 +datum=WGS84 +pm=paris",
        &[(500_000.0, 0.0)],
    )
    .unwrap();
    assert_eq!(ll.len(), 1);
    assert!(lonlat_to_proj4("+bad", &[(0.0, 0.0)]).is_err());
    assert!(lonlat_to_proj4("+proj=utm", &[(0.0, 0.0)]).is_err());

    assert!(
        proj4_transform(
            "+proj=longlat +datum=WGS84",
            "+proj=utm +zone=32 +datum=NAD27",
            &[(6.0, 45.0, 10.0)]
        )
        .is_ok()
    );

    // WKT Stereographic + standard_parallel_1 (covers closure at lat_0 check!)
    let wkt_stere_sp = WktCrs::parse(
        r#"PROJCS["S",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298.257223563],TOWGS84["bad",1,2,3]],AUTHORITY["EPSG"]],PROJECTION["Stereographic"],PARAMETER["latitude_of_origin",45],PARAMETER["central_meridian",0],PARAMETER["standard_parallel_1",40],PARAMETER["weird_param",1],UNIT["metre",1],AXIS["Northing",NORTH],AUTHORITY[]]"#,
    )
    .unwrap();
    assert!(wkt_stere_sp.to_proj4().is_ok());
    let wkt_stere_90 = WktCrs::parse(
        r#"PROJCS["S90",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298.257223563]]],PROJECTION["Stereographic"],PARAMETER["latitude_of_origin",90],PARAMETER["standard_parallel_1",70],UNIT["metre",1]]"#,
    )
    .unwrap();
    let s90_def = wkt_stere_90.to_proj4().unwrap();
    assert_eq!(s90_def.lat_ts, Some(70.0));

    // 7. S2-T04 security, conformance, and spec regression suite
    // SAFE-S2T04-001 & 003: depth limit on parse and format, plus truncated syntax preview.
    let deep_wkt = format!("{}A[1]{}", "A[".repeat(70), "]".repeat(70));
    assert!(matches!(
        WktNode::parse(&deep_wkt),
        Err(ProjError::ParseError(_))
    ));
    let mut deep_node = WktNode::new("LEAF", vec![WktArg::Number(1.0)]);
    for _ in 0..70 {
        deep_node = WktNode::new("WRAP", vec![WktArg::Node(deep_node)]);
    }
    assert!(deep_node.format().contains("..."));
    let long_err = WktNode::parse(&format!("PROJCS[\"X\", {}", "garbage_".repeat(12)))
        .unwrap_err()
        .to_string();
    assert!(long_err.len() < 140);

    // SAFE-S2T04-002: zero/negative/non-finite ellipsoid & unit & parameter overflow guards.
    for bad_num in [
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",0,0]]]"#,
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137,-1]]]"#,
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]],PRIMEM["P",1e308,ANGLEUNIT["x",1e10]]]"#,
        r#"GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]],UNIT["m",0]]"#,
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]]],PROJECTION["Transverse_Mercator"],PARAMETER["central_meridian",1e308,ANGLEUNIT["x",1e10]],UNIT["m",1]]"#,
        r#"PROJCS["P",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298]]],PROJECTION["Transverse_Mercator"],UNIT["m",0]]"#,
    ] {
        assert!(
            WktCrs::parse(bad_num).is_err(),
            "expected Err for {bad_num}"
        );
    }

    // S2-T04-CONF-W3C-001/002/003: grad PRIMEM, WKT1 grad & us-ft scaling, WKT2 AXIS-nested LENGTHUNIT & GEODCRS Cartesian
    let grad_geog2 = WktCrs::parse(
        r#"GEOGCRS["NTF",DATUM["NTF",ELLIPSOID["Clarke",6378249.2,293.466021293627,LENGTHUNIT["metre",1]]],PRIMEM["Paris",2.5969213],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["grad",0.0157079632679489]]"#,
    )
    .unwrap();
    let grad_g_def = grad_geog2.to_proj4().unwrap();
    let pm_deg: f64 = grad_g_def.pm.unwrap().parse().unwrap();
    assert!((pm_deg - 2.337_229_17).abs() < 1e-6);

    let usft_wkt2 = WktCrs::from_proj4(
        &Proj4Def::parse("+proj=tmerc +lat_0=0 +lon_0=-118 +k=0.9999 +x_0=2000000 +y_0=500000 +datum=WGS84 +units=us-ft +no_defs").unwrap(),
    )
    .unwrap();
    for dialect in [
        WktDialect::Wkt1Gdal,
        WktDialect::Wkt2_2015,
        WktDialect::Wkt2_2019,
    ] {
        let s = usft_wkt2.format(dialect, false);
        let back = WktCrs::parse(&s).unwrap().to_proj4().unwrap();
        assert!((back.x_0.unwrap() - 2_000_000.0).abs() < 1e-6);
        assert!((back.to_meter.unwrap() - 1200.0 / 3937.0).abs() < 1e-12);
    }

    // S2-T04-CONF-W3C-004 & 009 & SPEC-S2T04-W3-006: LAEA longitude_of_center, 2pt omerc, LCC Belgium, PolarStere VarC
    let wkt1_laea = r#"PROJCS["LAEA",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Azimuthal_Equal_Area"],PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],UNIT["metre",1]]"#;
    assert!(
        (WktCrs::parse(wkt1_laea)
            .unwrap()
            .to_proj4()
            .unwrap()
            .lon_0
            .unwrap()
            - 10.0)
            .abs()
            < 1e-12
    );

    let wkt1_2pt = r#"PROJCS["2pt",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Hotine_Oblique_Mercator_Two_Point_Natural_Origin"],PARAMETER["latitude_of_center",0],PARAMETER["latitude_of_point_1",40],PARAMETER["longitude_of_point_1",-80],PARAMETER["latitude_of_point_2",50],PARAMETER["longitude_of_point_2",-60],PARAMETER["scale_factor",0.999],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
    let p_2pt = WktCrs::parse(wkt1_2pt).unwrap();
    let d_2pt = p_2pt.to_proj4().unwrap();
    assert_eq!(d_2pt.proj.as_deref(), Some("omerc"));
    assert!((d_2pt.lat_1.unwrap() - 40.0).abs() < 1e-12);
    assert!((d_2pt.lon_2.unwrap() + 60.0).abs() < 1e-12);
    assert!(
        WktCrs::from_proj4(&d_2pt)
            .unwrap()
            .format(WktDialect::Wkt2_2019, false)
            .contains("Hotine Oblique Mercator Two Point Natural Origin")
    );

    let intl = Ellipsoid::from_name("intl").unwrap();
    let wkt_belg = r#"PROJCS["Belge",GEOGCS["BD72",DATUM["D",SPHEROID["Intl",6378388,297]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_Conic_2SP_Belgium"],PARAMETER["latitude_of_origin",90],PARAMETER["central_meridian",4.35693972222222],PARAMETER["standard_parallel_1",49.8333333333333],PARAMETER["standard_parallel_2",51.1666666666667],PARAMETER["false_easting",150000.01256],PARAMETER["false_northing",5400088.4378],UNIT["metre",1]]"#;
    let d_belg = WktCrs::parse(wkt_belg).unwrap().to_proj4().unwrap();
    assert!(d_belg.lcc_belgium);
    assert!(
        WktCrs::from_proj4(&d_belg)
            .unwrap()
            .format(WktDialect::Wkt2_2019, false)
            .contains("Lambert Conic Conformal (2SP Belgium)")
    );
    let p_belg_direct = LambertConformalConic::new_belgium(
        intl,
        4.356_939_722_222_22 * DEG_TO_RAD,
        90.0 * DEG_TO_RAD,
        49.833_333_333_333_3 * DEG_TO_RAD,
        51.166_666_666_666_7 * DEG_TO_RAD,
        150_000.012_56,
        5_400_088.437_8,
    )
    .unwrap();
    let b_def =
        Proj4Def::from_projection_spec(&ProjectionSpec::LambertConformalConic(p_belg_direct));
    let b_recomp = Proj4Def::parse(&b_def.format())
        .unwrap()
        .to_projection()
        .unwrap();
    let (bx1, by1) = p_belg_direct
        .forward(4.35 * DEG_TO_RAD, 50.85 * DEG_TO_RAD)
        .unwrap();
    let (bx2, by2) = b_recomp
        .forward(4.35 * DEG_TO_RAD, 50.85 * DEG_TO_RAD)
        .unwrap();
    assert!((bx1 - bx2).abs() < 1e-5 && (by1 - by2).abs() < 1e-5);

    let wkt_varc = r#"PROJCRS["Terre Adelie",BASEGEOGCRS["Petrels",DATUM["P",ELLIPSOID["International 1924",6378388,297,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],CONVERSION["TA",METHOD["Polar Stereographic (variant C)"],PARAMETER["Latitude of standard parallel",-67,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Longitude of origin",140,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Easting at false origin",300000,LENGTHUNIT["metre",1]],PARAMETER["Northing at false origin",200000,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["easting",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
    let p_varc = WktCrs::parse(wkt_varc)
        .unwrap()
        .to_proj4()
        .unwrap()
        .to_projection()
        .unwrap();
    let ref_varc = PolarStereographic::new_variant_c(
        intl,
        140.0 * DEG_TO_RAD,
        -67.0 * DEG_TO_RAD,
        300_000.0,
        200_000.0,
    )
    .unwrap();
    let (vx1, vy1) = p_varc
        .forward(140.5 * DEG_TO_RAD, -66.5 * DEG_TO_RAD)
        .unwrap();
    let (vx2, vy2) = ref_varc
        .forward(140.5 * DEG_TO_RAD, -66.5 * DEG_TO_RAD)
        .unwrap();
    assert!((vx1 - vx2).abs() < 1e-6 && (vy1 - vy2).abs() < 1e-6);

    // S2-T04-CONF-W3C-006/007/008 & SPEC-S2T04-W3-005/007/008: PROJ.4 datum shift, unit/ellps/init precedence, LCC 1SP, TMSO non-zero offset
    let no_shift = proj4_transform(
        "+proj=longlat +ellps=clrk66",
        "+proj=longlat +datum=WGS84",
        &[(-100.0, 40.0, 100.0)],
    )
    .unwrap();
    assert!((no_shift[0].0 + 100.0).abs() < 1e-12 && (no_shift[0].1 - 40.0).abs() < 1e-12);
    let no_shift2 = proj4_transform(
        "+proj=longlat +ellps=clrk66 +towgs84=100,200,300",
        "+proj=longlat +ellps=bessel",
        &[(10.0, 45.0, 100.0)],
    )
    .unwrap();
    assert!((no_shift2[0].0 - 10.0).abs() < 1e-12 && (no_shift2[0].1 - 45.0).abs() < 1e-12);
    let no_shift_ov = proj4_transform(
        "+proj=longlat +datum=WGS84 +a=6378206.4 +rf=294.978698213898",
        "+proj=longlat +datum=WGS84",
        &[(-100.0, 40.0, 100.0)],
    )
    .unwrap();
    assert!((no_shift_ov[0].0 + 100.0).abs() < 1e-12 && (no_shift_ov[0].1 - 40.0).abs() < 1e-12);

    assert!(
        (Proj4Def::parse("+proj=merc +units=ft +to_meter=1.0")
            .unwrap()
            .resolve_linear_unit()
            .unwrap()
            .to_meter()
            - 0.3048)
            .abs()
            < 1e-12
    );
    assert!(
        (Proj4Def::parse("+proj=merc +vunits=ft +vto_meter=1.0")
            .unwrap()
            .resolve_vertical_unit()
            .unwrap()
            .to_meter()
            - 0.3048)
            .abs()
            < 1e-12
    );
    let ell_ab = Proj4Def::parse("+proj=merc +a=6378000 +ellps=bessel")
        .unwrap()
        .resolve_ellipsoid()
        .unwrap();
    assert!((ell_ab.rf() - 299.152_812_8).abs() < 1e-6);
    let ell_ad = Proj4Def::parse("+proj=merc +a=6378000 +datum=OSGB36")
        .unwrap()
        .resolve_ellipsoid()
        .unwrap();
    assert!((ell_ad.rf() - 299.324_964_6).abs() < 1e-6);
    let ell_as = Proj4Def::parse("+proj=merc +a=6378000 +ellps=sphere")
        .unwrap()
        .resolve_ellipsoid()
        .unwrap();
    assert!(ell_as.is_sphere());
    assert!(
        Proj4Def::parse("+proj=merc +a=6378000 +datum=unknown_d")
            .unwrap()
            .resolve_ellipsoid()
            .is_err()
    );

    let pre_init = Proj4Def::parse("+units=us-ft +init=epsg:32610 +init=epsg:4326").unwrap();
    assert_eq!(pre_init.zone, Some(10));
    assert_eq!(pre_init.units.as_deref(), Some("us-ft"));

    let wgs = Ellipsoid::wgs84();
    let lcc1_def = Proj4Def::from_projection_spec(&ProjectionSpec::LambertConformalConic(
        LambertConformalConic::new_1sp(
            wgs,
            2.0 * DEG_TO_RAD,
            46.8 * DEG_TO_RAD,
            0.999_877_42,
            600_000.0,
            2_200_000.0,
        )
        .unwrap(),
    ));
    assert!(lcc1_def.lat_2.is_none());
    let lcc1b = Proj4Def::parse("+proj=lcc +lat_0=46.8 +lat_1=46.8 +lat_2=46.8 +lon_0=2 +k_0=0.99987742 +x_0=600000 +y_0=2200000 +datum=WGS84").unwrap().to_projection().unwrap();
    let lcc1_ref = LambertConformalConic::new_1sp(
        wgs,
        2.0 * DEG_TO_RAD,
        46.8 * DEG_TO_RAD,
        0.999_877_42,
        600_000.0,
        2_200_000.0,
    )
    .unwrap();
    assert!(
        (lcc1b
            .forward(3.0 * DEG_TO_RAD, 47.0 * DEG_TO_RAD)
            .unwrap()
            .0
            - lcc1_ref
                .forward(3.0 * DEG_TO_RAD, 47.0 * DEG_TO_RAD)
                .unwrap()
                .0)
            .abs()
            < 1e-6
    );
    let lcc1_varb_spec = LambertConformalConic::new_1sp_variant_b(
        wgs,
        50.0 * DEG_TO_RAD,
        0.9998,
        2.0 * DEG_TO_RAD,
        45.0 * DEG_TO_RAD,
        100.0,
        200.0,
    )
    .unwrap();
    assert!(
        Proj4Def::from_projection_spec(&ProjectionSpec::LambertConformalConic(lcc1_varb_spec))
            .lat_1
            .is_some()
    );

    let tmso_nz = TransverseMercatorSouthOrientated::new(
        wgs,
        25.0 * DEG_TO_RAD,
        0.0,
        1.0,
        50_000.0,
        100_000.0,
    )
    .unwrap();
    let tmso_def =
        Proj4Def::from_projection_spec(&ProjectionSpec::TransverseMercatorSouthOrientated(tmso_nz));
    let tmso_crs_out = lonlat_to_proj4(&tmso_def.format(), &[(24.5, -30.0)]).unwrap()[0];
    let tmso_direct = tmso_nz
        .forward(24.5 * DEG_TO_RAD, -30.0 * DEG_TO_RAD)
        .unwrap();
    assert!(
        (tmso_crs_out.0 - tmso_direct.0).abs() < 1e-6
            && (tmso_crs_out.1 - tmso_direct.1).abs() < 1e-6
    );

    // Additional WKT AST, empty axes, method/param variants & +axis=neu coverage
    let id_non_num = r#"GEOGCRS["A",DATUM["WGS 84",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat","north",ORDER[1]],AXIS["lon","east",ORDER[2]],ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",NORTH]]"#;
    let parsed_id = WktCrs::parse(id_non_num).unwrap();
    assert!(
        matches!(parsed_id, WktCrs::Geographic(ref g) if g.authority.is_none() && g.axes[0].orientation == "NORTH")
    );

    let mut w_neu = WktCrs::from_proj4(
        &Proj4Def::parse("+proj=tmerc +lat_0=0 +lon_0=9 +k=0.9996 +x_0=500000 +y_0=0 +datum=WGS84 +axis=neu +no_defs").unwrap(),
    )
    .unwrap();
    if let WktCrs::Projected(ref mut p) = w_neu {
        p.base_geog.axes.clear();
        p.axes.clear();
        assert!(
            WktCrs::Projected(p.clone())
                .format(WktDialect::Wkt2_2019, false)
                .contains("BASEGEOGCRS")
        );
        let mut p_merc2 = p.clone();
        p_merc2.method_name = "Mercator".to_owned();
        p_merc2.params = vec![
            WktParameter {
                name: "standard_parallel_1".to_owned(),
                value: 30.0,
            },
            WktParameter {
                name: "latitude_of_origin".to_owned(),
                value: 0.0,
            },
        ];
        assert!(
            WktCrs::Projected(p_merc2)
                .format(WktDialect::Wkt2_2019, false)
                .contains("Mercator (variant B)")
        );
        let mut p_merc1 = p.clone();
        p_merc1.method_name = "Mercator".to_owned();
        p_merc1.params = vec![];
        assert!(
            WktCrs::Projected(p_merc1)
                .format(WktDialect::Wkt2_2019, false)
                .contains("Mercator (variant A)")
        );
        for (mname, extra_p) in [
            (
                "Hotine_Oblique_Mercator",
                vec![
                    WktParameter {
                        name: "latitude_of_point_1".to_owned(),
                        value: 40.0,
                    },
                    WktParameter {
                        name: "unknown_p".to_owned(),
                        value: 1.0,
                    },
                ],
            ),
            (
                "Hotine_Oblique_Mercator_Azimuth_Center",
                vec![WktParameter {
                    name: "latitude_of_point_1".to_owned(),
                    value: 40.0,
                }],
            ),
            (
                "Polar_Stereographic_Variant_C",
                vec![
                    WktParameter {
                        name: "latitude_of_standard_parallel".to_owned(),
                        value: 71.0,
                    },
                    WktParameter {
                        name: "easting_at_false_origin".to_owned(),
                        value: 100.0,
                    },
                    WktParameter {
                        name: "northing_at_false_origin".to_owned(),
                        value: 200.0,
                    },
                    WktParameter {
                        name: "unknown_p".to_owned(),
                        value: 0.0,
                    },
                ],
            ),
            (
                "Polar_Stereographic",
                vec![WktParameter {
                    name: "unknown_p".to_owned(),
                    value: 0.0,
                }],
            ),
            (
                "Lambert_Conformal_Conic_2SP",
                vec![WktParameter {
                    name: "unknown_p".to_owned(),
                    value: 0.0,
                }],
            ),
            (
                "PROJ_alsk",
                vec![WktParameter {
                    name: "unknown_p".to_owned(),
                    value: 0.0,
                }],
            ),
            (
                "Lambert_Azimuthal_Equal_Area",
                vec![
                    WktParameter {
                        name: "scale_factor".to_owned(),
                        value: 1.0,
                    },
                    WktParameter {
                        name: "unknown_p".to_owned(),
                        value: 0.0,
                    },
                ],
            ),
            (
                "Custom_Unknown_Method",
                vec![WktParameter {
                    name: "custom_param".to_owned(),
                    value: 1.0,
                }],
            ),
        ] {
            let mut pc = p.clone();
            pc.method_name = mname.to_owned();
            pc.params = extra_p;
            pc.axes = vec![
                WktAxis {
                    name: "E".to_owned(),
                    orientation: "EAST".to_owned(),
                },
                WktAxis {
                    name: "N".to_owned(),
                    orientation: "NORTH".to_owned(),
                },
            ];
            assert!(
                !WktCrs::Projected(pc)
                    .format(WktDialect::Wkt2_2019, false)
                    .is_empty()
            );
        }
    }

    // S2-T04-CONF-W3C2-004: custom ellipsoid overrides datum towgs84 -> no TOWGS84/BOUNDCRS.
    let nad_custom = WktCrs::from_proj4(
        &Proj4Def::parse("+proj=longlat +datum=NAD27 +a=6378000 +no_defs").unwrap(),
    )
    .unwrap();
    assert!(
        !nad_custom
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );
    assert!(
        !nad_custom
            .format(WktDialect::Wkt2_2019, false)
            .contains("BOUNDCRS")
    );

    // SPEC-S2T04-W3R1-001: exact parameter & primem value without DEG_TO_RAD roundoff.
    let exact_deg_wkt = format!(
        r#"GEOGCRS["G",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Exact",{val},ANGLEUNIT["degree",{f}]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",{f}]]"#,
        val = 12.345_678_901_234_56_f64,
        f = proj_lite_rs::DEG_TO_RAD
    );
    let parsed_exact = WktCrs::parse(&exact_deg_wkt).unwrap();
    if let WktCrs::Geographic(ref g) = parsed_exact {
        assert_eq!(g.pm_lon_deg.to_bits(), 12.345_678_901_234_56_f64.to_bits());
    } else {
        panic!("expected Geographic CRS");
    }
    let grad_pm_wkt = r#"GEOGCRS["NTF",DATUM["NTF",ELLIPSOID["Clarke",6378249.2,293.4660212936269,LENGTHUNIT["metre",1]]],PRIMEM["Paris",2.5969213,ANGLEUNIT["grad",0.015707963267948967]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["grad",0.015707963267948967]]"#;
    let grad_parsed = WktCrs::parse(grad_pm_wkt).unwrap();
    assert!(
        grad_parsed
            .format(WktDialect::Wkt2_2019, false)
            .contains("PRIMEM")
    );

    // BOUNDCRS parsing edge & error branches + Coordinate Frame + explicit units + Geographic/Projected/Geocentric BOUNDCRS.
    let bound_cf_geog = r#"BOUNDCRS[
        SOURCECRS[GEOGCRS["CF",DATUM["D",ELLIPSOID["B",6377397.155,299.1528128,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.017453292519943295]],CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],
        TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],
        ABRIDGEDTRANSFORMATION["CF",METHOD["Coordinate Frame rotation (geog2D domain)",ID["EPSG",9607]],
            PARAMETER["X-axis translation",0.5981,LENGTHUNIT["kilometre",1000],ID["EPSG",8605]],
            PARAMETER["Y-axis translation",73.7,LENGTHUNIT["metre",1],ID["EPSG",8606]],
            PARAMETER["Z-axis translation",418.2,ID["EPSG",8607]],
            PARAMETER["X-axis rotation",0.202,ANGLEUNIT["arc-second",4.84813681109536e-6],ID["EPSG",8608]],
            PARAMETER["Y-axis rotation",1.0e-6,ANGLEUNIT["radian",1.0],ID["EPSG",8609]],
            PARAMETER["Z-axis rotation",-2.455,ID["EPSG",8610]],
            PARAMETER["Scale difference",6.7,SCALEUNIT["parts per million",1e-6],ID["EPSG",8611]],
            PARAMETER["Extra ignored",0.0]
        ]
    ]"#;
    let cf_crs = WktCrs::parse(bound_cf_geog).unwrap();
    assert!(
        cf_crs
            .format(WktDialect::Wkt2_2019, false)
            .starts_with("BOUNDCRS[")
    );
    assert!(cf_crs.to_proj4().unwrap().towgs84.is_some());

    let bound_3p_geocent = WktCrs::from_proj4(
        &Proj4Def::parse("+proj=geocent +ellps=intl +towgs84=-87,-98,-121 +no_defs").unwrap(),
    )
    .unwrap();
    let b3g_wkt = bound_3p_geocent.format(WktDialect::Wkt2_2019, false);
    assert!(b3g_wkt.contains("1031"), "{b3g_wkt}");
    assert!(WktCrs::parse(&b3g_wkt).is_ok());

    let bound_unity_scale = r#"BOUNDCRS[
        SOURCECRS[PROJCRS["P",BASEGEOGCRS["G",DATUM["D",ELLIPSOID["B",6377397.155,299.1528128,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.017453292519943295]]],CONVERSION["C",METHOD["Transverse Mercator"],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["Longitude of natural origin",9,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["Scale factor at natural origin",1,SCALEUNIT["unity",1]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["n",north,ORDER[2],LENGTHUNIT["metre",1]]]],
        TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],
        ABRIDGEDTRANSFORMATION["U",METHOD["Position Vector transformation (geog2D domain)"],
            PARAMETER["X-axis translation",10,ID["EPSG",8605]],
            PARAMETER["Scale difference",1.000001,SCALEUNIT["unity",1],ID["EPSG",8611]]
        ]
    ]"#;
    assert!(WktCrs::parse(bound_unity_scale).is_ok());

    for bad_bound in [
        r#"BOUNDCRS[TARGETCRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]]]"#,
        r#"BOUNDCRS[SOURCECRS["not_a_node"],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)"]]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]],ABRIDGEDTRANSFORMATION["T"]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]],ABRIDGEDTRANSFORMATION["T",METHOD["BogusMethod"]]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)"],PARAMETER[123]]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["W",DATUM["D",ELLIPSOID["W",6378137,298.257]],CS[ellipsoidal,2],AXIS["a",north,ORDER[1]],AXIS["b",east,ORDER[2]]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)"],PARAMETER["X-axis translation","bad"]]]"#,
    ] {
        assert!(WktCrs::parse(bad_bound).is_err(), "{bad_bound}");
    }

    // polar_stere_c y_0 overflow guard + non-finite authority code + PROJ4 output finite guards.
    let varc_ovf = r#"PROJCRS["TA",BASEGEOGCRS["W",DATUM["W",ELLIPSOID["W",6378137,298.257223563,LENGTHUNIT["metre",1]]]],CONVERSION["TA",METHOD["Polar Stereographic (variant C)"],PARAMETER["Latitude of standard parallel",70,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["Longitude of origin",0,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["Easting at false origin",0,LENGTHUNIT["metre",1]],PARAMETER["Northing at false origin",1.7e308,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["n",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
    let varc_ovf_parsed = WktCrs::parse(varc_ovf).unwrap();
    // Large a=1e308 + y_0=1e308 overflows y_0:
    let WktCrs::Projected(mut ovf_proj) = varc_ovf_parsed else {
        unreachable!()
    };
    ovf_proj.base_geog.semi_major = 1.0e308;
    assert!(WktCrs::Projected(ovf_proj).to_proj4().is_err());

    let inf_auth_wkt = r#"GEOGCRS["W",DATUM["W",ELLIPSOID["W",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295],ID["TEST","inf"]]"#;
    let inf_auth_fmt = WktCrs::parse(inf_auth_wkt)
        .unwrap()
        .format(WktDialect::Wkt2_2019, false);
    assert!(
        inf_auth_fmt.contains(r#"ID["TEST","inf"]"#),
        "{inf_auth_fmt}"
    );

    let huge_vunit =
        proj_lite_rs::proj4::Proj4Crs::parse("+proj=longlat +datum=WGS84 +vto_meter=1e308")
            .unwrap();
    assert!(huge_vunit.to_wgs84_lonlat(0.0, 0.0, 100.0).is_err());
    let huge_v_inv =
        proj_lite_rs::proj4::Proj4Crs::parse("+proj=longlat +datum=WGS84 +vto_meter=1e-308")
            .unwrap();
    assert!(huge_v_inv.from_wgs84_lonlat(0.0, 0.0, 100.0).is_err());
    let huge_geocent =
        proj_lite_rs::proj4::Proj4Crs::parse("+proj=geocent +datum=WGS84 +to_meter=1e308").unwrap();
    assert!(huge_geocent.to_wgs84_lonlat(100.0, 100.0, 100.0).is_err());
    let huge_proj_in =
        proj_lite_rs::proj4::Proj4Crs::parse("+proj=merc +datum=WGS84 +vto_meter=1e308").unwrap();
    assert!(huge_proj_in.to_wgs84_lonlat(100.0, 100.0, 100.0).is_err());

    // Extra WKT edge coverage: no-axis geog WKT2 formatting, zero TOWGS84 in WKT1, bad GEOCCS unit, bad abridged rotation unit.
    let no_axis_geog = WktCrs::parse(
        r#"GEOGCRS["NoAxes",DATUM["D",ELLIPSOID["W",6378137,298.257223563,LENGTHUNIT["metre",1]]],ANGLEUNIT["degree",0.017453292519943295]]"#,
    )
    .unwrap();
    assert!(
        no_axis_geog
            .format(WktDialect::Wkt2_2019, false)
            .contains("CS[ellipsoidal,2]")
    );

    let zero_tw_w1 = WktCrs::parse(
        r#"GEOGCS["ZeroTw",DATUM["D",SPHEROID["W",6378137,298.257223563],TOWGS84[0,0,0]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#,
    )
    .unwrap();
    assert!(
        !zero_tw_w1
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );

    assert!(
        WktCrs::parse(
            r#"GEOCCS["BadU",DATUM["D",SPHEROID["W",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["metre",-1]]"#
        )
        .is_err()
    );
    assert!(
        WktCrs::parse(
            r#"BOUNDCRS[SOURCECRS[GEOGCRS["G",DATUM["D",ELLIPSOID["W",6378137,298.257223563]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],ABRIDGEDTRANSFORMATION["T",METHOD["Position Vector transformation (geog2D domain)"],PARAMETER["X-axis rotation",1,ANGLEUNIT["bad",-1]]]]"#
        )
        .is_err()
    );

    // BOUNDCRS name-only parameters (no ID nodes) + omitted scale unit factor + Coordinate Frame 1032 + Polar Stereographic Variant B -> WKT1:
    let bound_names_only = r#"BOUNDCRS[
        SOURCECRS[GEOGCRS["N",DATUM["D",ELLIPSOID["B",6377397.155,299.1528128,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],
        ABRIDGEDTRANSFORMATION["N",METHOD["Coordinate Frame rotation (geocentric domain)",ID["EPSG",1032]],
            PARAMETER["X-axis translation",10,LENGTHUNIT["metre"]],
            PARAMETER["Y-axis translation",20],
            PARAMETER["Z-axis translation",30],
            PARAMETER["X-axis rotation",0.1],
            PARAMETER["Y-axis rotation",0.2],
            PARAMETER["Z-axis rotation",0.3],
            PARAMETER["Scale difference",1.000002,SCALEUNIT["unity"]]
        ]
    ]"#;
    assert!(WktCrs::parse(bound_names_only).is_ok());

    let varb_wkt2 = r#"PROJCRS["PSB",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.017453292519943295]]],CONVERSION["PSB",METHOD["Polar Stereographic (variant B)"],PARAMETER["Latitude of standard parallel",71,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["Longitude of origin",-45,ANGLEUNIT["degree",0.017453292519943295]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["n",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
    let varb_wkt1 = WktCrs::parse(varb_wkt2)
        .unwrap()
        .format(WktDialect::Wkt1Gdal, false);
    assert!(
        varb_wkt1.contains(r#"PARAMETER["latitude_of_origin",71]"#),
        "{varb_wkt1}"
    );
    assert!(
        WktCrs::parse(
            r#"BOUNDCRS[SOURCECRS[GEOGCRS["G",DATUM["D",ELLIPSOID["W",6378137,298.257223563]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)"],PARAMETER["X-axis translation",1,LENGTHUNIT["bad",-1]]]]"#
        )
        .is_err()
    );
    assert!(
        WktCrs::parse(
            r#"BOUNDCRS[SOURCECRS[GEOGCRS["G",DATUM["D",ELLIPSOID["W",6378137,298.257223563]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.017453292519943295]]],ABRIDGEDTRANSFORMATION["T",METHOD["Position Vector transformation (geog2D domain)"],PARAMETER["Scale difference",1,SCALEUNIT["bad",-1]]]]"#
        )
        .is_err()
    );

    // Wave 3C R3 S2-T04-CONF-W3C3-001: +rf/+b/+f/+es/+e without +a resolve against +datum/+ellps/WGS84 base a.
    for (p4_str, expected_a, expected_rf) in [
        ("+proj=tmerc +datum=NAD27 +rf=300", 6_378_206.4, 300.0),
        (
            "+proj=tmerc +datum=NAD27 +b=6356000",
            6_378_206.4,
            287.223_791_339_429,
        ),
        ("+proj=tmerc +ellps=WGS84 +rf=300", 6_378_137.0, 300.0),
        (
            "+proj=tmerc +ellps=WGS84 +b=6356000",
            6_378_137.0,
            288.121_109_454_759,
        ),
        (
            "+proj=tmerc +ellps=WGS84 +f=0.0033",
            6_378_137.0,
            1.0 / 0.0033,
        ),
        (
            "+proj=tmerc +ellps=WGS84 +es=0.0066",
            6_378_137.0,
            1.0 / (1.0 - (1.0 - 0.0066_f64).sqrt()),
        ),
        (
            "+proj=tmerc +ellps=WGS84 +e=0.08",
            6_378_137.0,
            1.0 / (1.0 - (1.0 - 0.0064_f64).sqrt()),
        ),
        ("+proj=tmerc +rf=300", 6_378_137.0, 300.0),
        ("+proj=tmerc +b=6356000", 6_378_137.0, 288.121_109_454_759),
        ("+proj=tmerc +f=0.0033", 6_378_137.0, 1.0 / 0.0033),
        (
            "+proj=tmerc +es=0.0066",
            6_378_137.0,
            1.0 / (1.0 - (1.0 - 0.0066_f64).sqrt()),
        ),
        (
            "+proj=tmerc +e=0.08",
            6_378_137.0,
            1.0 / (1.0 - (1.0 - 0.0064_f64).sqrt()),
        ),
    ] {
        let def = Proj4Def::parse(p4_str).unwrap();
        let ell = def.resolve_ellipsoid().unwrap();
        assert!(
            (ell.a() - expected_a).abs() < 1e-6,
            "{p4_str}: a={}",
            ell.a()
        );
        assert!(
            (ell.rf() - expected_rf).abs() < 1e-6,
            "{p4_str}: rf={}",
            ell.rf()
        );
        assert!(
            !def.has_datum_shift(&ell),
            "{p4_str}: expected no datum shift"
        );
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let w1 = wkt.format(WktDialect::Wkt1Gdal, false);
        let w2 = wkt.format(WktDialect::Wkt2_2019, false);
        assert!(!w1.contains("TOWGS84"), "{p4_str}: {w1}");
        assert!(!w2.contains("BOUNDCRS"), "{p4_str}: {w2}");
        assert!(w1.contains(r#"DATUM["unknown""#), "{p4_str}: {w1}");
        assert!(w2.contains(r#"DATUM["unknown""#), "{p4_str}: {w2}");
    }

    // Wave 3C R3 S2-T04-CONF-W3C3-002: WktCrs::from_proj4 emits "unknown" when !has_datum_shift (except un-overridden WGS84 without @null).
    for p4_unknown in [
        "+proj=tmerc +lat_0=0 +lon_0=-122 +k=1 +x_0=500000 +y_0=0 +datum=NAD27 +nadgrids=@null +no_defs",
        "+proj=longlat +datum=OSGB36 +nadgrids=@null +no_defs",
        "+proj=geocent +datum=OSGB36 +nadgrids=@null +no_defs",
        "+proj=longlat +datum=WGS84 +nadgrids=@null +no_defs",
        "+proj=longlat +datum=WGS84 +rf=300 +no_defs",
    ] {
        let def = Proj4Def::parse(p4_unknown).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        let w1 = wkt.format(WktDialect::Wkt1Gdal, false);
        let w2 = wkt.format(WktDialect::Wkt2_2019, false);
        assert!(w1.contains(r#"DATUM["unknown""#), "{p4_unknown}: {w1}");
        assert!(w2.contains(r#"DATUM["unknown""#), "{p4_unknown}: {w2}");
        assert!(!w1.contains("TOWGS84"), "{p4_unknown}: {w1}");
        assert!(!w2.contains("BOUNDCRS"), "{p4_unknown}: {w2}");
    }
    let webmerc_wgs =
        WktCrs::from_proj4(&Proj4Def::parse("+proj=webmerc +datum=WGS84 +no_defs").unwrap())
            .unwrap();
    assert!(
        webmerc_wgs
            .format(WktDialect::Wkt1Gdal, false)
            .contains(r#"DATUM["WGS84""#)
    );

    // Wave 3C R3 SPEC-S2T04-W3R2-001 & W3R2-002: LCC 1SP copies lat_0 -> lat_1; spherical CEA WKT2 method.
    let lcc1_wkt1 = r#"PROJCS["NTF (Paris) / Lambert zone II",GEOGCS["NTF (Paris)",DATUM["Nouvelle_Triangulation_Francaise_Paris",SPHEROID["Clarke 1880 (IGN)",6378249.2,293.466021293627]],PRIMEM["Paris",2.33722917],UNIT["grad",0.0157079632679489]],PROJECTION["Lambert_Conformal_Conic_1SP"],PARAMETER["latitude_of_origin",52],PARAMETER["central_meridian",0],PARAMETER["scale_factor",0.99987742],PARAMETER["false_easting",600000],PARAMETER["false_northing",2200000],UNIT["metre",1]]"#;
    let lcc1_p4 = WktCrs::parse(lcc1_wkt1).unwrap().to_proj4().unwrap();
    assert!(
        lcc1_p4.lat_1.is_some() && (lcc1_p4.lat_1.unwrap() - lcc1_p4.lat_0.unwrap()).abs() < 1e-12
    );
    assert!(lcc1_p4.format().contains("+lat_1="));

    let cea_sph_wkt2 = r#"PROJCRS["NSIDC EASE-Grid Global",BASEGEOGCRS["NSIDC Authalic Sphere",DATUM["NSIDC International 1924 Authalic Sphere",ELLIPSOID["International 1924 Authalic Sphere",6371228,0,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],CONVERSION["US NSIDC Equal Area global projection",METHOD["Lambert Cylindrical Equal Area (Spherical)",ID["EPSG",9834]],PARAMETER["Latitude of 1st standard parallel",30,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8823]],PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8802]],PARAMETER["False easting",0,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER["False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing (Y)",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
    let cea_sph_parsed = WktCrs::parse(cea_sph_wkt2).unwrap();
    let cea_sph_p4 = cea_sph_parsed.to_proj4().unwrap();
    assert_eq!(cea_sph_p4.proj.as_deref(), Some("cea"));
    assert!(
        cea_sph_parsed
            .format(WktDialect::Wkt2_2019, false)
            .contains("Lambert Cylindrical Equal Area")
    );

    // Wave 3C R4 S2-T04-CONF-W3C4-001: WKT2 -> WKT1 normalizes every method and parameter name cleanly.
    let wkt2_cases: &[(&str, &str, &[&str])] = &[
        (
            "Transverse Mercator",
            "Transverse_Mercator",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of natural origin",-123,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]]"#,
                r#"PARAMETER["False easting",500000,LENGTHUNIT["metre",1]]"#,
                r#"PARAMETER["False northing",0,LENGTHUNIT["metre",1]]"#,
            ],
        ),
        (
            "Transverse Mercator (South Orientated)",
            "Transverse_Mercator_South_Orientated",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Mercator (variant A)",
            "Mercator_1SP",
            &[r#"PARAMETER["Scale factor at natural origin",1,SCALEUNIT["unity",1]]"#],
        ),
        (
            "Mercator (variant B)",
            "Mercator_2SP",
            &[
                r#"PARAMETER["Latitude of 1st standard parallel",30,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Hotine Oblique Mercator (variant A)",
            "Hotine_Oblique_Mercator",
            &[
                r#"PARAMETER["Latitude of projection centre",45,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of projection centre",10,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Azimuth at projection centre",30,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Angle from Rectified to Skew Grid",30,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Scale factor at projection centre",1,SCALEUNIT["unity",1]]"#,
                r#"PARAMETER["Easting at projection centre",0,LENGTHUNIT["metre",1]]"#,
                r#"PARAMETER["Northing at projection centre",0,LENGTHUNIT["metre",1]]"#,
            ],
        ),
        (
            "Hotine Oblique Mercator (variant B)",
            "Hotine_Oblique_Mercator_Azimuth_Center",
            &[
                r#"PARAMETER["Azimuth of initial line",90,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Scale factor on initial line",1,SCALEUNIT["unity",1]]"#,
            ],
        ),
        (
            "Hotine Oblique Mercator Two Point Natural Origin",
            "Hotine_Oblique_Mercator_Two_Point_Natural_Origin",
            &[
                r#"PARAMETER["Latitude of 1st point",40,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of 1st point",-90,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Latitude of 2nd point",50,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of 2nd point",-80,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Laborde Oblique Mercator",
            "Laborde_Oblique_Mercator",
            &[
                r#"PARAMETER["Latitude of projection centre",-18.9,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Lambert Conic Conformal (1SP)",
            "Lambert_Conformal_Conic_1SP",
            &[
                r#"PARAMETER["Latitude of natural origin",45,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Lambert Conic Conformal (2SP)",
            "Lambert_Conformal_Conic_2SP",
            &[
                r#"PARAMETER["Latitude of false origin",46.5,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of false origin",3,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Latitude of 1st standard parallel",49,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Latitude of 2nd standard parallel",44,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Easting at false origin",700000,LENGTHUNIT["metre",1]]"#,
                r#"PARAMETER["Northing at false origin",6600000,LENGTHUNIT["metre",1]]"#,
            ],
        ),
        (
            "Lambert Conic Conformal (2SP Belgium)",
            "Lambert_Conformal_Conic_2SP_Belgium",
            &[
                r#"PARAMETER["Latitude of 1st standard parallel",49.83,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Lambert Azimuthal Equal Area",
            "Lambert_Azimuthal_Equal_Area",
            &[
                r#"PARAMETER["Latitude of natural origin",52,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of natural origin",10,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Albers Equal Area",
            "Albers_Conic_Equal_Area",
            &[r#"PARAMETER["Latitude of false origin",23,ANGLEUNIT["degree",0.0174532925199433]]"#],
        ),
        (
            "Lambert Cylindrical Equal Area",
            "Cylindrical_Equal_Area",
            &[
                r#"PARAMETER["Latitude of 1st standard parallel",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Polar Stereographic (variant A)",
            "Polar_Stereographic",
            &[
                r#"PARAMETER["Latitude of natural origin",90,ANGLEUNIT["degree",0.0174532925199433]]"#,
                r#"PARAMETER["Longitude of origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Stereographic",
            "Stereographic",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Oblique Stereographic",
            "Oblique_Stereographic",
            &[
                r#"PARAMETER["Latitude of natural origin",52.15,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Equidistant Cylindrical",
            "Equirectangular",
            &[
                r#"PARAMETER["Latitude of 1st standard parallel",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Cassini-Soldner",
            "Cassini_Soldner",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "American Polyconic",
            "Polyconic",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Equidistant Conic",
            "Equidistant_Conic",
            &[r#"PARAMETER["Latitude of center",40,ANGLEUNIT["degree",0.0174532925199433]]"#],
        ),
        (
            "Miller Cylindrical",
            "Miller_Cylindrical",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Azimuthal Equidistant",
            "Azimuthal_Equidistant",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Orthographic",
            "Orthographic",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Gnomonic",
            "Gnomonic",
            &[
                r#"PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Sinusoidal",
            "Sinusoidal",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Robinson",
            "Robinson",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Mollweide",
            "Mollweide",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Eckert IV",
            "Eckert_IV",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Eckert VI",
            "Eckert_VI",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "New Zealand Map Grid",
            "New_Zealand_Map_Grid",
            &[
                r#"PARAMETER["Latitude of natural origin",-41,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Van Der Grinten",
            "VanDerGrinten",
            &[
                r#"PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]]"#,
            ],
        ),
        (
            "Custom Unknown Projection",
            "Custom Unknown Projection",
            &[r#"PARAMETER["custom_param",1,SCALEUNIT["unity",1]]"#],
        ),
    ];
    for &(w2_method, w1_method, params_list) in wkt2_cases {
        let joined = params_list.join(",");
        let wkt2 = format!(
            r#"PROJCRS["T",BASEGEOGCRS["WGS 84",DATUM["WGS_1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],CONVERSION["T",METHOD["{w2_method}"],{joined}],CS[Cartesian,2],AXIS["Easting",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["Northing",north,ORDER[2],LENGTHUNIT["metre",1]]]"#
        );
        let wkt1 = WktCrs::parse(&wkt2)
            .unwrap()
            .format(WktDialect::Wkt1Gdal, false);
        assert!(
            wkt1.contains(&format!(r#"PROJECTION["{w1_method}"]"#)),
            "{w2_method} -> {wkt1}"
        );
        assert!(!wkt1.contains("Latitude of "), "{w2_method} -> {wkt1}");
        assert!(!wkt1.contains("Longitude of "), "{w2_method} -> {wkt1}");
        assert!(!wkt1.contains("False "), "{w2_method} -> {wkt1}");
    }
    let varb_w1_norm = WktCrs::parse(varb_wkt2)
        .unwrap()
        .format(WktDialect::Wkt1Gdal, false);
    assert!(varb_w1_norm.contains(r#"PROJECTION["Polar_Stereographic"]"#));
    assert!(varb_w1_norm.contains(r#"PARAMETER["central_meridian",-45]"#));
    assert!(varb_w1_norm.contains(r#"PARAMETER["false_easting",0]"#));
    assert!(varb_w1_norm.contains(r#"PARAMETER["false_northing",0]"#));

    // Wave 3C R4 S2-T04-CONF-W3C4-002: explicit +towgs84=0,0,0 preserved on non-WGS84 datums/ellipsoids.
    for p4_zero in [
        "+proj=tmerc +lat_0=0 +lon_0=-123 +k=0.9996 +x_0=500000 +datum=NAD27 +towgs84=0,0,0 +no_defs",
        "+proj=longlat +datum=OSGB36 +towgs84=0,0,0,0,0,0,0 +no_defs",
        "+proj=geocent +ellps=clrk66 +towgs84=0,0,0 +no_defs",
    ] {
        let def = Proj4Def::parse(p4_zero).unwrap();
        let wkt = WktCrs::from_proj4(&def).unwrap();
        assert!(
            wkt.format(WktDialect::Wkt1Gdal, false)
                .contains("TOWGS84[0,0,0]"),
            "{p4_zero}"
        );
        assert!(
            wkt.format(WktDialect::Wkt2_2019, false)
                .contains("BOUNDCRS["),
            "{p4_zero}"
        );
    }
    let wgs84_zero = WktCrs::from_proj4(
        &Proj4Def::parse("+proj=longlat +datum=WGS84 +towgs84=0,0,0 +no_defs").unwrap(),
    )
    .unwrap();
    assert!(
        !wgs84_zero
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );
    assert!(
        !wgs84_zero
            .format(WktDialect::Wkt2_2019, false)
            .contains("BOUNDCRS")
    );

    // Wave 3C R5 S2-T04-CONF-W3C5-001: parse-side explicit all-zero TOWGS84 & BOUNDCRS preserved
    // on non-WGS84 ellipsoids (including Geocentric / Geographic / Projected), omitted on empty TOWGS84[] or WGS84.
    let empty_tw_clrk = WktCrs::parse(
        r#"GEOGCS["Clr",DATUM["Unknown",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#,
    )
    .unwrap();
    assert!(
        !empty_tw_clrk
            .to_proj4()
            .unwrap()
            .format()
            .contains("+towgs84")
    );
    assert!(
        !empty_tw_clrk
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );

    for wkt_non_wgs84 in [
        r#"GEOGCS["Clarke",DATUM["Unknown",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[0,0,0]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#,
        r#"GEOGCS["Clarke7",DATUM["Unknown",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[0,0,0,0,0,0,0]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]]"#,
        r#"PROJCS["NAD27z",GEOGCS["NAD27",DATUM["North_American_Datum_1927",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[0,0,0]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#,
        r#"GEOCCS["ClrGc",DATUM["Unknown",SPHEROID["Clarke 1866",6378206.4,294.978698213898],TOWGS84[0,0,0]],PRIMEM["Greenwich",0],UNIT["metre",1]]"#,
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["OSGB 1936",DATUM["OSGB_1936",ELLIPSOID["Airy 1830",6377563.396,299.3249646,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)",ID["EPSG",9603]],PARAMETER["X-axis translation",0,ID["EPSG",8605]],PARAMETER["Y-axis translation",0,ID["EPSG",8606]],PARAMETER["Z-axis translation",0,ID["EPSG",8607]]]]"#,
        r#"BOUNDCRS[SOURCECRS[PROJCRS["NAD27z",BASEGEOGCRS["NAD27",DATUM["North_American_Datum_1927",ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]]],CONVERSION["TM",METHOD["Transverse Mercator"],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Longitude of natural origin",-123,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],PARAMETER["False easting",500000,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["n",north,ORDER[2],LENGTHUNIT["metre",1]]]],TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],ABRIDGEDTRANSFORMATION["T",METHOD["Position Vector transformation (geog2D domain)",ID["EPSG",9606]],PARAMETER["X-axis translation",0],PARAMETER["Y-axis translation",0],PARAMETER["Z-axis translation",0],PARAMETER["X-axis rotation",0],PARAMETER["Y-axis rotation",0],PARAMETER["Z-axis rotation",0],PARAMETER["Scale difference",1]]]"#,
        r#"BOUNDCRS[SOURCECRS[GEODCRS["ClrGc",DATUM["Unknown",ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],CS[Cartesian,3],AXIS["(X)",geocentricX,ORDER[1]],AXIS["(Y)",geocentricY,ORDER[2]],AXIS["(Z)",geocentricZ,ORDER[3]],LENGTHUNIT["metre",1]]],TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geocentric domain)",ID["EPSG",1031]],PARAMETER["X-axis translation",0],PARAMETER["Y-axis translation",0],PARAMETER["Z-axis translation",0]]]"#,
    ] {
        let parsed = WktCrs::parse(wkt_non_wgs84).unwrap();
        assert!(
            parsed
                .to_proj4()
                .unwrap()
                .format()
                .contains("+towgs84=0,0,0"),
            "{wkt_non_wgs84}"
        );
        assert!(
            parsed
                .format(WktDialect::Wkt1Gdal, false)
                .contains("TOWGS84[0,0,0]"),
            "{wkt_non_wgs84}"
        );
        assert!(
            parsed
                .format(WktDialect::Wkt2_2015, false)
                .contains("BOUNDCRS["),
            "{wkt_non_wgs84}"
        );
        assert!(
            parsed
                .format(WktDialect::Wkt2_2019, false)
                .contains("BOUNDCRS["),
            "{wkt_non_wgs84}"
        );
    }

    let bound_wgs84_zero = WktCrs::parse(
        r#"BOUNDCRS[SOURCECRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],TARGETCRS[GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ORDER[1]],AXIS["lon",east,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]],ABRIDGEDTRANSFORMATION["T",METHOD["Geocentric translations (geog2D domain)",ID["EPSG",9603]],PARAMETER["X-axis translation",0],PARAMETER["Y-axis translation",0],PARAMETER["Z-axis translation",0]]]"#,
    )
    .unwrap();
    assert!(
        !bound_wgs84_zero
            .to_proj4()
            .unwrap()
            .format()
            .contains("+towgs84")
    );
    assert!(
        !bound_wgs84_zero
            .format(WktDialect::Wkt1Gdal, false)
            .contains("TOWGS84")
    );
    assert!(
        !bound_wgs84_zero
            .format(WktDialect::Wkt2_2019, false)
            .contains("BOUNDCRS")
    );
}
