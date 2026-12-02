// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Exhaustive edge-case, getter, error-branch, and domain-guard tests targeting >99% coverage.

use proj_lite_rs::ellipsoid::Ellipsoid;
use proj_lite_rs::helmert::{
    AngularUnit, AxisDirection, AxisOrder, HelmertConvention, HelmertParams, LinearUnit,
    PrimeMeridian, datum_shift_geographic, geocentric_to_geodetic, geodetic_to_geocentric,
};
use proj_lite_rs::projections::{
    AlaskaConformal, AlbersEqualArea, AzimuthalEquidistant, CassiniSoldner, CylindricalEqualArea,
    EckertIV, EckertVI, EquidistantConic, Equirectangular, GeoTiffMethod, Gnomonic, Laborde,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Miller, Mollweide,
    NewZealandMapGrid, ObliqueMercator, ObliqueStereographic, Orthographic, PolarStereographic,
    Polyconic, Projection, Robinson, Sinusoidal, Stereographic, SwissObliqueCylindrical,
    TransverseMercator, TransverseMercatorSouthOrientated, Utm, VanDerGrinten, WebMercator,
};
use proj_lite_rs::{
    DEG_TO_RAD, ProjError, check_finite_2d, check_finite_3d, deg_to_rad, normalize_dlam,
    rad_to_deg, validate_lat_rad, wrap_lon_deg, wrap_lon_rad,
};

#[test]
fn core_error_and_angle_helpers() {
    let errs = [
        ProjError::InvalidParameter("a".to_owned()),
        ProjError::OutOfDomain("b".to_owned()),
        ProjError::NonConvergence("c"),
        ProjError::UnsupportedMethod("d".to_owned()),
        ProjError::UnknownIdentifier("e".to_owned()),
        ProjError::ParseError("f".to_owned()),
    ];
    for e in &errs {
        assert!(!e.to_string().is_empty());
    }
    let dyn_err: &dyn std::error::Error = &errs[0];
    assert!(dyn_err.source().is_none());

    assert!((deg_to_rad(180.0) - core::f64::consts::PI).abs() < 1e-15);
    assert!((rad_to_deg(core::f64::consts::PI) - 180.0).abs() < 1e-13);

    assert!(wrap_lon_rad(f64::NAN).is_nan());
    assert!(wrap_lon_rad(f64::INFINITY).is_nan());
    let pi = core::f64::consts::PI;
    assert!((wrap_lon_rad(3.0 * pi) - pi).abs() < 1e-14);
    assert!((wrap_lon_rad(-3.0 * pi) + pi).abs() < 1e-14);
    assert!((wrap_lon_rad(0.5) - 0.5).abs() < 1e-15);

    assert!(wrap_lon_deg(f64::NAN).is_nan());
    assert!((wrap_lon_deg(540.0) - 180.0).abs() < 1e-12);
    assert!((wrap_lon_deg(-540.0) + 180.0).abs() < 1e-12);
    assert!((wrap_lon_deg(45.0) - 45.0).abs() < 1e-15);

    assert!(check_finite_2d(0.0, 1.0).is_ok());
    assert!(check_finite_2d(f64::NAN, 1.0).is_err());
    assert!(check_finite_2d(1.0, f64::INFINITY).is_err());
    assert!(check_finite_3d(0.0, 1.0, 2.0).is_ok());
    assert!(check_finite_3d(0.0, 1.0, f64::NEG_INFINITY).is_err());

    assert!(validate_lat_rad(f64::NAN).is_err());
    assert!(validate_lat_rad(1.6).is_err());
    assert!(validate_lat_rad(-1.6).is_err());
    assert!(
        (validate_lat_rad(core::f64::consts::FRAC_PI_2 + 1e-13).unwrap()
            - core::f64::consts::FRAC_PI_2)
            .abs()
            < 1e-12
    );
    assert!(
        (validate_lat_rad(-core::f64::consts::FRAC_PI_2 - 1e-13).unwrap()
            + core::f64::consts::FRAC_PI_2)
            .abs()
            < 1e-12
    );

    assert!(normalize_dlam(f64::NAN, 0.0, false).is_err());
    assert!((normalize_dlam(0.5, 0.1, true).unwrap() - 0.4).abs() < 1e-15);
    assert!((normalize_dlam(4.0, -3.0, false).unwrap() - wrap_lon_rad(7.0)).abs() < 1e-14);
}

#[test]
fn ellipsoid_constructors_names_and_math_edges() {
    let wgs = Ellipsoid::wgs84();
    let grs = Ellipsoid::grs80();
    assert!(wgs.a() > wgs.b());
    assert!(wgs.f() > 0.0 && wgs.rf() > 298.0);
    assert!(wgs.es() > 0.0 && wgs.e() > 0.0 && wgs.ep2() > 0.0);
    assert!(wgs.n() > 0.0 && wgs.one_es() < 1.0 && !wgs.is_sphere());
    assert!(wgs.qp() > 1.9);
    assert!(grs.to_proj4_name() == Some("GRS80"));
    assert!(wgs.meridional_radius(0.5) > 6_300_000.0);
    assert!(wgs.prime_vertical_radius(0.5) > 6_300_000.0);
    assert!(wgs.authalic_radius() > 6_300_000.0);

    // Constructors + errors
    assert!(Ellipsoid::from_a_b(0.0, 1.0).is_err());
    assert!(Ellipsoid::from_a_b(10.0, 11.0).is_err());
    assert!(Ellipsoid::from_a_b(10.0, 0.0).is_err());
    assert!(Ellipsoid::from_a_rf(0.0, 298.0).is_err());
    assert!(Ellipsoid::from_a_rf(6_378_137.0, 1.0).is_err());
    assert!(Ellipsoid::from_a_rf(6_378_137.0, f64::NAN).is_err());
    assert!(Ellipsoid::from_a_rf(6_378_137.0, 0.0).unwrap().is_sphere());
    assert!(Ellipsoid::from_a_f(6_378_137.0, 0.0).unwrap().is_sphere());
    assert!(Ellipsoid::from_a_f(6_378_137.0, -0.1).is_err());
    assert!(Ellipsoid::from_a_f(6_378_137.0, 1.0).is_err());
    assert!(Ellipsoid::from_a_es(6_378_137.0, 0.0).unwrap().is_sphere());
    assert!(Ellipsoid::from_a_es(6_378_137.0, -0.01).is_err());
    assert!(Ellipsoid::from_a_es(6_378_137.0, 1.0).is_err());
    assert!(Ellipsoid::from_a_e(6_378_137.0, 0.0).unwrap().is_sphere());
    assert!(Ellipsoid::from_a_e(6_378_137.0, -0.1).is_err());
    assert!(Ellipsoid::from_a_e(6_378_137.0, 1.0).is_err());
    assert!(Ellipsoid::sphere(-1.0).is_err());

    let custom = Ellipsoid::from_a_rf(6_378_000.0, 300.0).unwrap();
    assert!(custom.to_proj4_name().is_none());

    for name in Ellipsoid::builtin_names() {
        let ell = Ellipsoid::from_name(name).unwrap();
        let canonical = ell.to_proj4_name().unwrap();
        assert_eq!(Ellipsoid::from_name(canonical).unwrap(), ell);
    }
    for alias in [
        "WGS 84",
        "WGS_1984",
        "GRS 1980",
        "International 1924",
        "Clarke 1866",
        "Airy 1830",
        "Bessel 1841",
    ] {
        assert!(Ellipsoid::from_name(alias).is_ok());
    }
    assert!(matches!(
        Ellipsoid::from_name("does_not_exist"),
        Err(ProjError::UnknownIdentifier(_))
    ));

    // Math roundtrips + error branches
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();
    for ell in [wgs, sph] {
        assert!((ell.authalic_radius() - ell.a()).abs() < 20_000.0);
        for phi_deg in [-85.0, -45.0, 0.0, 35.0, 75.0] {
            let phi = phi_deg * DEG_TO_RAD;
            let m = ell.meridional_distance(phi);
            let phi_m = ell.inv_meridional_distance(m).unwrap();
            assert!((phi_m - phi).abs() < 1e-11);

            let t = ell.tsfn(phi, phi.sin());
            assert!((ell.phi2(t).unwrap() - phi).abs() < 1e-11);

            let beta = ell.authalic_beta(phi);
            assert!((ell.inv_authalic_beta(beta).unwrap() - phi).abs() < 1e-10);

            let q = ell.qsfn(phi.sin());
            assert!((ell.inv_authalic_q(q).unwrap() - phi).abs() < 1e-10);

            let psi = ell.isometric_lat(phi);
            assert!((ell.inv_isometric_lat(psi).unwrap() - phi).abs() < 1e-11);

            let chi = ell.conformal_chi(phi);
            assert!((ell.inv_conformal_chi(chi).unwrap() - phi).abs() < 1e-11);
        }
        assert!(ell.inv_meridional_distance(f64::NAN).is_err());
        assert!(ell.phi2(f64::NAN).is_err());
        assert!(ell.phi2(-1.0).is_err());
        assert!((ell.phi2(0.0).unwrap() - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(ell.inv_authalic_beta(f64::NAN).is_err());
        assert!(ell.inv_authalic_q(f64::NAN).is_err());
        assert!(ell.inv_isometric_lat(f64::NAN).is_err());
        assert!(ell.inv_conformal_chi(f64::NAN).is_err());
    }
    assert!(sph.isometric_lat(core::f64::consts::FRAC_PI_2) > 35.0);
    assert!(wgs.isometric_lat(-core::f64::consts::FRAC_PI_2) < -35.0);
    assert!(wgs.inv_authalic_q(100.0).is_err());
    assert!(wgs.inv_authalic_q(wgs.qp()).is_ok());
}

#[test]
fn helmert_units_pm_axes_edges() {
    let wgs = Ellipsoid::wgs84();
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();
    let airy = Ellipsoid::from_name("airy").unwrap();

    // Helmert construction & errors
    assert!(HelmertParams::Identity.is_identity());
    assert!(HelmertParams::from_towgs84(&[]).unwrap().is_identity());
    assert!(
        HelmertParams::from_towgs84(&[0.0, 0.0, 0.0])
            .unwrap()
            .is_identity()
    );
    assert!(
        HelmertParams::from_towgs84(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap()
            .is_identity()
    );
    assert!(
        HelmertParams::from_towgs84(&[1.0, 2.0, 3.0])
            .unwrap()
            .to_towgs84()
            == vec![1.0, 2.0, 3.0]
    );
    assert!(HelmertParams::Identity.to_towgs84().is_empty());
    assert!(HelmertParams::from_towgs84(&[f64::NAN, 0.0, 0.0]).is_err());
    assert!(HelmertParams::from_towgs84(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1_000_000.0]).is_err());
    assert!(HelmertParams::from_towgs84(&[1.0, 2.0]).is_err());

    let sh3 = HelmertParams::Shift3 {
        dx: 10.0,
        dy: -20.0,
        dz: 30.0,
    };
    assert_eq!(sh3.forward(1.0, 2.0, 3.0).unwrap(), (11.0, -18.0, 33.0));
    assert_eq!(sh3.inverse(11.0, -18.0, 33.0).unwrap(), (1.0, 2.0, 3.0));
    assert_eq!(
        HelmertParams::Identity.forward(1.0, 2.0, 3.0).unwrap(),
        (1.0, 2.0, 3.0)
    );
    assert_eq!(
        HelmertParams::Identity.inverse(1.0, 2.0, 3.0).unwrap(),
        (1.0, 2.0, 3.0)
    );
    assert!(sh3.forward(f64::NAN, 0.0, 0.0).is_err());
    assert!(sh3.inverse(f64::INFINITY, 0.0, 0.0).is_err());

    let t7_cf = HelmertParams::Transform7 {
        dx: 10.0,
        dy: 20.0,
        dz: 30.0,
        rx_arcsec: 1.0,
        ry_arcsec: -2.0,
        rz_arcsec: 3.0,
        ds_ppm: 5.0,
        convention: HelmertConvention::CoordinateFrame,
    };
    assert_eq!(
        t7_cf.to_towgs84(),
        vec![10.0, 20.0, 30.0, -1.0, 2.0, -3.0, 5.0]
    );
    let f = t7_cf.forward(4e6, 1e6, 4.5e6).unwrap();
    let b = t7_cf.inverse(f.0, f.1, f.2).unwrap();
    assert!((b.0 - 4e6).abs() < 1e-6);

    // Geocentric special points & datum shift
    assert!(geodetic_to_geocentric(&wgs, f64::NAN, 0.0, 0.0).is_err());
    assert!(geocentric_to_geodetic(&wgs, f64::NAN, 0.0, 0.0).is_err());
    let (_, z_lat, _) = geocentric_to_geodetic(&sph, 0.0, 0.0, 6_371_000.0).unwrap();
    assert!((z_lat - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let (_, z_lat_neg, _) = geocentric_to_geodetic(&wgs, 0.0, 0.0, -6_356_752.3).unwrap();
    assert!((z_lat_neg + core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    let (eq_lon, eq_lat, _) = geocentric_to_geodetic(&sph, 6_371_000.0, 0.0, 0.0).unwrap();
    assert!(eq_lon.abs() < 1e-12 && eq_lat.abs() < 1e-12);

    let same_shift = datum_shift_geographic(
        &wgs,
        &HelmertParams::Identity,
        &wgs,
        &HelmertParams::Identity,
        0.2,
        0.5,
        10.0,
    )
    .unwrap();
    assert!((same_shift.0 - 0.2).abs() < 1e-15);
    assert!(
        datum_shift_geographic(
            &wgs,
            &HelmertParams::Identity,
            &airy,
            &sh3,
            f64::NAN,
            0.5,
            0.0
        )
        .is_err()
    );
    assert!(
        datum_shift_geographic(&wgs, &HelmertParams::Identity, &airy, &sh3, 0.1, 0.5, 100.0)
            .is_ok()
    );

    // PrimeMeridian
    assert_eq!(PrimeMeridian::greenwich().name(), Some("greenwich"));
    assert!(PrimeMeridian::greenwich().lon_deg().abs() < 1e-15);
    assert!(PrimeMeridian::from_deg(361.0).is_err());
    assert!(PrimeMeridian::from_deg(10.0).unwrap().name().is_none());
    let paris = PrimeMeridian::from_name("Paris").unwrap();
    assert!((paris.from_greenwich_rad(paris.to_greenwich_rad(0.1)) - 0.1).abs() < 1e-14);
    assert!(PrimeMeridian::from_name("nowhere").is_err());
    for code in 8901..=8911 {
        assert!(PrimeMeridian::from_epsg(code).is_ok());
    }
    assert!(PrimeMeridian::from_epsg(9999).is_err());

    // LinearUnit
    assert_eq!(LinearUnit::meter().name(), Some("m"));
    assert!((LinearUnit::meter().to_meter() - 1.0).abs() < 1e-15);
    assert!(LinearUnit::from_to_meter(-1.0).is_err());
    let custom_u = LinearUnit::from_to_meter(2.5).unwrap();
    assert!(custom_u.name().is_none());
    assert!((custom_u.from_meters(custom_u.to_meters(10.0)) - 10.0).abs() < 1e-12);
    for alias in [
        "metre", "km", "dm", "cm", "mm", "ft", "us-ft", "kmi", "yd", "in", "mi", "fath", "ch",
        "link", "us-in", "us-yd", "us-ch", "us-mi", "ind-yd", "ind-ft", "ind-ch",
    ] {
        assert!(LinearUnit::from_name(alias).is_ok());
    }
    assert!(LinearUnit::from_name("parsec").is_err());
    for code in (9001..=9015).chain([9036]) {
        assert!(LinearUnit::from_epsg(code).is_ok());
    }
    assert!(LinearUnit::from_epsg(1234).is_err());

    // AngularUnit
    assert_eq!(AngularUnit::radian().name(), Some("radian"));
    assert_eq!(AngularUnit::degree().name(), Some("degree"));
    assert!((AngularUnit::radian().to_rad_factor() - 1.0).abs() < 1e-15);
    assert!(AngularUnit::from_to_rad(0.0).is_err());
    assert!(AngularUnit::from_to_rad(0.5).unwrap().name().is_none());
    for name in ["rad", "deg", "arcmin", "arcsec", "grad"] {
        let u = AngularUnit::from_name(name).unwrap();
        assert!((u.from_rad(u.to_rad(1.0)) - 1.0).abs() < 1e-12);
    }
    assert!(AngularUnit::from_name("turn").is_err());
    for code in [9101, 9102, 9103, 9104, 9105, 9106, 9122] {
        assert!(AngularUnit::from_epsg(code).is_ok());
    }
    assert!(AngularUnit::from_epsg(9999).is_err());

    // AxisOrder
    assert_eq!(AxisOrder::enu().to_proj4(), "enu");
    assert_eq!(AxisOrder::neu().to_proj4(), "neu");
    assert_eq!(AxisOrder::wsu().to_proj4(), "wsu");
    assert_eq!(AxisOrder::enu().axes()[0], AxisDirection::East);
    let ned = AxisOrder::from_proj4("ned").unwrap();
    assert_eq!(ned.to_internal_3d(1.0, 2.0, 3.0), (2.0, 1.0, -3.0));
    assert_eq!(ned.from_internal_3d(2.0, 1.0, -3.0), (1.0, 2.0, 3.0));
    assert_eq!(
        AxisOrder::wsu().from_internal_2d(10.0, 20.0).unwrap(),
        (-10.0, -20.0)
    );
    assert_eq!(
        AxisOrder::wsu().to_internal_2d(-10.0, -20.0).unwrap(),
        (10.0, 20.0)
    );
    assert!(AxisOrder::from_proj4("en").is_err());
    assert!(AxisOrder::from_proj4("exu").is_err());
    assert!(AxisOrder::from_proj4("eeu").is_err());
    let vertical_first = AxisOrder::from_proj4("uen").unwrap();
    assert!(vertical_first.to_internal_2d(1.0, 2.0).is_err());
    assert!(vertical_first.from_internal_2d(1.0, 2.0).is_err());
}

#[test]
fn all_geotiff_methods_and_projection_getters_and_errors() {
    for code in (1_u16..=28).chain([9815]) {
        let m = GeoTiffMethod::from_code(code).unwrap();
        assert_eq!(m.code(), code);
    }
    assert!(GeoTiffMethod::from_code(999).is_none());

    let wgs = Ellipsoid::wgs84();
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();

    // TransverseMercator & Utm & TMSO
    assert!(TransverseMercator::new(wgs, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
    let tm = TransverseMercator::new(wgs, 0.1, 0.2, 0.9996, 500.0, 600.0).unwrap();
    assert_eq!(
        (
            tm.ellipsoid(),
            tm.lon_0(),
            tm.lat_0(),
            tm.k_0(),
            tm.x_0(),
            tm.y_0()
        ),
        (wgs, 0.1, 0.2, 0.9996, 500.0, 600.0)
    );
    assert!(tm.forward(0.1, core::f64::consts::FRAC_PI_2).is_ok());
    assert!(tm.forward(0.1 + core::f64::consts::FRAC_PI_2, 0.0).is_err());
    assert!(tm.forward(0.1, 0.0).is_ok());
    assert!(tm.inverse(1e12, 0.0).is_err());
    assert!(Utm::new(wgs, 0, true).is_err());
    assert!(Utm::new(wgs, 61, true).is_err());
    let utm = Utm::new(wgs, 32, true).unwrap();
    assert_eq!(utm.zone(), 32);
    assert!(utm.is_north());
    assert!((utm.transverse_mercator().k_0() - 0.9996).abs() < 1e-15);
    assert!(TransverseMercatorSouthOrientated::new(wgs, 0.0, 0.0, 1.0, f64::NAN, 0.0).is_err());
    let tmso = TransverseMercatorSouthOrientated::new(wgs, 0.0, 0.0, 1.0, 10.0, 20.0).unwrap();
    assert_eq!(
        (tmso.x_0(), tmso.y_0(), tmso.inner().k_0()),
        (10.0, 20.0, 1.0)
    );

    // Mercator & WebMercator
    assert!(Mercator::new_1sp(wgs, 0.0, -1.0, 0.0, 0.0).is_err());
    assert!(Mercator::new_2sp(wgs, 0.0, core::f64::consts::FRAC_PI_2, 0.0, 0.0).is_err());
    let m1 = Mercator::new_1sp(wgs, 0.1, 0.99, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            m1.ellipsoid(),
            m1.lon_0(),
            m1.k_0(),
            m1.x_0(),
            m1.y_0(),
            m1.lat_ts()
        ),
        (wgs, 0.1, 0.99, 10.0, 20.0, None)
    );
    assert!(m1.forward(0.0, core::f64::consts::FRAC_PI_2).is_err());
    let m2 = Mercator::new_2sp(wgs, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert!(m2.lat_ts().is_some());
    assert!(WebMercator::new(wgs, f64::NAN, 0.0, 0.0).is_err());
    let wm = WebMercator::new(wgs, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (wm.ellipsoid(), wm.lon_0(), wm.x_0(), wm.y_0()),
        (wgs, 0.1, 10.0, 20.0)
    );
    assert!(wm.forward(0.0, core::f64::consts::FRAC_PI_2).is_err());
    assert!(wm.inverse(f64::NAN, 0.0).is_err());

    // ObliqueMercator & Laborde
    assert!(
        ObliqueMercator::new_azimuth(
            wgs,
            0.0,
            core::f64::consts::FRAC_PI_2,
            0.5,
            None,
            1.0,
            0.0,
            0.0,
            true,
            false
        )
        .is_err()
    );
    assert!(
        ObliqueMercator::new_azimuth(
            wgs,
            0.0,
            0.0,
            core::f64::consts::FRAC_PI_2,
            None,
            1.0,
            0.0,
            0.0,
            true,
            false
        )
        .is_err()
    );
    assert!(
        ObliqueMercator::new_azimuth(
            wgs,
            0.0,
            0.5,
            0.5,
            Some(f64::NAN),
            1.0,
            0.0,
            0.0,
            true,
            false
        )
        .is_err()
    );
    assert!(
        ObliqueMercator::new_azimuth(wgs, f64::NAN, 0.5, 0.5, None, 1.0, 0.0, 0.0, true, false)
            .is_err()
    );
    assert!(
        ObliqueMercator::new_two_point(wgs, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0, 0.0, 0.0, true, false)
            .is_err()
    );
    assert!(
        ObliqueMercator::new_two_point(
            wgs,
            0.0,
            0.2,
            f64::NAN,
            0.5,
            0.5,
            1.0,
            0.0,
            0.0,
            true,
            false
        )
        .is_err()
    );
    let om =
        ObliqueMercator::new_azimuth(wgs, 0.1, 0.5, 0.4, Some(0.3), 1.0, 10.0, 20.0, true, false)
            .unwrap();
    assert_eq!(
        (
            om.ellipsoid(),
            om.lonc(),
            om.lat_0(),
            om.alpha(),
            om.gamma(),
            om.k_0(),
            om.x_0(),
            om.y_0(),
            om.no_uoff(),
            om.no_rot()
        ),
        (wgs, 0.1, 0.5, 0.4, 0.3, 1.0, 10.0, 20.0, true, false)
    );
    assert!(om.forward(0.1, core::f64::consts::FRAC_PI_2).is_ok());
    let om_sing1 = ObliqueMercator::new_azimuth(
        sph,
        0.0,
        0.0,
        core::f64::consts::FRAC_PI_2 - 1.0e-9,
        None,
        1.0,
        0.0,
        0.0,
        true,
        false,
    )
    .unwrap();
    assert!(om_sing1.forward(0.0, core::f64::consts::FRAC_PI_2).is_err());
    let om_sing2 =
        ObliqueMercator::new_azimuth(sph, 0.0, 0.0, 0.0, None, 1.0, 0.0, 0.0, true, false).unwrap();
    assert!(om_sing2.forward(core::f64::consts::FRAC_PI_2, 0.0).is_err());
    assert!(om.inverse(1e9, 0.0).is_ok());
    assert!(om.inverse(f64::NAN, 0.0).is_err());
    assert!(Laborde::new(wgs, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0).is_err());
    assert!(Laborde::new(wgs, f64::NAN, 0.5, 0.2, 1.0, 0.0, 0.0).is_err());
    let lb = Laborde::new(wgs, 0.8, -0.3, 0.3, 0.9995, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            lb.ellipsoid(),
            lb.lon_0(),
            lb.lat_0(),
            lb.azimuth(),
            lb.k_0(),
            lb.x_0(),
            lb.y_0()
        ),
        (wgs, 0.8, -0.3, 0.3, 0.9995, 10.0, 20.0)
    );
    assert!(lb.forward(0.8, core::f64::consts::FRAC_PI_2).is_err());
    assert!(lb.inverse(1e9, 1e9).is_err());

    // LambertConformalConic
    assert!(LambertConformalConic::new_1sp(wgs, 0.0, 0.0, 1.0, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_1sp(wgs, f64::NAN, 0.5, 1.0, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_1sp_variant_b(wgs, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0).is_err());
    assert!(
        LambertConformalConic::new_1sp_variant_b(wgs, f64::NAN, 1.0, 0.0, 0.0, 0.0, 0.0).is_err()
    );
    assert!(
        LambertConformalConic::new_1sp_variant_b(
            wgs,
            0.5,
            1.0,
            0.0,
            -core::f64::consts::FRAC_PI_2,
            0.0,
            0.0
        )
        .is_err()
    );
    assert!(LambertConformalConic::new_2sp(wgs, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0).is_err());
    assert!(
        LambertConformalConic::new_2sp(wgs, 0.0, 0.0, core::f64::consts::FRAC_PI_2, 0.5, 0.0, 0.0)
            .is_err()
    );
    assert!(
        LambertConformalConic::new_2sp(wgs, 0.0, -core::f64::consts::FRAC_PI_2, 0.3, 0.5, 0.0, 0.0)
            .is_err()
    );
    assert!(LambertConformalConic::new_2sp(wgs, f64::NAN, 0.0, 0.3, 0.5, 0.0, 0.0).is_err());
    let lcc = LambertConformalConic::new_2sp(wgs, 0.1, 0.5, 0.4, 0.6, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            lcc.ellipsoid(),
            lcc.lon_0(),
            lcc.lat_0(),
            lcc.lat_1(),
            lcc.lat_2(),
            lcc.k_0(),
            lcc.x_0(),
            lcc.y_0()
        ),
        (wgs, 0.1, 0.5, 0.4, 0.6, 1.0, 10.0, 20.0)
    );
    assert!(lcc.cone_constant() > 0.0);
    assert!(lcc.forward(0.1, -core::f64::consts::FRAC_PI_2).is_err());
    assert!(lcc.forward(0.1, core::f64::consts::FRAC_PI_2).is_ok());
    assert!(
        lcc.inverse(
            10.0,
            20.0 + (lcc.forward(0.1, core::f64::consts::FRAC_PI_2).unwrap().1 - 20.0)
        )
        .is_ok()
    );

    // Equal area
    assert!(LambertAzimuthalEqualArea::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let laea = LambertAzimuthalEqualArea::new(wgs, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            laea.ellipsoid(),
            laea.lon_0(),
            laea.lat_0(),
            laea.x_0(),
            laea.y_0()
        ),
        (wgs, 0.1, 0.5, 10.0, 20.0)
    );
    assert!(laea.forward(0.1 + core::f64::consts::PI, -0.5).is_err());
    assert!(laea.inverse(1e9, 0.0).is_err());
    assert!(AlbersEqualArea::new(wgs, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0).is_err());
    assert!(AlbersEqualArea::new(wgs, f64::NAN, 0.0, 0.3, 0.6, 0.0, 0.0).is_err());
    let aea = AlbersEqualArea::new(wgs, 0.1, 0.4, 0.3, 0.6, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            aea.ellipsoid(),
            aea.lon_0(),
            aea.lat_0(),
            aea.lat_1(),
            aea.lat_2(),
            aea.x_0(),
            aea.y_0()
        ),
        (wgs, 0.1, 0.4, 0.3, 0.6, 10.0, 20.0)
    );
    assert!(aea.inverse(1e9, 0.0).is_err());
    assert!(CylindricalEqualArea::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let cea = CylindricalEqualArea::new(wgs, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            cea.ellipsoid(),
            cea.lon_0(),
            cea.lat_ts(),
            cea.x_0(),
            cea.y_0()
        ),
        (wgs, 0.1, 0.5, 10.0, 20.0)
    );
    assert!(cea.inverse(0.0, 1e9).is_err());

    // Stereographic family
    assert!(Stereographic::new(wgs, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
    let st = Stereographic::new(wgs, 0.1, 0.5, 1.0, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            st.ellipsoid(),
            st.lon_0(),
            st.lat_0(),
            st.k_0(),
            st.x_0(),
            st.y_0()
        ),
        (wgs, 0.1, 0.5, 1.0, 10.0, 20.0)
    );
    assert!(st.forward(0.1 + core::f64::consts::PI, -0.5).is_err());
    let ps_c =
        PolarStereographic::new_variant_c(wgs, 0.1, 70.0 * DEG_TO_RAD, 100.0, 200.0).unwrap();
    let (cx, cy) = ps_c.forward(0.1, 70.0 * DEG_TO_RAD).unwrap();
    assert!((cx - 100.0).abs() < 1e-6 && (cy - 200.0).abs() < 1e-6);
    assert!(PolarStereographic::new_variant_b(wgs, 0.0, 0.0, 0.0, 0.0).is_err());
    assert!(PolarStereographic::new_variant_c(wgs, 0.0, 70.0 * DEG_TO_RAD, f64::NAN, 0.0).is_err());
    assert!(ObliqueStereographic::new(wgs, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());
    let os = ObliqueStereographic::new(wgs, 0.1, 0.5, 1.0, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            os.ellipsoid(),
            os.lon_0(),
            os.lat_0(),
            os.k_0(),
            os.x_0(),
            os.y_0()
        ),
        (wgs, 0.1, 0.5, 1.0, 10.0, 20.0)
    );
    assert!(os.forward(0.1, core::f64::consts::FRAC_PI_2).is_ok());

    // Conic/Cylindrical
    assert!(Equirectangular::new(wgs, 0.0, 0.0, core::f64::consts::FRAC_PI_2, 0.0, 0.0).is_err());
    let eqc = Equirectangular::new(wgs, 0.1, 0.2, 0.3, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            eqc.ellipsoid(),
            eqc.lon_0(),
            eqc.lat_0(),
            eqc.lat_ts(),
            eqc.x_0(),
            eqc.y_0()
        ),
        (wgs, 0.1, 0.2, 0.3, 10.0, 20.0)
    );
    assert!(eqc.inverse(0.0, 1e9).is_err());
    assert!(CassiniSoldner::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let cass = CassiniSoldner::new(wgs, 0.1, 0.2, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            cass.ellipsoid(),
            cass.lon_0(),
            cass.lat_0(),
            cass.x_0(),
            cass.y_0()
        ),
        (wgs, 0.1, 0.2, 10.0, 20.0)
    );
    assert!(Polyconic::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let poly = Polyconic::new(wgs, 0.1, 0.2, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            poly.ellipsoid(),
            poly.lon_0(),
            poly.lat_0(),
            poly.x_0(),
            poly.y_0()
        ),
        (wgs, 0.1, 0.2, 10.0, 20.0)
    );
    assert!(poly.forward(0.1, core::f64::consts::FRAC_PI_2).is_ok());
    assert!(EquidistantConic::new(wgs, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(wgs, f64::NAN, 0.0, 0.5, 0.8, 0.0, 0.0).is_err());
    let eqdc = EquidistantConic::new(wgs, 0.1, 0.2, 0.3, 0.6, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            eqdc.ellipsoid(),
            eqdc.lon_0(),
            eqdc.lat_0(),
            eqdc.lat_1(),
            eqdc.lat_2(),
            eqdc.x_0(),
            eqdc.y_0()
        ),
        (wgs, 0.1, 0.2, 0.3, 0.6, 10.0, 20.0)
    );
    assert!(eqdc.inverse(0.0, 1e9).is_err());
    assert!(Miller::new(wgs, f64::NAN, 0.0, 0.0).is_err());
    let mill = Miller::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (mill.ellipsoid(), mill.lon_0(), mill.x_0(), mill.y_0()),
        (sph, 0.1, 10.0, 20.0)
    );
    assert!(mill.inverse(0.0, 1e9).is_err());

    // Azimuthal
    assert!(AzimuthalEquidistant::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let aeqd = AzimuthalEquidistant::new(wgs, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            aeqd.ellipsoid(),
            aeqd.lon_0(),
            aeqd.lat_0(),
            aeqd.x_0(),
            aeqd.y_0()
        ),
        (wgs, 0.1, 0.5, 10.0, 20.0)
    );
    let aeqd_s = AzimuthalEquidistant::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(aeqd_s.forward(core::f64::consts::PI, 0.0).is_err()); // antipode on equator
    assert!(aeqd_s.inverse(1e9, 0.0).is_err());
    assert!(Orthographic::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let ortho = Orthographic::new(wgs, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            ortho.ellipsoid(),
            ortho.lon_0(),
            ortho.lat_0(),
            ortho.x_0(),
            ortho.y_0()
        ),
        (wgs, 0.1, 0.5, 10.0, 20.0)
    );
    assert!(ortho.forward(0.1 + core::f64::consts::PI, -0.5).is_err());
    assert!(ortho.inverse(1e9, 0.0).is_err());
    assert!(Gnomonic::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let gnom = Gnomonic::new(sph, 0.1, 0.5, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            gnom.ellipsoid(),
            gnom.lon_0(),
            gnom.lat_0(),
            gnom.x_0(),
            gnom.y_0()
        ),
        (sph, 0.1, 0.5, 10.0, 20.0)
    );
    assert!(gnom.forward(0.1 + core::f64::consts::PI, 0.0).is_err());

    // Pseudocylindrical & Misc
    assert!(Sinusoidal::new(wgs, f64::NAN, 0.0, 0.0).is_err());
    let sinu = Sinusoidal::new(wgs, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (sinu.ellipsoid(), sinu.lon_0(), sinu.x_0(), sinu.y_0()),
        (wgs, 0.1, 10.0, 20.0)
    );
    assert!(sinu.inverse(1e8, 0.0).is_err());
    assert!(sinu.inverse(0.0, 1e9).is_err());
    assert!(Robinson::new(wgs, f64::NAN, 0.0, 0.0).is_err());
    let robin = Robinson::new(wgs, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (robin.ellipsoid(), robin.lon_0(), robin.x_0(), robin.y_0()),
        (wgs, 0.1, 10.0, 20.0)
    );
    assert!(robin.inverse(0.0, 1e9).is_err());
    assert!(robin.inverse(1e9, 20.0).is_err());
    assert!(Mollweide::new(sph, f64::NAN, 0.0, 0.0).is_err());
    let moll = Mollweide::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (moll.ellipsoid(), moll.lon_0(), moll.x_0(), moll.y_0()),
        (sph, 0.1, 10.0, 20.0)
    );
    assert!(moll.inverse(0.0, 1e9).is_err());
    assert!(EckertIV::new(sph, f64::NAN, 0.0, 0.0).is_err());
    let e4 = EckertIV::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (e4.ellipsoid(), e4.lon_0(), e4.x_0(), e4.y_0()),
        (sph, 0.1, 10.0, 20.0)
    );
    assert!(e4.inverse(0.0, 1e9).is_err());
    assert!(EckertVI::new(sph, f64::NAN, 0.0, 0.0).is_err());
    let e6 = EckertVI::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (e6.ellipsoid(), e6.lon_0(), e6.x_0(), e6.y_0()),
        (sph, 0.1, 10.0, 20.0)
    );
    assert!(e6.inverse(0.0, 1e9).is_err());
    assert!(NewZealandMapGrid::new(wgs, f64::NAN, 0.0, 0.0, 0.0).is_err());
    let nz = NewZealandMapGrid::nzgd49().unwrap();
    assert_eq!(nz.ellipsoid(), Ellipsoid::from_name("intl").unwrap());
    assert!((nz.x_0() - 2_510_000.0).abs() < 1e-6);
    assert!((nz.y_0() - 6_023_150.0).abs() < 1e-6);
    assert!(nz.lon_0() > 3.0 && nz.lat_0() < 0.0);
    assert!(nz.inverse(1e10, 1e10).is_err());
    assert!(VanDerGrinten::new(sph, f64::NAN, 0.0, 0.0).is_err());
    let vg = VanDerGrinten::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert_eq!(
        (vg.ellipsoid(), vg.lon_0(), vg.x_0(), vg.y_0()),
        (sph, 0.1, 10.0, 20.0)
    );
    assert!(vg.inverse(1e9, 1e9).is_err());
    assert!(
        SwissObliqueCylindrical::new(wgs, 0.0, core::f64::consts::FRAC_PI_2, 1.0, 0.0, 0.0)
            .is_err()
    );
    let sm = SwissObliqueCylindrical::new(wgs, 0.1, 0.8, 1.0, 10.0, 20.0).unwrap();
    assert_eq!(
        (
            sm.ellipsoid(),
            sm.lon_0(),
            sm.lat_0(),
            sm.k_0(),
            sm.x_0(),
            sm.y_0()
        ),
        (wgs, 0.1, 0.8, 1.0, 10.0, 20.0)
    );
    assert!(sm.forward(0.1, core::f64::consts::FRAC_PI_2).is_err());
    assert!(AlaskaConformal::new(wgs, f64::NAN, 0.0).is_err());
    let ak = AlaskaConformal::new(wgs, 10.0, 20.0).unwrap();
    assert_eq!((ak.ellipsoid(), ak.x_0(), ak.y_0()), (wgs, 10.0, 20.0));
    assert!(ak.lon_0() < 0.0 && ak.lat_0() > 1.0);
    assert!(ak.inverse(1e10, 1e10).is_err());
}

#[test]
fn exhaustive_domain_guard_and_spec_sweep() {
    use core::f64::consts::FRAC_PI_2;
    use proj_lite_rs::projections::ProjectionSpec;

    let wgs = Ellipsoid::wgs84();
    let sph = Ellipsoid::sphere(6_371_000.0).unwrap();

    // 1. Ellipsoid edge branches
    let near_sph = Ellipsoid::from_a_f(6_378_137.0, 1.0e-22).unwrap();
    assert!((near_sph.qsfn(0.5) - 1.0).abs() < 1e-12);
    assert!((sph.meridional_radius(0.5) - 6_371_000.0).abs() < 1e-9);
    assert!((wgs.meridional_radius(0.5) - 6_350_000.0).abs() < 50_000.0);
    assert!(sph.inv_authalic_q(2.5).is_err());
    assert!((wgs.inv_authalic_q(wgs.qp() - 1.0e-15).unwrap() - FRAC_PI_2).abs() < 1e-6);
    assert!(wgs.phi2(f64::NAN).is_err());
    // Extreme eccentricity probes iteration boundaries safely (result checked only for no panic).
    let flat = Ellipsoid::from_a_e(1000.0, 0.999_99).unwrap();
    let q_flat = flat.inv_authalic_q(flat.qp() * 0.999).unwrap();
    assert!(q_flat.is_finite() && q_flat.abs() <= FRAC_PI_2);
    let m_flat = flat.inv_meridional_distance(flat.meridional_distance(1.5) + 0.01);
    assert!(m_flat.is_err() || m_flat.unwrap().is_finite());
    assert!(flat.inv_isometric_lat(5.0).is_err());
    if let Ok(v) = flat.inv_conformal_chi(0.2) {
        assert!(v.is_finite());
    }
    assert!(Ellipsoid::from_a_b(1.0e308, 1.0e308 * 0.99).is_ok());
    assert!(Ellipsoid::from_a_b(1.0e308, 1.0e308 * 1.0e-160).is_err());

    // 2. Helmert, AngularUnit, AxisOrder edge branches
    let h_deg = HelmertParams::Transform7 {
        dx: 1.0,
        dy: 2.0,
        dz: 3.0,
        rx_arcsec: 0.1,
        ry_arcsec: 0.2,
        rz_arcsec: 0.3,
        ds_ppm: -1_000_000.0,
        convention: HelmertConvention::PositionVector,
    };
    assert!(h_deg.inverse(1.0, 2.0, 3.0).is_err());
    assert!(geodetic_to_geocentric(&wgs, 0.0, 2.0, 0.0).is_err());
    assert!(
        datum_shift_geographic(
            &wgs,
            &HelmertParams::Identity,
            &sph,
            &HelmertParams::Identity,
            0.0,
            2.0,
            0.0
        )
        .is_err()
    );
    let h_nan = HelmertParams::Transform7 {
        dx: f64::NAN,
        dy: 0.0,
        dz: 0.0,
        rx_arcsec: 0.0,
        ry_arcsec: 0.0,
        rz_arcsec: 0.0,
        ds_ppm: 0.0,
        convention: HelmertConvention::PositionVector,
    };
    assert!(
        datum_shift_geographic(&wgs, &h_nan, &sph, &HelmertParams::Identity, 0.1, 0.1, 0.0)
            .is_err()
    );
    assert!(
        datum_shift_geographic(&wgs, &HelmertParams::Identity, &sph, &h_deg, 0.1, 0.1, 0.0)
            .is_err()
    );
    let flat_geo = Ellipsoid::from_a_e(1000.0, 0.999_999).unwrap();
    let (_, fg_lat, fg_h) = geocentric_to_geodetic(&flat_geo, 5.0, 0.0, 5.0).unwrap();
    assert!(fg_lat.abs() <= FRAC_PI_2 && fg_h.is_finite());
    let h_inf = HelmertParams::Shift3 {
        dx: 1.0e308,
        dy: 0.0,
        dz: 0.0,
    };
    assert!(h_inf.forward(1.0e308, 0.0, 0.0).is_err());
    assert!(h_inf.inverse(-1.0e308, 0.0, 0.0).is_err());

    let au_rad = AngularUnit::from_to_rad(1.0).unwrap();
    assert_eq!(au_rad.name(), Some("radian"));
    let au_deg = AngularUnit::from_to_rad(DEG_TO_RAD).unwrap();
    assert_eq!(au_deg.name(), Some("degree"));
    assert!((au_deg.to_deg_factor() - 1.0).abs() < 1e-12);
    assert_eq!(AxisOrder::from_proj4("end").unwrap().to_proj4(), "end");
    assert!(AxisOrder::from_proj4("enx").is_err());

    // 3. ProjectionSpec sweep for NaN/OutOfDomain latitude/longitude guards on ALL 30 variants
    let specs = vec![
        ProjectionSpec::TransverseMercator(
            TransverseMercator::new(wgs, 0.0, 0.0, 0.9996, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::TransverseMercatorSouthOrientated(
            TransverseMercatorSouthOrientated::new(wgs, 0.0, 0.0, 1.0, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Utm(Utm::new(wgs, 32, true).unwrap()),
        ProjectionSpec::Mercator(Mercator::new_1sp(wgs, 0.0, 1.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::WebMercator(WebMercator::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::ObliqueMercator(
            ObliqueMercator::new_azimuth(wgs, 0.0, 0.5, 0.4, None, 1.0, 0.0, 0.0, false, false)
                .unwrap(),
        ),
        ProjectionSpec::Laborde(Laborde::new(wgs, 0.8, -0.3, 0.3, 0.9995, 0.0, 0.0).unwrap()),
        ProjectionSpec::SwissObliqueCylindrical(
            SwissObliqueCylindrical::new(wgs, 0.1, 0.8, 1.0, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::AlaskaConformal(AlaskaConformal::new(wgs, 0.0, 0.0).unwrap()),
        ProjectionSpec::LambertConformalConic(
            LambertConformalConic::new_2sp(wgs, 0.0, 0.5, 0.4, 0.6, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::LambertAzimuthalEqualArea(
            LambertAzimuthalEqualArea::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::AlbersEqualArea(
            AlbersEqualArea::new(wgs, 0.0, 0.5, 0.4, 0.6, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::CylindricalEqualArea(
            CylindricalEqualArea::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Stereographic(Stereographic::new(wgs, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::PolarStereographic(
            PolarStereographic::new_variant_c(wgs, 0.0, -1.2, 100.0, 200.0).unwrap(),
        ),
        ProjectionSpec::ObliqueStereographic(
            ObliqueStereographic::new(wgs, 0.0, 0.8, 1.0, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Equirectangular(
            Equirectangular::new(wgs, 0.0, 0.0, 0.3, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::CassiniSoldner(CassiniSoldner::new(wgs, 0.0, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Polyconic(Polyconic::new(wgs, 0.0, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::EquidistantConic(
            EquidistantConic::new(wgs, 0.0, 0.5, 0.4, 0.6, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::AzimuthalEquidistant(
            AzimuthalEquidistant::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        ProjectionSpec::Orthographic(Orthographic::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap()),
        ProjectionSpec::Gnomonic(Gnomonic::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap()),
        ProjectionSpec::Sinusoidal(Sinusoidal::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Robinson(Robinson::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Mollweide(Mollweide::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::Miller(Miller::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::NewZealandMapGrid(NewZealandMapGrid::nzgd49().unwrap()),
        ProjectionSpec::VanDerGrinten(VanDerGrinten::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::EckertIV(EckertIV::new(wgs, 0.0, 0.0, 0.0).unwrap()),
        ProjectionSpec::EckertVI(EckertVI::new(wgs, 0.0, 0.0, 0.0).unwrap()),
    ];
    for spec in &specs {
        assert!(spec.forward(f64::NAN, 0.0).is_err());
        assert!(spec.forward(0.0, f64::NAN).is_err());
        assert!(spec.forward(0.0, 2.0).is_err());
        assert!(spec.inverse(f64::NAN, 0.0).is_err());
        assert!(spec.inverse(0.0, f64::INFINITY).is_err());
    }

    // 4. Projection-specific sphere/ellipsoid/singularity/domain edges
    assert!(Mercator::new_2sp(wgs, 0.0, FRAC_PI_2, 0.0, 0.0).is_err());
    assert!(Equirectangular::new(wgs, 0.0, 0.0, FRAC_PI_2, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(wgs, 0.0, 0.0, 0.3, -0.3, 0.0, 0.0).is_err());
    let eqdc_s = EquidistantConic::new(sph, 0.0, 0.5, 0.4, 0.6, 0.0, 0.0).unwrap();
    let (ex, ey) = eqdc_s.forward(0.0, 0.0).unwrap();
    assert!(eqdc_s.inverse(ex, ey).is_ok());

    let lcc_s = LambertConformalConic::new_2sp(sph, 0.0, 0.3, 0.5, 0.5, 0.0, 0.0).unwrap();
    assert!(lcc_s.forward(0.1, 0.5).is_ok());
    assert!(LambertConformalConic::new_2sp(wgs, 0.0, 0.0, 2.0e-10, -5.0e-11, 0.0, 0.0).is_err());

    assert!(CylindricalEqualArea::new(wgs, 0.0, FRAC_PI_2, 0.0, 0.0).is_err());
    let cea = CylindricalEqualArea::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap();
    assert!(cea.k_0() > 0.0);

    let aea_s = AlbersEqualArea::new(sph, 0.0, 0.0, 0.3, 0.6, 0.0, 0.0).unwrap();
    let (ax, ay) = aea_s.forward(0.2, 0.4).unwrap();
    assert!(aea_s.inverse(ax, ay).is_ok());
    assert!(AlbersEqualArea::new(wgs, 0.0, 0.0, 2.0e-10, -5.0e-11, 0.0, 0.0).is_err());
    let aea_pole =
        AlbersEqualArea::new(sph, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2, 0.0, 0.0).unwrap();
    assert!(aea_pole.forward(0.0, FRAC_PI_2).is_ok());
    assert!(aea_pole.inverse(0.0, 0.0).is_ok());
    let aea_neg = AlbersEqualArea::new(wgs, 0.0, -0.4, -0.3, -0.6, 10.0, 20.0).unwrap();
    let (anx, any) = aea_neg.forward(0.2, -0.5).unwrap();
    assert!(aea_neg.inverse(anx, any).is_ok());

    for &ell in &[sph, wgs] {
        let np = LambertAzimuthalEqualArea::new(ell, 0.0, FRAC_PI_2, 0.0, 0.0).unwrap();
        assert!(np.forward(0.0, -FRAC_PI_2).is_err());
        assert!(np.inverse(2.0e7, 0.0).is_err());
        assert!(np.inverse(0.0, 0.0).is_ok());

        let sp = LambertAzimuthalEqualArea::new(ell, 0.0, -FRAC_PI_2, 0.0, 0.0).unwrap();
        assert!(sp.forward(0.0, FRAC_PI_2).is_err());
        assert!(sp.inverse(2.0e7, 0.0).is_err());

        let eq = LambertAzimuthalEqualArea::new(ell, 0.0, 0.0, 0.0, 0.0).unwrap();
        assert!(eq.forward(core::f64::consts::PI, 0.0).is_err());
        assert!(eq.inverse(2.0e7, 0.0).is_err());
        assert!(eq.inverse(0.0, 0.0).is_ok());

        let ob = LambertAzimuthalEqualArea::new(ell, 0.0, 0.5, 0.0, 0.0).unwrap();
        assert!(ob.forward(core::f64::consts::PI, -0.5).is_err());
    }

    assert!(PolarStereographic::new_variant_b(wgs, 0.0, 0.0, 0.0, 0.0).is_err());
    let ps_pole = PolarStereographic::new_variant_b(wgs, 0.0, FRAC_PI_2, 0.0, 0.0).unwrap();
    let (px, py) = ps_pole.forward(0.2, 1.2).unwrap();
    assert!(ps_pole.inverse(px, py).is_ok());
    let ps_sph = PolarStereographic::new_variant_b(sph, 0.0, 1.2, 0.0, 0.0).unwrap();
    let (psx, psy) = ps_sph.forward(0.2, 1.2).unwrap();
    assert!(ps_sph.inverse(psx, psy).is_ok());

    let aeqd_np = AzimuthalEquidistant::new(wgs, 0.0, FRAC_PI_2, 0.0, 0.0).unwrap();
    assert!(aeqd_np.forward(0.5, 0.3).is_ok());
    assert!(aeqd_np.forward(0.0, 0.3).is_ok());
    let aeqd_sp = AzimuthalEquidistant::new(wgs, 0.0, -FRAC_PI_2, 0.0, 0.0).unwrap();
    assert!(aeqd_sp.forward(0.5, -0.3).is_ok());
    let aeqd_ob = AzimuthalEquidistant::new(wgs, 0.0, 0.4, 0.0, 0.0).unwrap();
    assert!(aeqd_ob.forward(0.0, FRAC_PI_2).is_ok());
    assert!(aeqd_ob.forward(0.0, -FRAC_PI_2).is_ok());
    assert!(aeqd_ob.forward(0.0, 0.8).is_ok());
    assert!(aeqd_ob.forward(core::f64::consts::PI, -0.4).is_ok());
    assert!(
        aeqd_ob
            .forward(core::f64::consts::PI - 1.0e-5, -0.4)
            .is_ok()
    );
    assert!(aeqd_ob.forward(0.0, 0.4).is_ok());
    let aeqd_south_ob = AzimuthalEquidistant::new(wgs, 0.0, -0.4, 0.0, 0.0).unwrap();
    assert!(aeqd_south_ob.forward(0.5, -0.2).is_ok());
    assert!(aeqd_ob.inverse(3.0e7, 0.0).is_err());
    let aeqd_s = AzimuthalEquidistant::new(sph, 0.0, 0.4, 0.0, 0.0).unwrap();
    assert!(aeqd_s.inverse(3.0e7, 0.0).is_err());

    let ortho_s = Orthographic::new(sph, 0.0, 0.5, 0.0, 0.0).unwrap();
    assert!(ortho_s.inverse(1.0e7, 0.0).is_err());
    let ortho_w = Orthographic::new(wgs, 0.0, 0.5, 0.0, 0.0).unwrap();
    assert!(ortho_w.inverse(1.0e7, 0.0).is_err());

    let cass_w = CassiniSoldner::new(wgs, 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(cass_w.forward(0.0, 0.5).is_ok());
    assert!(cass_w.inverse(0.0, 500_000.0).is_ok());
    assert!(cass_w.inverse(0.0, 2.0e7).is_err());
    let cass_s = CassiniSoldner::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(cass_s.forward(0.0, 0.5).is_ok());
    assert!(cass_s.inverse(0.0, 500_000.0).is_ok());

    let assert_inv_safe = |res: Result<(f64, f64), ProjError>| match res {
        Ok((lon, lat)) => assert!(lon.is_finite() && lat.is_finite()),
        Err(err) => assert!(!err.to_string().is_empty()),
    };
    let poly_w = Polyconic::new(wgs, 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(poly_w.inverse(0.0, 1.0e7).is_ok());
    assert_inv_safe(poly_w.inverse(5.0e7, 1.0e7));
    let poly_s = Polyconic::new(sph, 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(poly_s.inverse(0.0, 5.0e6).is_ok());
    assert_inv_safe(poly_s.inverse(2.0e7, 1.0e7));

    let om_neg =
        ObliqueMercator::new_azimuth(wgs, 0.0, -0.5, 0.4, None, 1.0, 0.0, 0.0, false, false)
            .unwrap();
    assert!(om_neg.forward(0.1, 0.2).is_ok());
    assert!(om_neg.inverse(0.0, 1.0e9).is_ok());
    assert!(om_neg.inverse(0.0, -1.0e9).is_ok());

    let lab_s = Laborde::new(sph, 0.8, -0.3, 0.3, 1.0, 0.0, 0.0).unwrap();
    let (lx, ly) = lab_s.forward(0.8, -0.3).unwrap();
    assert!(lab_s.inverse(lx, ly).is_ok());

    let tm_s = TransverseMercator::new(sph, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap();
    assert!(tm_s.forward(0.0, FRAC_PI_2).is_ok());
    assert!(tm_s.inverse(1.0e10, 0.0).is_err());
    let tm_w = TransverseMercator::new(wgs, 0.0, 0.0, 1.0, 0.0, 0.0).unwrap();
    assert!(tm_w.forward(0.0, FRAC_PI_2).is_ok());
    assert!(tm_w.inverse(1.0e10, 0.0).is_err());
    let tm_f04 = TransverseMercator::new(
        Ellipsoid::from_a_f(6_378_137.0, 0.04).unwrap(),
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
    .unwrap();
    let (fx04, fy04) = tm_f04.forward(0.15, 0.75).unwrap();
    let (flon04, flat04) = tm_f04.inverse(fx04, fy04).unwrap();
    assert!((flon04 - 0.15).abs() < 1e-10 && (flat04 - 0.75).abs() < 1e-10);
    let tm_extreme = TransverseMercator::new(
        Ellipsoid::from_a_es(1000.0, 0.99).unwrap(),
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!(tm_extreme.inverse(0.0, 100.0).is_err());

    let vg = VanDerGrinten::new(sph, 0.0, 10.0, 20.0).unwrap();
    assert!(vg.inverse(10.0, 20.0).is_ok());

    let sm = SwissObliqueCylindrical::new(wgs, 0.1, 0.8, 1.0, 0.0, 0.0).unwrap();
    assert!(sm.forward(0.1, -FRAC_PI_2).is_err());

    let ak = AlaskaConformal::new(wgs, 0.0, 0.0).unwrap();
    assert!(
        ak.forward(ak.lon_0() + core::f64::consts::PI, -ak.lat_0())
            .is_err()
    );

    let moll = Mollweide::new(sph, 0.1, 10.0, 20.0).unwrap();
    let (_, m_pole_y) = moll.forward(0.1, FRAC_PI_2).unwrap();
    assert!(moll.inverse(100.0, m_pole_y).is_err());
    assert!(moll.inverse(1.0e8, 20.0).is_err());

    let sinu = Sinusoidal::new(wgs, 0.1, 10.0, 20.0).unwrap();
    assert!(sinu.inverse(3.0e7, 20.0).is_err());
    let (_, sinu_pole_y) = sinu.forward(0.1, FRAC_PI_2).unwrap();
    assert!(sinu.inverse(100.0, sinu_pole_y).is_err());
    let e4 = EckertIV::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert!(e4.inverse(3.0e7, 20.0).is_err());
    let e6 = EckertVI::new(sph, 0.1, 10.0, 20.0).unwrap();
    assert!(e6.inverse(3.0e7, 20.0).is_err());

    // 5. Additional constructor & polar/singularity edge branches across projection families
    assert!(
        LambertConformalConic::new_1sp_variant_b(wgs, 0.5, 1.0, 0.0, FRAC_PI_2, 0.0, 0.0).is_ok()
    );
    assert!(LambertConformalConic::new_1sp_variant_b(wgs, 0.5, 1.0, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_2sp(wgs, 0.0, 2.0, 0.4, 0.6, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_2sp(wgs, 0.0, 0.5, 2.0, 0.6, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_2sp(wgs, 0.0, 0.5, 0.4, 2.0, 0.0, 0.0).is_err());

    assert!(LambertAzimuthalEqualArea::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(AlbersEqualArea::new(wgs, 0.0, 2.0, 0.4, 0.6, 0.0, 0.0).is_err());
    assert!(AlbersEqualArea::new(wgs, 0.0, 0.5, 2.0, 0.6, 0.0, 0.0).is_err());
    assert!(AlbersEqualArea::new(wgs, 0.0, 0.5, 0.4, 2.0, 0.0, 0.0).is_err());
    assert!(CylindricalEqualArea::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());

    assert!(Stereographic::new(wgs, 0.0, 2.0, 1.0, 0.0, 0.0).is_err());
    let st_np = Stereographic::new(wgs, 0.0, FRAC_PI_2, 1.0, 0.0, 0.0).unwrap();
    assert!(st_np.forward(0.0, -FRAC_PI_2).is_err());
    assert!(st_np.inverse(0.0, 0.0).is_ok());
    let st_sp = Stereographic::new(wgs, 0.0, -FRAC_PI_2, 1.0, 0.0, 0.0).unwrap();
    assert!(st_sp.forward(0.0, FRAC_PI_2).is_err());
    let (stx, sty) = st_sp.forward(0.2, -1.0).unwrap();
    assert!(st_sp.inverse(stx, sty).is_ok());

    assert!(PolarStereographic::new_variant_b(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(PolarStereographic::new_variant_c(wgs, 0.0, 2.0, 0.0, 0.0).is_err());

    assert!(ObliqueStereographic::new(wgs, 0.0, 2.0, 1.0, 0.0, 0.0).is_err());
    let ost_np = ObliqueStereographic::new(wgs, 0.0, FRAC_PI_2, 1.0, 10.0, 20.0).unwrap();
    assert!(ost_np.forward(0.0, -FRAC_PI_2).is_err());
    let ost_sph = ObliqueStereographic::new(sph, 0.0, 0.8, 1.0, 10.0, 20.0).unwrap();
    assert!(ost_sph.forward(core::f64::consts::PI, -0.8).is_err());
    assert!(ost_sph.inverse(10.0, 20.0).is_ok());

    assert!(TransverseMercator::new(wgs, 0.0, 2.0, 1.0, 0.0, 0.0).is_err());
    assert!(TransverseMercator::new(wgs, 0.0, FRAC_PI_2, 1.0, 0.0, 0.0).is_ok());
    assert!(TransverseMercatorSouthOrientated::new(wgs, 0.0, 2.0, 1.0, 0.0, 0.0).is_err());

    assert!(Equirectangular::new(wgs, 0.0, 2.0, 0.0, 0.0, 0.0).is_err());
    assert!(Equirectangular::new(wgs, 0.0, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(CassiniSoldner::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(cass_w.forward(0.0, FRAC_PI_2).is_ok());
    assert!(
        cass_w
            .inverse(0.0, wgs.meridional_distance(FRAC_PI_2))
            .is_ok()
    );
    assert!(cass_s.inverse(1.5e7, 0.0).is_err());
    assert_inv_safe(cass_w.inverse(2.0e7, 1.0e6));

    assert!(Polyconic::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    let (psx, psy) = poly_s.forward(0.5, FRAC_PI_2).unwrap();
    assert!(poly_s.inverse(psx, psy).is_ok());
    assert_inv_safe(poly_w.inverse(6.378e6, 2.0e-5));
    assert_inv_safe(poly_w.inverse(0.0, wgs.meridional_distance(FRAC_PI_2)));

    assert!(EquidistantConic::new(wgs, 0.0, 2.0, 0.4, 0.6, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(wgs, 0.0, 0.5, 2.0, 0.6, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(wgs, 0.0, 0.5, 0.4, 2.0, 0.0, 0.0).is_err());
    let eqdc_pole =
        EquidistantConic::new(sph, 0.0, FRAC_PI_2, FRAC_PI_2, FRAC_PI_2, 0.0, 0.0).unwrap();
    assert!(eqdc_pole.inverse(0.0, 0.0).is_ok());

    assert!(AzimuthalEquidistant::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(aeqd_np.inverse(0.0, 2.5e7).is_err());
    assert!(
        aeqd_ob
            .inverse(aeqd_ob.x_0() + 5.0e-13, aeqd_ob.y_0())
            .is_ok()
    );
    assert!(Orthographic::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(Gnomonic::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(NewZealandMapGrid::new(wgs, 0.0, 2.0, 0.0, 0.0).is_err());
    assert!(SwissObliqueCylindrical::new(wgs, 0.0, 2.0, 1.0, 0.0, 0.0).is_err());

    // 6. Additional singularity, polar, and convergence boundary tests
    let aeqd_wgs_ob = AzimuthalEquidistant::new(wgs, 0.2, 0.5, 0.0, 0.0).unwrap();
    assert_eq!(aeqd_wgs_ob.forward(0.2, 0.5).unwrap(), (0.0, 0.0));
    let aeqd_wgs_np = AzimuthalEquidistant::new(wgs, 0.0, FRAC_PI_2, 0.0, 0.0).unwrap();
    let (ax1, ay1) = aeqd_wgs_np.forward(0.5, 0.3).unwrap();
    assert!(aeqd_wgs_np.inverse(ax1, ay1).is_ok());
    let aeqd_wgs_sp = AzimuthalEquidistant::new(wgs, 0.0, -FRAC_PI_2, 0.0, 0.0).unwrap();
    let (ax2, ay2) = aeqd_wgs_sp.forward(0.5, -0.3).unwrap();
    assert!(aeqd_wgs_sp.inverse(ax2, ay2).is_ok());

    assert!(EquidistantConic::new(wgs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_err());

    let om_rot =
        ObliqueMercator::new_azimuth(wgs, 0.0, 0.0, 0.5, Some(0.5), 1.0, 0.0, 0.0, false, false)
            .unwrap();
    let (ox_p, oy_p) = om_rot.forward(0.0, FRAC_PI_2).unwrap();
    assert!(om_rot.inverse(ox_p, oy_p).is_ok());

    let lab_eq = Laborde::new(sph, 0.0, 0.3, 0.5, 1.0, 0.0, 0.0).unwrap();
    assert!(lab_eq.forward(core::f64::consts::PI, -0.3).is_err());

    let sm_sph = SwissObliqueCylindrical::new(sph, 0.0, 0.8, 1.0, 0.0, 0.0).unwrap();
    assert!(
        sm_sph
            .forward(core::f64::consts::PI, FRAC_PI_2 - 0.8)
            .is_err()
    );

    let tm_sph_eq = TransverseMercator::new(sph, 0.0, 0.0, 1.0, 0.0, 0.0).unwrap();
    assert!(tm_sph_eq.forward(FRAC_PI_2, 0.0).is_err());
    assert!(tm_sph_eq.inverse(0.0, sph.a() * FRAC_PI_2).is_ok());
    assert!((sph.meridional_radius(0.5) - sph.a()).abs() < 1e-9);
    assert!((sph.prime_vertical_radius(0.5) - sph.a()).abs() < 1e-9);
    assert_inv_safe(cass_w.inverse(1.0e8, 0.0));
    assert_inv_safe(cass_w.inverse(1.0e8, 1.0e8));
    assert_inv_safe(poly_w.inverse(1.0e8, 5.0e6));
    assert_inv_safe(poly_s.inverse(1.0e8, 5.0e6));

    // S2-T03 edge/overflow/singularity coverage: polar sterea, scale overflows, Gnomonic polar/horizon, Robinson clamp
    let ost_sp = ObliqueStereographic::new(wgs, 0.0, -FRAC_PI_2, 1.0, 10.0, 20.0).unwrap();
    assert!(ost_sp.forward(0.0, FRAC_PI_2).is_err());
    let (osx, osy) = ost_sp.forward(0.2, -1.4).unwrap();
    let (olon, olat) = ost_sp.inverse(osx, osy).unwrap();
    assert!((olon - 0.2).abs() < 1e-10 && (olat + 1.4).abs() < 1e-10);

    let gnom_np = Gnomonic::new(wgs, 0.1, FRAC_PI_2, 0.0, 0.0).unwrap();
    let (gx_n, gy_n) = gnom_np.forward(0.5, 1.2).unwrap();
    let (glon_n, glat_n) = gnom_np.inverse(gx_n, gy_n).unwrap();
    assert!((glon_n - 0.5).abs() < 1e-10 && (glat_n - 1.2).abs() < 1e-10);
    let gnom_sp = Gnomonic::new(wgs, 0.1, -FRAC_PI_2, 0.0, 0.0).unwrap();
    let (gx_s, gy_s) = gnom_sp.forward(0.5, -1.2).unwrap();
    let (glon_s, glat_s) = gnom_sp.inverse(gx_s, gy_s).unwrap();
    assert!((glon_s - 0.5).abs() < 1e-10 && (glat_s + 1.2).abs() < 1e-10);
    let gnom_ob = Gnomonic::new(wgs, 0.0, 0.7, 0.0, 0.0).unwrap();
    let (_, h_lat) = gnom_ob.inverse(0.0, 1.0e308).unwrap();
    assert!(h_lat.is_finite() && h_lat.abs() <= FRAC_PI_2);
    assert!(gnom_ob.forward(core::f64::consts::PI, 0.0).is_err());

    let rob = Robinson::new(wgs, 0.0, 0.0, 0.0).unwrap();
    let (r_lon, r_lat) = rob
        .inverse(1.0e8, 0.0)
        .unwrap_or((core::f64::consts::PI, 0.0));
    assert!(r_lon.is_finite() && r_lat.is_finite());
    let (rx_max, _) = rob.forward(core::f64::consts::PI, 0.0).unwrap();
    let (rl_max, _) = rob.inverse(rx_max + 0.5, 0.0).unwrap();
    assert!((rl_max - core::f64::consts::PI).abs() < 1e-6);

    assert!(
        Orthographic::new(wgs, 0.0, 0.5, 0.0, 0.0)
            .unwrap()
            .inverse(1.0e12, 0.0)
            .is_err()
    );
    assert!(
        Mercator::new_1sp(wgs, 0.0, 1.0, 0.0, 0.0)
            .unwrap()
            .forward(f64::NAN, 0.0)
            .is_err()
    );
    assert!(
        WebMercator::new(wgs, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(f64::NAN, 0.0)
            .is_err()
    );
    assert!(
        Miller::new(wgs, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(f64::NAN, 0.0)
            .is_err()
    );
    assert!(
        TransverseMercator::new(wgs, 0.0, 0.0, 1.0, 0.0, 0.0)
            .unwrap()
            .forward(f64::NAN, 0.0)
            .is_err()
    );

    let giant = Ellipsoid::sphere(1.0e306).unwrap();
    assert!(TransverseMercator::new(giant, 0.0, 0.0, 1000.0, 0.0, 0.0).is_err());
    assert!(
        TransverseMercator::new(
            Ellipsoid::sphere(1.5e308).unwrap(),
            0.0,
            89.0 * proj_lite_rs::DEG_TO_RAD,
            1.0,
            0.0,
            0.0
        )
        .is_err()
    );
    assert!(Mercator::new_1sp(giant, 0.0, 1000.0, 0.0, 0.0).is_err());
    assert!(Stereographic::new(giant, 0.0, 0.0, 1000.0, 0.0, 0.0).is_err());
    assert!(ObliqueStereographic::new(giant, 0.0, 0.5, 1000.0, 0.0, 0.0).is_err());
    assert!(PolarStereographic::new_variant_c(giant, 0.0, 1.0, 0.0, 0.0).is_ok()); // stays finite < f64::MAX
    assert!(
        ObliqueMercator::new_azimuth(giant, 0.0, 0.5, 0.4, None, 1000.0, 0.0, 0.0, false, false)
            .is_err()
    );
    assert!(
        ObliqueMercator::new_two_point(
            wgs, 0.5, 0.0, 0.1, 0.2, 0.3, 1.0e305, 0.0, 0.0, false, false
        )
        .is_err()
    );
    assert!(Laborde::new(wgs, 0.0, 0.5, 0.3, 1.0e305, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_1sp(giant, 0.0, 0.5, 1000.0, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_2sp(giant, 0.0, 0.5, 1.0e-5, 2.0e-5, 0.0, 0.0).is_err());
    assert!(AlbersEqualArea::new(giant, 0.0, 0.5, 1.0e-5, 2.0e-5, 0.0, 0.0).is_err());
    let huge_ell = Ellipsoid::from_a_b(1.5e308, 1.5e308 * 0.999).unwrap();
    assert!(Mollweide::new(huge_ell, 0.0, 0.0, 0.0).is_err());
    assert!(EckertIV::new(huge_ell, 0.0, 0.0, 0.0).is_err());
    assert!(SwissObliqueCylindrical::new(giant, 0.0, 0.5, 1000.0, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(giant, 0.0, 0.5, 1.0e-5, 2.0e-5, 0.0, 0.0).is_err());
    assert!(EquidistantConic::new(wgs, 0.0, 0.0, 0.5, -0.5 + 1.5e-10, 0.0, 0.0).is_err());
    assert!(
        Orthographic::new(wgs, 0.0, 0.0, 0.0, 0.0)
            .unwrap()
            .inverse(0.0, 6_370_000.0)
            .is_err()
    );
    let _ = gnom_ob.forward(0.0, FRAC_PI_2);
    assert_inv_safe(gnom_ob.inverse(1.0e308, 1.0e308));
    assert_inv_safe(gnom_ob.inverse(1.5e308, 1.5e308));
    assert_inv_safe(gnom_ob.inverse(100_000.0, 100_000.0));

    // Wave 3C R2 finite output & derived-scale guards (SAFE-S2T03-R2-001/002):
    assert!(Ellipsoid::from_a_b(1.0e308, 1.0).is_err());
    assert!(
        CylindricalEqualArea::new(Ellipsoid::sphere(1.0e308).unwrap(), 0.0, 1.5, 0.0, 0.0).is_err()
    );
    assert!(CylindricalEqualArea::new(wgs, 0.0, 1.4, 0.0, 0.0).is_ok());
    let cea_huge =
        CylindricalEqualArea::new(Ellipsoid::sphere(1.0e308).unwrap(), 0.0, 0.0, 0.0, 0.0).unwrap();
    assert!(cea_huge.forward(2.0, 0.0).is_err());
    assert!(cea_huge.inverse(0.0, 1.0e308).is_err());
    let ps_giant = PolarStereographic::new_variant_c(giant, 0.0, 0.5, 0.0, 0.0).unwrap();
    assert!(ps_giant.forward(0.0, -1.56).is_err());
    let (plon, plat) = ps_giant.inverse(1.0e308, 1.0e308).unwrap();
    assert!(plon.is_finite() && plat.is_finite());

    // Wave 3C R2 angle UOM overflow path:
    assert!(proj_lite_rs::uom::angle_to_deg(1.0e308, "EPSG", "9101", Some(1.0)).is_err());

    if let Ok(huge_flat) = Ellipsoid::from_a_b(1.75e308, 1.0e307) {
        let _ = LambertAzimuthalEqualArea::new(huge_flat, 0.0, 0.7, 0.0, 0.0);
    }
    assert!(
        TransverseMercator::new(Ellipsoid::sphere(1.0e308).unwrap(), 0.0, 0.0, 1.0, 0.0, 0.0)
            .unwrap()
            .forward(1.56, 0.0)
            .is_err()
    );

    // Output check_finite_2d guards across all concrete projections (SAFE-S2T03-R2-001):
    let ell_tiny = Ellipsoid::sphere(1.0e-6).unwrap();
    let ell_huge = Ellipsoid::sphere(1.7e308).unwrap();
    for spec in [
        proj_lite_rs::projections::ProjectionSpec::Mercator(
            Mercator::new_1sp(ell_tiny, 0.0, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Equirectangular(
            Equirectangular::new(ell_tiny, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::CassiniSoldner(
            CassiniSoldner::new(ell_tiny, 0.0, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Polyconic(
            Polyconic::new(ell_tiny, 0.0, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Miller(
            Miller::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Sinusoidal(
            Sinusoidal::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Mollweide(
            Mollweide::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::EckertIV(
            EckertIV::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::EckertVI(
            EckertVI::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Robinson(
            Robinson::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::VanDerGrinten(
            VanDerGrinten::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::LambertConformalConic(
            LambertConformalConic::new_1sp(ell_tiny, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Stereographic(
            Stereographic::new(ell_tiny, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::ObliqueStereographic(
            ObliqueStereographic::new(ell_tiny, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::AzimuthalEquidistant(
            AzimuthalEquidistant::new(ell_tiny, 0.0, 0.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Orthographic(
            Orthographic::new(ell_tiny, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Gnomonic(
            Gnomonic::new(ell_tiny, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::ObliqueMercator(
            ObliqueMercator::new_azimuth(
                ell_tiny, 0.0, 0.5, 0.5, None, 1.0, 0.0, 0.0, false, false,
            )
            .unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::SwissObliqueCylindrical(
            SwissObliqueCylindrical::new(ell_tiny, 0.0, 0.5, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::Laborde(
            Laborde::new(ell_tiny, 0.0, 0.5, 0.3, 1.0, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::AlaskaConformal(
            AlaskaConformal::new(ell_tiny, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::NewZealandMapGrid(
            NewZealandMapGrid::new(ell_tiny, 0.0, 0.5, 0.0, 0.0).unwrap(),
        ),
        proj_lite_rs::projections::ProjectionSpec::WebMercator(
            WebMercator::new(ell_tiny, 0.0, 0.0, 0.0).unwrap(),
        ),
    ] {
        let _ = spec.inverse(1.0e306, 1.0e306);
    }
    assert!(
        Equirectangular::new(ell_huge, 0.0, 0.0, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        Sinusoidal::new(ell_huge, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        Miller::new(ell_huge, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    let ell_moll = Ellipsoid::sphere(6.0e307).unwrap();
    assert!(
        Mollweide::new(ell_moll, 0.0, 1.7e308, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        EckertIV::new(ell_moll, 0.0, 1.7e308, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        EckertVI::new(ell_moll, 0.0, 1.7e308, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        Robinson::new(ell_moll, 0.0, 1.7e308, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        AzimuthalEquidistant::new(ell_huge, 0.0, 0.0, 0.0, 0.0)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        Orthographic::new(ell_huge, 0.0, 0.0, 1.7e308, 1.7e308)
            .unwrap()
            .forward(1.0, 0.5)
            .is_err()
    );
    assert!(
        Gnomonic::new(ell_huge, 0.0, 0.0, 1.7e308, 1.7e308)
            .unwrap()
            .forward(1.0, 0.5)
            .is_err()
    );
    assert!(
        Polyconic::new(ell_huge, 0.0, 0.0, 1.7e308, 1.7e308)
            .unwrap()
            .forward(2.0, 0.0)
            .is_err()
    );
    assert!(
        CassiniSoldner::new(ell_huge, 0.0, 0.0, 1.7e308, 1.7e308)
            .unwrap()
            .forward(1.0, 0.5)
            .is_err()
    );

    // PolarStereographic Variant C northing overflow inside new_variant_b:
    assert!(PolarStereographic::new_variant_c(ell_huge, 0.0, 0.0, 0.0, 1.7e308).is_err());

    // Near-equatorial antipodal & tiny-offset ellipsoidal AEQD inverse sweep:
    let aeqd_eq = AzimuthalEquidistant::new(wgs, 0.0, 0.0, 0.0, 0.0).unwrap();
    for (lon_deg, lat_deg) in [
        (1.0e-10, 1.0e-10),
        (-1.0e-9, 1.0e-9),
        (179.999_999, 1.0e-11),
        (179.5, -1.0e-6),
    ] {
        let lon_r = lon_deg * DEG_TO_RAD;
        let lat_r = lat_deg * DEG_TO_RAD;
        let (x, y) = aeqd_eq.forward(lon_r, lat_r).unwrap();
        let (rlon, rlat) = aeqd_eq.inverse(x, y).unwrap();
        assert!((rlon - lon_r).abs() < 1.0e-9 && (rlat - lat_r).abs() < 1.0e-11);
    }
    for (lat0_d, lon_d, lat_d) in [
        (1.0e-8, 179.999, -1.0e-8),
        (10.0, 180.0, -10.0),
        (10.0, 179.999_9, -10.0),
        (30.0, 179.612, -30.0),
        (30.0, 179.6, -30.000_01),
        (45.0, 179.999_9, -45.0),
        (1.0e-12, 179.999_999_9, -1.0e-12),
        (1.0e-10, 179.396, -1.0e-10),
        (0.0, 179.999_999_9, 1.0e-11),
        (89.9, 179.9, -89.9),
    ] {
        let aeqd_anti = AzimuthalEquidistant::new(wgs, 0.0, lat0_d * DEG_TO_RAD, 0.0, 0.0).unwrap();
        let (ax, ay) = aeqd_anti
            .forward(lon_d * DEG_TO_RAD, lat_d * DEG_TO_RAD)
            .unwrap();
        let (alon, alat) = aeqd_anti.inverse(ax, ay).unwrap();
        let dlon_err = wrap_lon_rad(alon - lon_d * DEG_TO_RAD).abs();
        let dlat_err = (alat - lat_d * DEG_TO_RAD).abs();
        assert!(
            dlon_err < 1.0e-5 && dlat_err < 1.0e-8,
            "antipodal ({lat0_d}, {lon_d}, {lat_d}): fwd=({ax}, {ay}) alon_deg={} alat_deg={}",
            alon / DEG_TO_RAD,
            alat / DEG_TO_RAD
        );
    }

    // Wave 3C R3 SAFE-S2T03-R3-001: all 7 live NaN/Inf repros & underflowed scale constants
    let earth_sph = Ellipsoid::sphere(6_378_137.0).unwrap();
    let giant_ell = Ellipsoid::from_a_b(1.0e308, 0.99e308).unwrap();
    let max_sph = Ellipsoid::sphere(f64::MAX).unwrap();
    let min_sub_sph = Ellipsoid::sphere(f64::from_bits(1)).unwrap();

    // 1. CassiniSoldner spherical inverse overflow -> dy = -inf -> Err
    assert!(
        CassiniSoldner::new(earth_sph, 0.0, 0.0, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(1.0e308, -1.0e308)
            .is_err()
    );
    // 2. Gnomonic spherical & ellipsoidal inverse overflow -> Err
    assert!(
        Gnomonic::new(earth_sph, 0.0, 0.5, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(1.0e308, -1.0e308)
            .is_err()
    );
    // 3. AzimuthalEquidistant ellipsoidal inverse overflow -> Err
    assert!(
        AzimuthalEquidistant::new(giant_ell, 0.0, 0.0, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(-1.0e308, 1.0e308)
            .is_err()
    );
    assert!(
        AzimuthalEquidistant::new(earth_sph, 0.0, 0.0, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(1.0e308, -1.0e308)
            .is_err()
    );
    // 4. Orthographic f64::MAX sphere inverse overflow -> Err
    assert!(
        Orthographic::new(max_sph, 0.0, 0.5, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(-1.0e308, 1.0e308)
            .is_err()
    );
    // 5. VanDerGrinten early returns on large ellipsoid -> Err (not Ok(inf))
    let vg_giant = VanDerGrinten::new(giant_ell, 0.0, 0.0, 0.0).unwrap();
    assert!(vg_giant.forward(0.0, 0.5).is_err());
    assert!(vg_giant.forward(core::f64::consts::PI, 0.0).is_err());
    // 6 & 7. EckertIV / EckertVI underflowed scale constants on subnormal sphere -> Err in new()
    assert!(EckertIV::new(min_sub_sph, 0.0, 0.0, 0.0).is_err());
    assert!(EckertVI::new(min_sub_sph, 0.0, 0.0, 0.0).is_err());

    // Additional underflowed/overflowed scale constants and extreme early-return guards
    let robin_min = Robinson::new(min_sub_sph, 0.0, 0.0, 0.0).unwrap();
    assert_inv_safe(robin_min.inverse(0.0, f64::from_bits(1) * 1.3523));
    assert!(Robinson::new(max_sph, 0.0, 0.0, 0.0).is_err());
    assert!(CylindricalEqualArea::new(min_sub_sph, 0.0, 0.0, 0.0, 0.0).is_err());
    assert!(Mercator::new_1sp(min_sub_sph, 0.0, 0.1, 0.0, 0.0).is_err());
    assert!(Mercator::new_2sp(min_sub_sph, 0.0, 1.3, 0.0, 0.0).is_err());
    assert!(Stereographic::new(min_sub_sph, 0.0, 0.0, 0.1, 0.0, 0.0).is_err());
    assert!(ObliqueStereographic::new(min_sub_sph, 0.0, 0.5, 0.1, 0.0, 0.0).is_err());
    assert!(TransverseMercator::new(min_sub_sph, 0.0, 0.0, 0.1, 0.0, 0.0).is_err());
    assert!(
        ObliqueMercator::new_azimuth(
            min_sub_sph,
            0.0,
            0.5,
            0.4,
            None,
            0.1,
            0.0,
            0.0,
            false,
            false
        )
        .is_err()
    );
    assert!(Laborde::new(min_sub_sph, 0.0, 0.5, 0.3, 0.1, 0.0, 0.0).is_err());
    assert!(SwissObliqueCylindrical::new(min_sub_sph, 0.0, 0.5, 0.1, 0.0, 0.0).is_err());
    assert!(LambertConformalConic::new_1sp(min_sub_sph, 0.0, 0.5, 0.1, 0.0, 0.0).is_err());
    assert!(
        Sinusoidal::new(Ellipsoid::sphere(f64::from_bits(2)).unwrap(), 0.0, 0.0, 0.0)
            .unwrap()
            .inverse(0.0, f64::from_bits(3))
            .is_err()
    );
    assert_inv_safe(
        Polyconic::new(min_sub_sph, 0.0, 0.0, 0.0, 0.0)
            .unwrap()
            .inverse(0.0, f64::from_bits(1)),
    );
    assert_inv_safe(
        CassiniSoldner::new(wgs, 0.0, 0.0, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(-1.0e308, 1.0e308),
    );
    assert_inv_safe(
        AzimuthalEquidistant::new(earth_sph, 0.0, FRAC_PI_2, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(1.0e308, -1.0e308),
    );
    assert_inv_safe(
        Orthographic::new(giant_ell, 0.0, 0.5, 1.0e308, 1.0e308)
            .unwrap()
            .inverse(-1.0e308, 1.0e308),
    );
}
