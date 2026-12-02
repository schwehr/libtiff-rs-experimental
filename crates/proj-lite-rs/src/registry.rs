// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Cleanroom compact built-in EPSG / `GeoTIFF` fallback registry (`S2-T02`).
//!
//! Provides zero-external-database geometric definitions for core ellipsoids, prime
//! meridians, datums, coordinate systems, geographic/projected/vertical/compound CRSs,
//! UTM zones (`1..=60`), common State Plane zones, Helmert datum shifts, and
//! alias/deprecation entries when no `proj.db` is available at runtime.

use crate::proj_db::{
    DbAlias, DbAxis, DbCompoundCrs, DbConversion, DbConversionParam, DbCoordinateSystem,
    DbDeprecation, DbEllipsoid, DbGeodeticCrs, DbGeodeticDatum, DbHelmertTransformation,
    DbPrimeMeridian, DbProjectedCrs, DbVerticalCrs, DbVerticalDatum,
};

struct EllipsoidSpec {
    auth: &'static str,
    code: &'static str,
    name: &'static str,
    a: f64,
    uom_code: &'static str,
    inv_f: Option<f64>,
    b: Option<f64>,
}

const ELLIPSOIDS: &[EllipsoidSpec] = &[
    EllipsoidSpec {
        auth: "EPSG",
        code: "7001",
        name: "Airy 1830",
        a: 6_377_563.396,
        uom_code: "9001",
        inv_f: Some(299.324_964_6),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7002",
        name: "Airy Modified 1849",
        a: 6_377_340.189,
        uom_code: "9001",
        inv_f: Some(299.324_964_6),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7003",
        name: "Australian National Spheroid",
        a: 6_378_160.0,
        uom_code: "9001",
        inv_f: Some(298.25),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7004",
        name: "Bessel 1841",
        a: 6_377_397.155,
        uom_code: "9001",
        inv_f: Some(299.152_812_8),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7005",
        name: "Bessel Modified",
        a: 6_377_492.018,
        uom_code: "9001",
        inv_f: Some(299.152_812_8),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7007",
        name: "Clarke 1858",
        a: 20_926_348.0,
        uom_code: "9005",
        inv_f: None,
        b: Some(20_855_233.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7008",
        name: "Clarke 1866",
        a: 6_378_206.4,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_356_583.8),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7011",
        name: "Clarke 1880 (IGN)",
        a: 6_378_249.2,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_356_515.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7012",
        name: "Clarke 1880 (RGS)",
        a: 6_378_249.145,
        uom_code: "9001",
        inv_f: Some(293.465),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7015",
        name: "Everest 1830 (1937 Adjustment)",
        a: 6_377_276.345,
        uom_code: "9001",
        inv_f: Some(300.801_7),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7016",
        name: "Everest 1830 (1967 Definition)",
        a: 6_377_298.556,
        uom_code: "9001",
        inv_f: Some(300.801_7),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7018",
        name: "Everest 1830 Modified",
        a: 6_377_304.063,
        uom_code: "9001",
        inv_f: Some(300.801_7),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7019",
        name: "GRS 1980",
        a: 6_378_137.0,
        uom_code: "9001",
        inv_f: Some(298.257_222_101),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7020",
        name: "Helmert 1906",
        a: 6_378_200.0,
        uom_code: "9001",
        inv_f: Some(298.3),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7021",
        name: "Indonesian National Spheroid",
        a: 6_378_160.0,
        uom_code: "9001",
        inv_f: Some(298.247),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7022",
        name: "International 1924",
        a: 6_378_388.0,
        uom_code: "9001",
        inv_f: Some(297.0),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7024",
        name: "Krassowsky 1940",
        a: 6_378_245.0,
        uom_code: "9001",
        inv_f: Some(298.3),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7025",
        name: "NWL 9D",
        a: 6_378_145.0,
        uom_code: "9001",
        inv_f: Some(298.25),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7027",
        name: "Plessis 1817",
        a: 6_376_523.0,
        uom_code: "9001",
        inv_f: Some(308.64),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7028",
        name: "Struve 1860",
        a: 6_378_298.3,
        uom_code: "9001",
        inv_f: Some(294.73),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7029",
        name: "War Office",
        a: 6_378_300.0,
        uom_code: "9001",
        inv_f: Some(296.0),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7030",
        name: "WGS 84",
        a: 6_378_137.0,
        uom_code: "9001",
        inv_f: Some(298.257_223_563),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7031",
        name: "GEM 10C",
        a: 6_378_137.0,
        uom_code: "9001",
        inv_f: Some(298.257_223_563),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7034",
        name: "Clarke 1880",
        a: 20_926_202.0,
        uom_code: "9005",
        inv_f: None,
        b: Some(20_854_895.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7035",
        name: "Sphere",
        a: 6_371_000.0,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_371_000.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7036",
        name: "GRS 1967",
        a: 6_378_160.0,
        uom_code: "9001",
        inv_f: Some(298.247_167_427),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7043",
        name: "WGS 72",
        a: 6_378_135.0,
        uom_code: "9001",
        inv_f: Some(298.26),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7048",
        name: "GRS 1980 Authalic Sphere",
        a: 6_371_007.0,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_371_007.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7050",
        name: "GRS 1967 Modified",
        a: 6_378_160.0,
        uom_code: "9001",
        inv_f: Some(298.25),
        b: None,
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7052",
        name: "Clarke 1866 Authalic Sphere",
        a: 6_370_997.0,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_370_997.0),
    },
    EllipsoidSpec {
        auth: "EPSG",
        code: "7059",
        name: "Popular Visualisation Sphere",
        a: 6_378_137.0,
        uom_code: "9001",
        inv_f: None,
        b: Some(6_378_137.0),
    },
];

struct PrimeMeridianSpec {
    code: &'static str,
    name: &'static str,
    longitude: f64,
    uom_code: &'static str,
}

const PRIME_MERIDIANS: &[PrimeMeridianSpec] = &[
    PrimeMeridianSpec {
        code: "1026",
        name: "Copenhagen",
        longitude: 12.34399,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8901",
        name: "Greenwich",
        longitude: 0.0,
        uom_code: "9102",
    },
    PrimeMeridianSpec {
        code: "8902",
        name: "Lisbon",
        longitude: -9.075_486_2,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8903",
        name: "Paris",
        longitude: 2.596_921_3,
        uom_code: "9105",
    },
    PrimeMeridianSpec {
        code: "8904",
        name: "Bogota",
        longitude: -74.04513,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8905",
        name: "Madrid",
        longitude: -3.411_455,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8906",
        name: "Rome",
        longitude: 12.27084,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8907",
        name: "Bern",
        longitude: 7.26225,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8908",
        name: "Jakarta",
        longitude: 106.482_779,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8909",
        name: "Ferro",
        longitude: -17.4,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8910",
        name: "Brussels",
        longitude: 4.220_471,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8911",
        name: "Stockholm",
        longitude: 18.03298,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8912",
        name: "Athens",
        longitude: 23.425_881_5,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8913",
        name: "Oslo",
        longitude: 10.43225,
        uom_code: "9110",
    },
    PrimeMeridianSpec {
        code: "8914",
        name: "Paris RGS",
        longitude: 2.201_395,
        uom_code: "9110",
    },
];

struct GeodeticDatumSpec {
    code: &'static str,
    name: &'static str,
    ellipsoid_code: &'static str,
    pm_code: &'static str,
    ensemble_accuracy: Option<f64>,
    deprecated: bool,
}

const GEODETIC_DATUMS: &[GeodeticDatumSpec] = &[
    GeodeticDatumSpec {
        code: "6035",
        name: "Unknown datum based upon the Authalic Sphere",
        ellipsoid_code: "7052",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: true,
    },
    GeodeticDatumSpec {
        code: "6047",
        name: "Not specified (based on GRS 1980 Authalic Sphere)",
        ellipsoid_code: "7048",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6055",
        name: "Popular Visualisation Datum",
        ellipsoid_code: "7059",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6125",
        name: "Samboja",
        ellipsoid_code: "7004",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6613",
        name: "Gunung Segara",
        ellipsoid_code: "7004",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6618",
        name: "South American Datum 1969",
        ellipsoid_code: "7050",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6167",
        name: "New Zealand Geodetic Datum 2000",
        ellipsoid_code: "7019",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6171",
        name: "Reseau Geodesique Francais 1993 v1",
        ellipsoid_code: "7019",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6230",
        name: "European Datum 1950",
        ellipsoid_code: "7022",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6258",
        name: "European Terrestrial Reference System 1989 ensemble",
        ellipsoid_code: "7019",
        pm_code: "8901",
        ensemble_accuracy: Some(0.1),
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6267",
        name: "North American Datum 1927",
        ellipsoid_code: "7008",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6269",
        name: "North American Datum 1983",
        ellipsoid_code: "7019",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6272",
        name: "New Zealand Geodetic Datum 1949",
        ellipsoid_code: "7022",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6275",
        name: "Nouvelle Triangulation Francaise",
        ellipsoid_code: "7011",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6277",
        name: "Ordnance Survey of Great Britain 1936",
        ellipsoid_code: "7001",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6283",
        name: "Geocentric Datum of Australia 1994",
        ellipsoid_code: "7019",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6284",
        name: "Pulkovo 1942",
        ellipsoid_code: "7024",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6289",
        name: "Amersfoort",
        ellipsoid_code: "7004",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6291",
        name: "South American Datum 1969",
        ellipsoid_code: "7036",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6301",
        name: "Tokyo",
        ellipsoid_code: "7004",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6314",
        name: "Deutsches Hauptdreiecksnetz",
        ellipsoid_code: "7004",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6322",
        name: "World Geodetic System 1972",
        ellipsoid_code: "7043",
        pm_code: "8901",
        ensemble_accuracy: None,
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6326",
        name: "World Geodetic System 1984 ensemble",
        ellipsoid_code: "7030",
        pm_code: "8901",
        ensemble_accuracy: Some(2.0),
        deprecated: false,
    },
    GeodeticDatumSpec {
        code: "6807",
        name: "Nouvelle Triangulation Francaise (Paris)",
        ellipsoid_code: "7011",
        pm_code: "8903",
        ensemble_accuracy: None,
        deprecated: false,
    },
];

struct VerticalDatumSpec {
    code: &'static str,
    name: &'static str,
}

const VERTICAL_DATUMS: &[VerticalDatumSpec] = &[
    VerticalDatumSpec {
        code: "1027",
        name: "EGM2008 geoid",
    },
    VerticalDatumSpec {
        code: "5100",
        name: "Mean Sea Level",
    },
    VerticalDatumSpec {
        code: "5101",
        name: "Ordnance Datum Newlyn",
    },
    VerticalDatumSpec {
        code: "5102",
        name: "National Geodetic Vertical Datum 1929",
    },
    VerticalDatumSpec {
        code: "5103",
        name: "North American Vertical Datum 1988",
    },
    VerticalDatumSpec {
        code: "5105",
        name: "EGM96 geoid",
    },
];

struct AxisSpec {
    name: &'static str,
    abbrev: &'static str,
    orientation: &'static str,
    uom_code: &'static str,
}

struct CsSpec {
    code: &'static str,
    cs_type: &'static str,
    axes: &'static [AxisSpec],
}

const AX_EASTING_M: AxisSpec = AxisSpec {
    name: "Easting",
    abbrev: "E",
    orientation: "east",
    uom_code: "9001",
};
const AX_NORTHING_M: AxisSpec = AxisSpec {
    name: "Northing",
    abbrev: "N",
    orientation: "north",
    uom_code: "9001",
};
const AX_EASTING_X_M: AxisSpec = AxisSpec {
    name: "Easting",
    abbrev: "X",
    orientation: "east",
    uom_code: "9001",
};
const AX_NORTHING_Y_M: AxisSpec = AxisSpec {
    name: "Northing",
    abbrev: "Y",
    orientation: "north",
    uom_code: "9001",
};
const AX_EASTING_X_USFT: AxisSpec = AxisSpec {
    name: "Easting",
    abbrev: "X",
    orientation: "east",
    uom_code: "9003",
};
const AX_NORTHING_Y_USFT: AxisSpec = AxisSpec {
    name: "Northing",
    abbrev: "Y",
    orientation: "north",
    uom_code: "9003",
};
const AX_LAT_DEG: AxisSpec = AxisSpec {
    name: "Geodetic latitude",
    abbrev: "Lat",
    orientation: "north",
    uom_code: "9122",
};
const AX_LON_DEG: AxisSpec = AxisSpec {
    name: "Geodetic longitude",
    abbrev: "Lon",
    orientation: "east",
    uom_code: "9122",
};
const AX_LAT_DMSH: AxisSpec = AxisSpec {
    name: "Geodetic latitude",
    abbrev: "Lat",
    orientation: "north",
    uom_code: "9108",
};
const AX_LON_DMSH: AxisSpec = AxisSpec {
    name: "Geodetic longitude",
    abbrev: "Long",
    orientation: "east",
    uom_code: "9108",
};
const AX_LAT_GRAD: AxisSpec = AxisSpec {
    name: "Geodetic latitude",
    abbrev: "Lat",
    orientation: "north",
    uom_code: "9105",
};
const AX_LON_GRAD: AxisSpec = AxisSpec {
    name: "Geodetic longitude",
    abbrev: "Lon",
    orientation: "east",
    uom_code: "9105",
};
const AX_ELL_H: AxisSpec = AxisSpec {
    name: "Ellipsoidal height",
    abbrev: "h",
    orientation: "up",
    uom_code: "9001",
};
const AX_GRAV_H_M: AxisSpec = AxisSpec {
    name: "Gravity-related height",
    abbrev: "H",
    orientation: "up",
    uom_code: "9001",
};
const AX_GRAV_H_USFT: AxisSpec = AxisSpec {
    name: "Gravity-related height",
    abbrev: "H",
    orientation: "up",
    uom_code: "9003",
};
const AX_DEPTH_M: AxisSpec = AxisSpec {
    name: "Depth",
    abbrev: "D",
    orientation: "down",
    uom_code: "9001",
};
const AX_GEOC_X: AxisSpec = AxisSpec {
    name: "Geocentric X",
    abbrev: "X",
    orientation: "geocentricX",
    uom_code: "9001",
};
const AX_GEOC_Y: AxisSpec = AxisSpec {
    name: "Geocentric Y",
    abbrev: "Y",
    orientation: "geocentricY",
    uom_code: "9001",
};
const AX_GEOC_Z: AxisSpec = AxisSpec {
    name: "Geocentric Z",
    abbrev: "Z",
    orientation: "geocentricZ",
    uom_code: "9001",
};
const AX_NSIDC_E: AxisSpec = AxisSpec {
    name: "Easting",
    abbrev: "X",
    orientation: "South along 45\u{b0}E",
    uom_code: "9001",
};
const AX_NSIDC_N: AxisSpec = AxisSpec {
    name: "Northing",
    abbrev: "Y",
    orientation: "South along 135\u{b0}E",
    uom_code: "9001",
};
const AX_ANT_E: AxisSpec = AxisSpec {
    name: "Easting",
    abbrev: "E",
    orientation: "North along 90\u{b0}E",
    uom_code: "9001",
};
const AX_ANT_N: AxisSpec = AxisSpec {
    name: "Northing",
    abbrev: "N",
    orientation: "North along 0\u{b0}E",
    uom_code: "9001",
};

const COORDINATE_SYSTEMS: &[CsSpec] = &[
    CsSpec {
        code: "4400",
        cs_type: "Cartesian",
        axes: &[AX_EASTING_M, AX_NORTHING_M],
    },
    CsSpec {
        code: "4468",
        cs_type: "Cartesian",
        axes: &[AX_NSIDC_E, AX_NSIDC_N],
    },
    CsSpec {
        code: "4490",
        cs_type: "Cartesian",
        axes: &[AX_ANT_E, AX_ANT_N],
    },
    CsSpec {
        code: "4497",
        cs_type: "Cartesian",
        axes: &[AX_EASTING_X_USFT, AX_NORTHING_Y_USFT],
    },
    CsSpec {
        code: "4499",
        cs_type: "Cartesian",
        axes: &[AX_EASTING_X_M, AX_NORTHING_Y_M],
    },
    CsSpec {
        code: "4500",
        cs_type: "Cartesian",
        axes: &[AX_NORTHING_M, AX_EASTING_M],
    },
    CsSpec {
        code: "6402",
        cs_type: "ellipsoidal",
        axes: &[AX_LAT_DMSH, AX_LON_DMSH],
    },
    CsSpec {
        code: "6403",
        cs_type: "ellipsoidal",
        axes: &[AX_LAT_GRAD, AX_LON_GRAD],
    },
    CsSpec {
        code: "6422",
        cs_type: "ellipsoidal",
        axes: &[AX_LAT_DEG, AX_LON_DEG],
    },
    CsSpec {
        code: "6423",
        cs_type: "ellipsoidal",
        axes: &[AX_LAT_DEG, AX_LON_DEG, AX_ELL_H],
    },
    CsSpec {
        code: "6424",
        cs_type: "ellipsoidal",
        axes: &[AX_LON_DEG, AX_LAT_DEG],
    },
    CsSpec {
        code: "6497",
        cs_type: "vertical",
        axes: &[AX_GRAV_H_USFT],
    },
    CsSpec {
        code: "6498",
        cs_type: "vertical",
        axes: &[AX_DEPTH_M],
    },
    CsSpec {
        code: "6499",
        cs_type: "vertical",
        axes: &[AX_GRAV_H_M],
    },
    CsSpec {
        code: "6500",
        cs_type: "Cartesian",
        axes: &[AX_GEOC_X, AX_GEOC_Y, AX_GEOC_Z],
    },
];

struct GeodeticCrsSpec {
    auth: &'static str,
    code: &'static str,
    name: &'static str,
    crs_type: &'static str,
    cs_code: &'static str,
    datum_code: &'static str,
    deprecated: bool,
}

const GEODETIC_CRSS: &[GeodeticCrsSpec] = &[
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4035",
        name: "Unknown datum based upon the Authalic Sphere",
        crs_type: "geographic 2D",
        cs_code: "6402",
        datum_code: "6035",
        deprecated: true,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4047",
        name: "Unspecified datum based upon the GRS 1980 Authalic Sphere",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6047",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4055",
        name: "Popular Visualisation CRS",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6055",
        deprecated: true,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4125",
        name: "Samboja",
        crs_type: "geographic 2D",
        cs_code: "6402",
        datum_code: "6125",
        deprecated: true,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4613",
        name: "Segara",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6613",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4618",
        name: "SAD69",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6618",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4167",
        name: "NZGD2000",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6167",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4171",
        name: "RGF93 v1",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6171",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4230",
        name: "ED50",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6230",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4258",
        name: "ETRS89",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6258",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4267",
        name: "NAD27",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6267",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4269",
        name: "NAD83",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6269",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4272",
        name: "NZGD49",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6272",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4275",
        name: "NTF",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6275",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4277",
        name: "OSGB36",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6277",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4283",
        name: "GDA94",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6283",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4284",
        name: "Pulkovo 1942",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6284",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4289",
        name: "Amersfoort",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6289",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4291",
        name: "SAD69",
        crs_type: "geographic 2D",
        cs_code: "6402",
        datum_code: "6291",
        deprecated: true,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4301",
        name: "Tokyo",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6301",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4314",
        name: "DHDN",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6314",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4322",
        name: "WGS 72",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6322",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4326",
        name: "WGS 84",
        crs_type: "geographic 2D",
        cs_code: "6422",
        datum_code: "6326",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4807",
        name: "NTF (Paris)",
        crs_type: "geographic 2D",
        cs_code: "6403",
        datum_code: "6807",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4978",
        name: "WGS 84",
        crs_type: "geocentric",
        cs_code: "6500",
        datum_code: "6326",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "EPSG",
        code: "4979",
        name: "WGS 84",
        crs_type: "geographic 3D",
        cs_code: "6423",
        datum_code: "6326",
        deprecated: false,
    },
    GeodeticCrsSpec {
        auth: "OGC",
        code: "CRS84",
        name: "WGS 84 (CRS84)",
        crs_type: "geographic 2D",
        cs_code: "6424",
        datum_code: "6326",
        deprecated: false,
    },
];

struct VerticalCrsSpec {
    code: &'static str,
    name: &'static str,
    cs_code: &'static str,
    datum_code: &'static str,
}

const VERTICAL_CRSS: &[VerticalCrsSpec] = &[
    VerticalCrsSpec {
        code: "3855",
        name: "EGM2008 height",
        cs_code: "6499",
        datum_code: "1027",
    },
    VerticalCrsSpec {
        code: "5701",
        name: "ODN height",
        cs_code: "6499",
        datum_code: "5101",
    },
    VerticalCrsSpec {
        code: "5702",
        name: "NGVD29 height (ftUS)",
        cs_code: "6497",
        datum_code: "5102",
    },
    VerticalCrsSpec {
        code: "5703",
        name: "NAVD88 height",
        cs_code: "6499",
        datum_code: "5103",
    },
    VerticalCrsSpec {
        code: "5714",
        name: "MSL height",
        cs_code: "6499",
        datum_code: "5100",
    },
    VerticalCrsSpec {
        code: "5715",
        name: "MSL depth",
        cs_code: "6498",
        datum_code: "5100",
    },
    VerticalCrsSpec {
        code: "5773",
        name: "EGM96 height",
        cs_code: "6499",
        datum_code: "5105",
    },
];

struct CompoundCrsSpec {
    code: &'static str,
    name: &'static str,
    horiz_code: &'static str,
    vert_code: &'static str,
}

const COMPOUND_CRSS: &[CompoundCrsSpec] = &[
    CompoundCrsSpec {
        code: "5498",
        name: "NAD83 + NAVD88 height",
        horiz_code: "4269",
        vert_code: "5703",
    },
    CompoundCrsSpec {
        code: "7405",
        name: "OSGB36 / British National Grid + ODN height",
        horiz_code: "27700",
        vert_code: "5701",
    },
];

#[derive(Clone, Copy)]
struct ParamSpec {
    code: &'static str,
    name: &'static str,
    value: f64,
    uom_code: &'static str,
}

struct ConversionSpec {
    code: &'static str,
    name: &'static str,
    method_code: &'static str,
    method_name: &'static str,
    params: &'static [ParamSpec],
}

struct ProjectedCrsSpec {
    auth: &'static str,
    code: &'static str,
    name: &'static str,
    cs_code: &'static str,
    geog_code: &'static str,
    conv_code: &'static str,
    deprecated: bool,
}

const P_LAT_NAT: &str = "Latitude of natural origin";
const P_LON_NAT: &str = "Longitude of natural origin";
const P_SCALE_NAT: &str = "Scale factor at natural origin";
const P_FE: &str = "False easting";
const P_FN: &str = "False northing";
const P_LAT_FO: &str = "Latitude of false origin";
const P_LON_FO: &str = "Longitude of false origin";
const P_SP1: &str = "Latitude of 1st standard parallel";
const P_SP2: &str = "Latitude of 2nd standard parallel";
const P_FE_FO: &str = "Easting at false origin";
const P_FN_FO: &str = "Northing at false origin";
const P_LAT_SP: &str = "Latitude of standard parallel";
const P_LON_ORIG: &str = "Longitude of origin";

const CONVERSIONS: &[ConversionSpec] = &[
    ConversionSpec {
        code: "3856",
        name: "Popular Visualisation Pseudo-Mercator",
        method_code: "1024",
        method_name: "Popular Visualisation Pseudo Mercator",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 0.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19847",
        name: "Popular Visualisation Mercator",
        method_code: "9841",
        method_name: "Mercator (1SP) (Spherical)",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8805",
                name: P_SCALE_NAT,
                value: 1.0,
                uom_code: "9201",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 0.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19916",
        name: "British National Grid",
        method_code: "9807",
        method_name: "Transverse Mercator",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 49.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: -2.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8805",
                name: P_SCALE_NAT,
                value: 0.999_601_271_7,
                uom_code: "9201",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 400_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: -100_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19914",
        name: "RD New",
        method_code: "9809",
        method_name: "Oblique Stereographic",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 52.092_217_8,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: 5.23155,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8805",
                name: P_SCALE_NAT,
                value: 0.999_907_9,
                uom_code: "9201",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 155_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 463_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19992",
        name: "Antarctic Polar Stereographic",
        method_code: "9829",
        method_name: "Polar Stereographic (variant B)",
        params: &[
            ParamSpec {
                code: "8832",
                name: P_LAT_SP,
                value: -71.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8833",
                name: P_LON_ORIG,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 0.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19865",
        name: "US NSIDC Sea Ice polar stereographic north",
        method_code: "9829",
        method_name: "Polar Stereographic (variant B)",
        params: &[
            ParamSpec {
                code: "8832",
                name: P_LAT_SP,
                value: 70.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8833",
                name: P_LON_ORIG,
                value: -45.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 0.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "19941",
        name: "Brazil Polyconic",
        method_code: "9818",
        method_name: "American Polyconic",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 0.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: -54.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 5_000_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 10_000_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "18085",
        name: "Lambert-93",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 46.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: 3.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 49.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 44.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 700_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 6_600_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "5068",
        name: "Conus Albers",
        method_code: "9822",
        method_name: "Albers Equal Area",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 23.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -96.0,
                uom_code: "9102",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 29.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 45.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 0.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "15309",
        name: "SPCS83 California zone 3 (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 36.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -120.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 38.26,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 37.04,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 6_561_666.667,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 1_640_416.667,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15311",
        name: "SPCS83 California zone 5 (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 33.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -118.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 35.28,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 34.02,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 6_561_666.667,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 1_640_416.667,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15312",
        name: "SPCS83 California zone 6 (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 32.1,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -116.15,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 33.53,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 32.47,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 6_561_666.667,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 1_640_416.667,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15330",
        name: "SPCS83 Maryland (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 37.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -77.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 39.27,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 38.18,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 1_312_333.333,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15342",
        name: "SPCS83 New York Long Island (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 40.1,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -74.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 41.02,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 40.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 984_250.0,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15358",
        name: "SPCS83 Texas Central (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 29.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -100.2,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 31.53,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 30.07,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 2_296_583.333,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 9_842_500.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "15366",
        name: "SPCS83 Washington North (US survey foot)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 47.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -120.5,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 48.44,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 47.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 1_640_416.667,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "10433",
        name: "SPCS83 California zone 3 (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 36.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -120.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 38.26,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 37.04,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 2_000_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 500_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "10435",
        name: "SPCS83 California zone 5 (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 33.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -118.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 35.28,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 34.02,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 2_000_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 500_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "10436",
        name: "SPCS83 California zone 6 (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 32.1,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -116.15,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 33.53,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 32.47,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 2_000_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 500_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "10531",
        name: "SPCS83 Colorado North (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 39.2,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -105.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 40.47,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 39.43,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 914_401.828_9,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 304_800.609_6,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "11231",
        name: "SPCS83 Illinois East (meter)",
        method_code: "9807",
        method_name: "Transverse Mercator",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 36.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: -88.2,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8805",
                name: P_SCALE_NAT,
                value: 0.999_975,
                uom_code: "9201",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 300_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "11532",
        name: "SPCS83 Kansas South (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 36.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -98.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 38.34,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 37.16,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 400_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 400_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "12031",
        name: "SPCS83 Massachusetts Mainland zone (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 41.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -71.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 42.41,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 41.43,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 200_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 750_000.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "13134",
        name: "SPCS83 New York Long Island (meter)",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 40.1,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -74.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 41.02,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 40.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 300_000.0,
                uom_code: "9001",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9001",
            },
        ],
    },
    ConversionSpec {
        code: "10403",
        name: "SPCS27 California zone III",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 36.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -120.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 38.26,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 37.04,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 2_000_000.0,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "11201",
        name: "SPCS27 Illinois East",
        method_code: "9807",
        method_name: "Transverse Mercator",
        params: &[
            ParamSpec {
                code: "8801",
                name: P_LAT_NAT,
                value: 36.4,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8802",
                name: P_LON_NAT,
                value: -88.2,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8805",
                name: P_SCALE_NAT,
                value: 0.999_975,
                uom_code: "9201",
            },
            ParamSpec {
                code: "8806",
                name: P_FE,
                value: 500_000.0,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8807",
                name: P_FN,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
    ConversionSpec {
        code: "12001",
        name: "SPCS27 Massachusetts Mainland",
        method_code: "9802",
        method_name: "Lambert Conic Conformal (2SP)",
        params: &[
            ParamSpec {
                code: "8821",
                name: P_LAT_FO,
                value: 41.0,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8822",
                name: P_LON_FO,
                value: -71.3,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8823",
                name: P_SP1,
                value: 41.43,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8824",
                name: P_SP2,
                value: 42.41,
                uom_code: "9110",
            },
            ParamSpec {
                code: "8826",
                name: P_FE_FO,
                value: 600_000.0,
                uom_code: "9003",
            },
            ParamSpec {
                code: "8827",
                name: P_FN_FO,
                value: 0.0,
                uom_code: "9003",
            },
        ],
    },
];

const PROJECTED_CRSS: &[ProjectedCrsSpec] = &[
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2154",
        name: "RGF93 v1 / Lambert-93",
        cs_code: "4499",
        geog_code: "4171",
        conv_code: "18085",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2227",
        name: "NAD83 / California zone 3 (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15309",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2229",
        name: "NAD83 / California zone 5 (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15311",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2230",
        name: "NAD83 / California zone 6 (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15312",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2248",
        name: "NAD83 / Maryland (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15330",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2263",
        name: "NAD83 / New York Long Island (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15342",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2277",
        name: "NAD83 / Texas Central (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15358",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "2285",
        name: "NAD83 / Washington North (ftUS)",
        cs_code: "4497",
        geog_code: "4269",
        conv_code: "15366",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "3031",
        name: "WGS 84 / Antarctic Polar Stereographic",
        cs_code: "4490",
        geog_code: "4326",
        conv_code: "19992",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "3413",
        name: "WGS 84 / NSIDC Sea Ice Polar Stereographic North",
        cs_code: "4468",
        geog_code: "4326",
        conv_code: "19865",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "3785",
        name: "Popular Visualisation CRS / Mercator",
        cs_code: "4499",
        geog_code: "4055",
        conv_code: "19847",
        deprecated: true,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "3857",
        name: "WGS 84 / Pseudo-Mercator",
        cs_code: "4499",
        geog_code: "4326",
        conv_code: "3856",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "5070",
        name: "NAD83 / Conus Albers",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "5068",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26743",
        name: "NAD27 / California zone III",
        cs_code: "4497",
        geog_code: "4267",
        conv_code: "10403",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26771",
        name: "NAD27 / Illinois East",
        cs_code: "4497",
        geog_code: "4267",
        conv_code: "11201",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26786",
        name: "NAD27 / Massachusetts Mainland",
        cs_code: "4497",
        geog_code: "4267",
        conv_code: "12001",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26943",
        name: "NAD83 / California zone 3",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "10433",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26945",
        name: "NAD83 / California zone 5",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "10435",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26946",
        name: "NAD83 / California zone 6",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "10436",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26953",
        name: "NAD83 / Colorado North",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "10531",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26971",
        name: "NAD83 / Illinois East",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "11231",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26978",
        name: "NAD83 / Kansas South",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "11532",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "26986",
        name: "NAD83 / Massachusetts Mainland",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "12031",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "27700",
        name: "OSGB36 / British National Grid",
        cs_code: "4400",
        geog_code: "4277",
        conv_code: "19916",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "28992",
        name: "Amersfoort / RD New",
        cs_code: "4499",
        geog_code: "4289",
        conv_code: "19914",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "29100",
        name: "SAD69 / Brazil Polyconic",
        cs_code: "4499",
        geog_code: "4291",
        conv_code: "19941",
        deprecated: true,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "29101",
        name: "SAD69 / Brazil Polyconic",
        cs_code: "4499",
        geog_code: "4618",
        conv_code: "19941",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "32118",
        name: "NAD83 / New York Long Island",
        cs_code: "4499",
        geog_code: "4269",
        conv_code: "13134",
        deprecated: false,
    },
    ProjectedCrsSpec {
        auth: "EPSG",
        code: "900913",
        name: "Google Maps Global Mercator",
        cs_code: "4499",
        geog_code: "4326",
        conv_code: "3856",
        deprecated: true,
    },
    ProjectedCrsSpec {
        auth: "ESRI",
        code: "102100",
        name: "WGS_1984_Web_Mercator_Auxiliary_Sphere",
        cs_code: "4499",
        geog_code: "4326",
        conv_code: "3856",
        deprecated: true,
    },
];

struct HelmertSpec {
    code: &'static str,
    name: &'static str,
    method_code: &'static str,
    method_name: &'static str,
    src_code: &'static str,
    dst_code: &'static str,
    accuracy: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    rot: Option<[f64; 3]>,
    scale_ppm: Option<f64>,
}

const HELMERT_WGS84: &[HelmertSpec] = &[
    HelmertSpec {
        code: "1149",
        name: "ETRS89 to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4258",
        dst_code: "4326",
        accuracy: 1.0,
        tx: 0.0,
        ty: 0.0,
        tz: 0.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1591",
        name: "RGF93 v1 to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4171",
        dst_code: "4326",
        accuracy: 0.1,
        tx: 0.0,
        ty: 0.0,
        tz: 0.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1188",
        name: "NAD83 to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4269",
        dst_code: "4326",
        accuracy: 4.0,
        tx: 0.0,
        ty: 0.0,
        tz: 0.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1173",
        name: "NAD27 to WGS 84 (4)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4267",
        dst_code: "4326",
        accuracy: 10.0,
        tx: -8.0,
        ty: 160.0,
        tz: 176.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1314",
        name: "OSGB36 to WGS 84 (6)",
        method_code: "9606",
        method_name: "Position Vector transformation (geog2D domain)",
        src_code: "4277",
        dst_code: "4326",
        accuracy: 2.0,
        tx: 446.448,
        ty: -125.157,
        tz: 542.06,
        rot: Some([0.15, 0.247, 0.842]),
        scale_ppm: Some(-20.489),
    },
    HelmertSpec {
        code: "4833",
        name: "Amersfoort to WGS 84 (4)",
        method_code: "9607",
        method_name: "Coordinate Frame rotation (geog2D domain)",
        src_code: "4289",
        dst_code: "4326",
        accuracy: 1.0,
        tx: 565.4171,
        ty: 50.3319,
        tz: 465.5524,
        rot: Some([
            0.398_957_388_243_134,
            -0.343_987_817_378_283,
            1.877_401_639_980_45,
        ]),
        scale_ppm: Some(4.0725),
    },
    HelmertSpec {
        code: "1133",
        name: "ED50 to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4230",
        dst_code: "4326",
        accuracy: 10.0,
        tx: -87.0,
        ty: -98.0,
        tz: -121.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1237",
        name: "WGS 72 to WGS 84 (1)",
        method_code: "9606",
        method_name: "Position Vector transformation (geog2D domain)",
        src_code: "4322",
        dst_code: "4326",
        accuracy: 2.0,
        tx: 0.0,
        ty: 0.0,
        tz: 4.5,
        rot: Some([0.0, 0.0, 0.554]),
        scale_ppm: Some(0.2263),
    },
    HelmertSpec {
        code: "8094",
        name: "NTF (Paris) to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4807",
        dst_code: "4326",
        accuracy: 2.0,
        tx: -168.0,
        ty: -60.0,
        tz: 320.0,
        rot: None,
        scale_ppm: None,
    },
    HelmertSpec {
        code: "1193",
        name: "NTF to WGS 84 (1)",
        method_code: "9603",
        method_name: "Geocentric translations (geog2D domain)",
        src_code: "4275",
        dst_code: "4326",
        accuracy: 2.0,
        tx: -168.0,
        ty: -60.0,
        tz: 320.0,
        rot: None,
        scale_ppm: None,
    },
];

/// Look up a built-in fallback ellipsoid by authority and code.
#[must_use]
pub fn lookup_ellipsoid(auth_name: &str, code: &str) -> Option<DbEllipsoid> {
    let e = ELLIPSOIDS
        .iter()
        .find(|e| e.auth.eq_ignore_ascii_case(auth_name) && e.code == code)?;
    Some(DbEllipsoid {
        auth_name: e.auth.to_owned(),
        code: e.code.to_owned(),
        name: e.name.to_owned(),
        celestial_body: "Earth".to_owned(),
        semi_major_axis: e.a,
        uom_auth_name: "EPSG".to_owned(),
        uom_code: e.uom_code.to_owned(),
        inv_flattening: e.inv_f,
        semi_minor_axis: e.b,
        deprecated: false,
    })
}

/// Look up a built-in fallback prime meridian by authority and code.
#[must_use]
pub fn lookup_prime_meridian(auth_name: &str, code: &str) -> Option<DbPrimeMeridian> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let pm = PRIME_MERIDIANS.iter().find(|p| p.code == code)?;
    Some(DbPrimeMeridian {
        auth_name: "EPSG".to_owned(),
        code: pm.code.to_owned(),
        name: pm.name.to_owned(),
        longitude: pm.longitude,
        uom_auth_name: "EPSG".to_owned(),
        uom_code: pm.uom_code.to_owned(),
        deprecated: false,
    })
}

/// Look up a built-in fallback geodetic datum by authority and code.
#[must_use]
pub fn lookup_geodetic_datum(auth_name: &str, code: &str) -> Option<DbGeodeticDatum> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let d = GEODETIC_DATUMS.iter().find(|d| d.code == code)?;
    Some(DbGeodeticDatum {
        auth_name: "EPSG".to_owned(),
        code: d.code.to_owned(),
        name: d.name.to_owned(),
        ellipsoid_auth_name: "EPSG".to_owned(),
        ellipsoid_code: d.ellipsoid_code.to_owned(),
        prime_meridian_auth_name: "EPSG".to_owned(),
        prime_meridian_code: d.pm_code.to_owned(),
        ensemble_accuracy: d.ensemble_accuracy,
        deprecated: d.deprecated,
    })
}

/// Look up a built-in fallback vertical datum by authority and code.
#[must_use]
pub fn lookup_vertical_datum(auth_name: &str, code: &str) -> Option<DbVerticalDatum> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let d = VERTICAL_DATUMS.iter().find(|d| d.code == code)?;
    Some(DbVerticalDatum {
        auth_name: "EPSG".to_owned(),
        code: d.code.to_owned(),
        name: d.name.to_owned(),
        ensemble_accuracy: None,
        deprecated: false,
    })
}

/// Look up a built-in fallback coordinate system by authority and code.
#[must_use]
pub fn lookup_coordinate_system(auth_name: &str, code: &str) -> Option<DbCoordinateSystem> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let cs = COORDINATE_SYSTEMS.iter().find(|c| c.code == code)?;
    let axes = cs
        .axes
        .iter()
        .enumerate()
        .map(|(i, ax)| DbAxis {
            name: ax.name.to_owned(),
            abbrev: ax.abbrev.to_owned(),
            orientation: ax.orientation.to_owned(),
            order: u8::try_from(i + 1).unwrap_or(1),
            uom_auth_name: Some("EPSG".to_owned()),
            uom_code: Some(ax.uom_code.to_owned()),
        })
        .collect::<Vec<_>>();
    Some(DbCoordinateSystem {
        auth_name: "EPSG".to_owned(),
        code: cs.code.to_owned(),
        cs_type: cs.cs_type.to_owned(),
        dimension: u8::try_from(axes.len()).unwrap_or(2),
        axes,
    })
}

/// Look up a built-in fallback geodetic CRS (`geographic 2D/3D` or `geocentric`).
#[must_use]
pub fn lookup_geodetic_crs(auth_name: &str, code: &str) -> Option<DbGeodeticCrs> {
    let g = GEODETIC_CRSS
        .iter()
        .find(|g| g.auth.eq_ignore_ascii_case(auth_name) && g.code == code)?;
    Some(DbGeodeticCrs {
        auth_name: g.auth.to_owned(),
        code: g.code.to_owned(),
        name: g.name.to_owned(),
        crs_type: g.crs_type.to_owned(),
        cs_auth_name: Some("EPSG".to_owned()),
        cs_code: Some(g.cs_code.to_owned()),
        datum_auth_name: Some("EPSG".to_owned()),
        datum_code: Some(g.datum_code.to_owned()),
        text_definition: None,
        deprecated: g.deprecated,
    })
}

/// Look up a built-in fallback vertical CRS.
#[must_use]
pub fn lookup_vertical_crs(auth_name: &str, code: &str) -> Option<DbVerticalCrs> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let v = VERTICAL_CRSS.iter().find(|v| v.code == code)?;
    Some(DbVerticalCrs {
        auth_name: "EPSG".to_owned(),
        code: v.code.to_owned(),
        name: v.name.to_owned(),
        cs_auth_name: "EPSG".to_owned(),
        cs_code: v.cs_code.to_owned(),
        datum_auth_name: "EPSG".to_owned(),
        datum_code: v.datum_code.to_owned(),
        deprecated: false,
    })
}

/// Look up a built-in fallback compound CRS.
#[must_use]
pub fn lookup_compound_crs(auth_name: &str, code: &str) -> Option<DbCompoundCrs> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    let c = COMPOUND_CRSS.iter().find(|c| c.code == code)?;
    Some(DbCompoundCrs {
        auth_name: "EPSG".to_owned(),
        code: c.code.to_owned(),
        name: c.name.to_owned(),
        horiz_crs_auth_name: "EPSG".to_owned(),
        horiz_crs_code: c.horiz_code.to_owned(),
        vertical_crs_auth_name: "EPSG".to_owned(),
        vertical_crs_code: c.vert_code.to_owned(),
        deprecated: false,
    })
}

fn decode_utm_pcs(code_num: u32) -> Option<(&'static str, &'static str, u32, bool)> {
    match code_num {
        32601..=32660 => Some(("WGS 84", "4326", code_num - 32600, true)),
        32701..=32760 => Some(("WGS 84", "4326", code_num - 32700, false)),
        32201..=32260 => Some(("WGS 72", "4322", code_num - 32200, true)),
        32301..=32360 => Some(("WGS 72", "4322", code_num - 32300, false)),
        26901..=26923 => Some(("NAD83", "4269", code_num - 26900, true)),
        26703..=26722 => Some(("NAD27", "4267", code_num - 26700, true)),
        23028..=23038 => Some(("ED50", "4230", code_num - 23000, true)),
        _ => None,
    }
}

fn utm_conversion_record(zone: u32, north: bool) -> DbConversion {
    let hemi = if north { 'N' } else { 'S' };
    let conv_code = if north { 16000 + zone } else { 16100 + zone };
    let lon_0 = -183.0 + 6.0 * f64::from(zone);
    let false_northing = if north { 0.0 } else { 10_000_000.0 };
    DbConversion {
        auth_name: "EPSG".to_owned(),
        code: conv_code.to_string(),
        name: format!("UTM zone {zone}{hemi}"),
        method_auth_name: "EPSG".to_owned(),
        method_code: "9807".to_owned(),
        method_name: "Transverse Mercator".to_owned(),
        params: vec![
            DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: "8801".to_owned(),
                name: P_LAT_NAT.to_owned(),
                value: 0.0,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: "9102".to_owned(),
            },
            DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: "8802".to_owned(),
                name: P_LON_NAT.to_owned(),
                value: lon_0,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: "9102".to_owned(),
            },
            DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: "8805".to_owned(),
                name: P_SCALE_NAT.to_owned(),
                value: 0.9996,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: "9201".to_owned(),
            },
            DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: "8806".to_owned(),
                name: P_FE.to_owned(),
                value: 500_000.0,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: "9001".to_owned(),
            },
            DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: "8807".to_owned(),
                name: P_FN.to_owned(),
                value: false_northing,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: "9001".to_owned(),
            },
        ],
        deprecated: false,
    }
}

/// Look up a built-in fallback conversion (including algorithmic UTM `16001..=16160`).
#[must_use]
pub fn lookup_conversion(auth_name: &str, code: &str) -> Option<DbConversion> {
    if !auth_name.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    if let Ok(num) = code.parse::<u32>() {
        if (16001..=16060).contains(&num) {
            return Some(utm_conversion_record(num - 16000, true));
        }
        if (16101..=16160).contains(&num) {
            return Some(utm_conversion_record(num - 16100, false));
        }
    }
    let c = CONVERSIONS.iter().find(|c| c.code == code)?;
    Some(DbConversion {
        auth_name: "EPSG".to_owned(),
        code: c.code.to_owned(),
        name: c.name.to_owned(),
        method_auth_name: "EPSG".to_owned(),
        method_code: c.method_code.to_owned(),
        method_name: c.method_name.to_owned(),
        params: c
            .params
            .iter()
            .map(|p| DbConversionParam {
                auth_name: "EPSG".to_owned(),
                code: p.code.to_owned(),
                name: p.name.to_owned(),
                value: p.value,
                uom_auth_name: "EPSG".to_owned(),
                uom_code: p.uom_code.to_owned(),
            })
            .collect(),
        deprecated: false,
    })
}

/// Look up a built-in fallback projected CRS (including algorithmic UTM zones).
#[must_use]
pub fn lookup_projected_crs(auth_name: &str, code: &str) -> Option<DbProjectedCrs> {
    if let Some(p) = PROJECTED_CRSS
        .iter()
        .find(|p| p.auth.eq_ignore_ascii_case(auth_name) && p.code == code)
    {
        return Some(DbProjectedCrs {
            auth_name: p.auth.to_owned(),
            code: p.code.to_owned(),
            name: p.name.to_owned(),
            cs_auth_name: Some("EPSG".to_owned()),
            cs_code: Some(p.cs_code.to_owned()),
            geodetic_crs_auth_name: "EPSG".to_owned(),
            geodetic_crs_code: p.geog_code.to_owned(),
            conversion_auth_name: Some("EPSG".to_owned()),
            conversion_code: Some(p.conv_code.to_owned()),
            text_definition: None,
            deprecated: p.deprecated,
        });
    }
    if auth_name.eq_ignore_ascii_case("EPSG")
        && let Ok(num) = code.parse::<u32>()
        && let Some((datum_label, geog_code, zone, north)) = decode_utm_pcs(num)
    {
        let hemi = if north { 'N' } else { 'S' };
        let conv_code = if north { 16000 + zone } else { 16100 + zone };
        return Some(DbProjectedCrs {
            auth_name: "EPSG".to_owned(),
            code: code.to_owned(),
            name: format!("{datum_label} / UTM zone {zone}{hemi}"),
            cs_auth_name: Some("EPSG".to_owned()),
            cs_code: Some("4400".to_owned()),
            geodetic_crs_auth_name: "EPSG".to_owned(),
            geodetic_crs_code: geog_code.to_owned(),
            conversion_auth_name: Some("EPSG".to_owned()),
            conversion_code: Some(conv_code.to_string()),
            text_definition: None,
            deprecated: false,
        });
    }
    None
}

/// Look up built-in Helmert transformations between `(src_auth, src_code)` and `(dst_auth, dst_code)`.
#[must_use]
pub fn lookup_helmert_transformations(
    src_auth: &str,
    src_code: &str,
    dst_auth: &str,
    dst_code: &str,
) -> Vec<DbHelmertTransformation> {
    if !src_auth.eq_ignore_ascii_case("EPSG") || !dst_auth.eq_ignore_ascii_case("EPSG") {
        return Vec::new();
    }
    HELMERT_WGS84
        .iter()
        .filter(|h| h.src_code == src_code && h.dst_code == dst_code)
        .map(|h| DbHelmertTransformation {
            auth_name: "EPSG".to_owned(),
            code: h.code.to_owned(),
            name: h.name.to_owned(),
            method_auth_name: "EPSG".to_owned(),
            method_code: h.method_code.to_owned(),
            method_name: h.method_name.to_owned(),
            source_crs_auth_name: "EPSG".to_owned(),
            source_crs_code: h.src_code.to_owned(),
            target_crs_auth_name: "EPSG".to_owned(),
            target_crs_code: h.dst_code.to_owned(),
            accuracy: Some(h.accuracy),
            tx: h.tx,
            ty: h.ty,
            tz: h.tz,
            translation_uom_auth_name: "EPSG".to_owned(),
            translation_uom_code: "9001".to_owned(),
            rx: h.rot.map(|r| r[0]),
            ry: h.rot.map(|r| r[1]),
            rz: h.rot.map(|r| r[2]),
            rotation_uom_auth_name: h.rot.map(|_| "EPSG".to_owned()),
            rotation_uom_code: h.rot.map(|_| "9104".to_owned()),
            scale_difference: h.scale_ppm,
            scale_difference_uom_auth_name: h.scale_ppm.map(|_| "EPSG".to_owned()),
            scale_difference_uom_code: h.scale_ppm.map(|_| "9202".to_owned()),
            px: None,
            py: None,
            pz: None,
            pivot_uom_auth_name: None,
            pivot_uom_code: None,
            deprecated: false,
        })
        .collect()
}

/// Look up a built-in deprecation replacement record.
#[must_use]
pub fn lookup_deprecation(auth_name: &str, code: &str) -> Option<DbDeprecation> {
    if auth_name.eq_ignore_ascii_case("EPSG") {
        let (table, repl_code) = match code {
            "4035" => ("geodetic_crs", "4047"),
            "4125" => ("geodetic_crs", "4613"),
            "3785" | "900913" => ("projected_crs", "3857"),
            "29100" => ("projected_crs", "29101"),
            _ => return None,
        };
        return Some(DbDeprecation {
            table_name: table.to_owned(),
            deprecated_auth_name: "EPSG".to_owned(),
            deprecated_code: code.to_owned(),
            replacement_auth_name: "EPSG".to_owned(),
            replacement_code: repl_code.to_owned(),
        });
    }
    if auth_name.eq_ignore_ascii_case("ESRI") && code == "102100" {
        return Some(DbDeprecation {
            table_name: "projected_crs".to_owned(),
            deprecated_auth_name: "ESRI".to_owned(),
            deprecated_code: "102100".to_owned(),
            replacement_auth_name: "EPSG".to_owned(),
            replacement_code: "3857".to_owned(),
        });
    }
    None
}

/// Look up built-in alias entries matching an alternative name or code.
#[must_use]
pub fn resolve_builtin_alias_name(name: &str) -> Option<DbAlias> {
    let n = name.trim();
    if n.eq_ignore_ascii_case("WGS84") || n.eq_ignore_ascii_case("GCS_WGS_1984") {
        return Some(DbAlias {
            table_name: "geodetic_crs".to_owned(),
            auth_name: "EPSG".to_owned(),
            code: "4326".to_owned(),
            alt_name: n.to_owned(),
            source: "PROJ".to_owned(),
        });
    }
    if n.eq_ignore_ascii_case("Web Mercator")
        || n.eq_ignore_ascii_case("WGS_1984_Web_Mercator_Auxiliary_Sphere")
        || n.eq_ignore_ascii_case("WGS 84 / Popular Visualisation Pseudo-Mercator")
    {
        return Some(DbAlias {
            table_name: "projected_crs".to_owned(),
            auth_name: "EPSG".to_owned(),
            code: "3857".to_owned(),
            alt_name: n.to_owned(),
            source: "EPSG".to_owned(),
        });
    }
    None
}
