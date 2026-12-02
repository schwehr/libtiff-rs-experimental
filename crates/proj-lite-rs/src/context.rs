// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! PROJ 9.x-aligned context, object inspection, CRS-to-CRS coordinate pipelines,
//! and strongly-typed `libgeotiff` `S2-T09` normalization metadata lookup helpers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::helmert::{
    AxisOrder, HelmertConvention, HelmertParams, LinearUnit, PrimeMeridian, geocentric_to_geodetic,
    geodetic_to_geocentric,
};
use crate::projections::{
    AlbersEqualArea, AzimuthalEquidistant, CassiniSoldner, CylindricalEqualArea, Equirectangular,
    Laborde, LambertAzimuthalEqualArea, LambertConformalConic, Mercator, NewZealandMapGrid,
    ObliqueMercator, ObliqueStereographic, Orthographic, PolarStereographic, Polyconic, Projection,
    ProjectionSpec, TransverseMercator, TransverseMercatorSouthOrientated, WebMercator,
};
use crate::{
    ARCSEC_TO_RAD, DEG_TO_RAD, Ellipsoid, Proj4Def, ProjError, RAD_TO_DEG, WktCrs, check_finite_3d,
    validate_lat_rad,
};

use crate::ProjLiteError;
use crate::proj_db::{
    DbCompoundCrs, DbConversion, DbCoordinateSystem, DbEllipsoid, DbExtent, DbGeodeticCrs,
    DbGeodeticDatum, DbHelmertTransformation, DbPrimeMeridian, DbProjectedCrs, DbVerticalCrs,
    DbVerticalDatum, ProjDb,
};
use crate::registry;
use crate::uom::{
    UnitCategory, UomInfo, angle_to_deg, effective_axis_conv_factor, is_sexagesimal_uom,
    lookup_builtin_uom, sexagesimal_dms_to_deg,
};

const DEFAULT_PROJ_DATA_DIR: &str = "/usr/share/proj";

/// PROJ 9.x database object category selector (`PJ_CATEGORY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PjCategory {
    /// Ellipsoid (`PJ_CATEGORY_ELLIPSOID`).
    Ellipsoid,
    /// Prime meridian (`PJ_CATEGORY_PRIME_MERIDIAN`).
    PrimeMeridian,
    /// Geodetic datum (`PJ_CATEGORY_DATUM` / reference frame).
    GeodeticReferenceFrame,
    /// Vertical datum (`PJ_CATEGORY_DATUM`).
    VerticalReferenceFrame,
    /// Datum ensemble (`PJ_CATEGORY_DATUM_ENSEMBLE`).
    DatumEnsemble,
    /// Coordinate reference system (`PJ_CATEGORY_CRS`).
    Crs,
    /// Coordinate operation (`PJ_CATEGORY_COORDINATE_OPERATION`).
    CoordinateOperation,
}

/// PROJ 9.x object type discriminator (`PJ_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PjType {
    /// Unknown or unclassified object.
    Unknown,
    /// Ellipsoid.
    Ellipsoid,
    /// Prime meridian.
    PrimeMeridian,
    /// Geodetic reference frame (datum).
    GeodeticReferenceFrame,
    /// Dynamic geodetic reference frame.
    DynamicGeodeticReferenceFrame,
    /// Vertical reference frame (datum).
    VerticalReferenceFrame,
    /// Datum ensemble.
    DatumEnsemble,
    /// Compound CRS (`horizontal + vertical`).
    CompoundCrs,
    /// 2D geographic CRS.
    Geographic2dCrs,
    /// 3D geographic CRS.
    Geographic3dCrs,
    /// 3D geocentric Cartesian CRS.
    GeocentricCrs,
    /// Projected 2D CRS.
    ProjectedCrs,
    /// Vertical 1D CRS.
    VerticalCrs,
    /// Cartographic conversion.
    Conversion,
    /// Datum transformation / pipeline.
    Transformation,
}

/// PROJ coordinate system type (`PJ_COORDINATE_SYSTEM_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PjCoordinateSystemType {
    /// Unknown coordinate system type.
    Unknown,
    /// Cartesian 2D/3D coordinate system.
    Cartesian,
    /// Ellipsoidal 2D/3D coordinate system.
    Ellipsoidal,
    /// Vertical 1D coordinate system.
    Vertical,
    /// Spherical coordinate system.
    Spherical,
    /// Ordinal coordinate system.
    Ordinal,
}

/// Transformation direction (`PJ_DIRECTION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PjDirection {
    /// Forward transformation (`PJ_FWD = 1`).
    Fwd = 1,
    /// Identity pass-through (`PJ_IDENT = 0`).
    Ident = 0,
    /// Inverse transformation (`PJ_INV = -1`).
    Inv = -1,
}

/// Geographic area of interest filter in degrees (`PJ_AREA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjArea {
    /// Western bounding longitude in degrees.
    pub west_lon_deg: f64,
    /// Southern bounding latitude in degrees.
    pub south_lat_deg: f64,
    /// Eastern bounding longitude in degrees.
    pub east_lon_deg: f64,
    /// Northern bounding latitude in degrees.
    pub north_lat_deg: f64,
}

impl ProjArea {
    /// Construct a geographic bounding box in degrees.
    #[must_use]
    pub const fn new(
        west_lon_deg: f64,
        south_lat_deg: f64,
        east_lon_deg: f64,
        north_lat_deg: f64,
    ) -> Self {
        Self {
            west_lon_deg,
            south_lat_deg,
            east_lon_deg,
            north_lat_deg,
        }
    }
}

/// Information returned by `proj_uom_get_info_from_database`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjUnitInfo {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// Unit name.
    pub name: String,
    /// Factor converting one unit to SI (`m`, `rad`, `1`, `s`).
    pub conv_factor: f64,
    /// PROJ category string (`"linear"`, `"angular"`, `"scale"`, `"time"`).
    pub category: String,
}

/// Ellipsoid geometry returned by `proj_ellipsoid_get_parameters`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjEllipsoidInfo {
    /// Semi-major axis in meters.
    pub semi_major_metre: f64,
    /// Semi-minor axis in meters.
    pub semi_minor_metre: f64,
    /// `true` if `semi_minor_metre` was computed from inverse flattening or spherical `a == b`.
    pub is_semi_minor_computed: bool,
    /// Inverse flattening (`0.0` for spheres).
    pub inv_flattening: f64,
}

/// Prime meridian geometry returned by `proj_prime_meridian_get_parameters`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjPrimeMeridianInfo {
    /// Longitude relative to Greenwich in the reported unit.
    pub longitude: f64,
    /// Conversion factor of the unit to radians.
    pub unit_conv_factor: f64,
    /// Unit name (sexagesimal values are converted to `"degree"`).
    pub unit_name: String,
}

/// Axis metadata returned by `proj_cs_get_axis_info`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjAxisInfo {
    /// Axis name.
    pub name: String,
    /// Axis abbreviation.
    pub abbreviation: String,
    /// Axis direction / orientation.
    pub direction: String,
    /// Conversion factor from axis unit to SI base unit (`m` or `rad`).
    pub unit_conv_factor: f64,
    /// Axis unit name.
    pub unit_name: String,
    /// Axis unit authority name.
    pub unit_auth_name: String,
    /// Axis unit code.
    pub unit_code: String,
}

/// Resolved coordinate system object.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjCoordinateSystem {
    /// Authority name.
    pub auth_name: String,
    /// Authority code.
    pub code: String,
    /// PROJ coordinate system type.
    pub cs_type: PjCoordinateSystemType,
    /// Axis descriptors in coordinate-tuple order.
    pub axes: Vec<ProjAxisInfo>,
}

/// Method metadata returned by `proj_coordoperation_get_method_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjMethodInfo {
    /// Method name.
    pub method_name: String,
    /// Method authority name.
    pub method_auth_name: String,
    /// Method code.
    pub method_code: String,
}

/// Parameter metadata returned by `proj_coordoperation_get_param`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjParamInfo {
    /// Parameter name.
    pub name: String,
    /// Parameter authority name.
    pub auth_name: String,
    /// Parameter code.
    pub code: String,
    /// Parameter value converted to decimal degrees (if sexagesimal) or raw numeric value.
    pub value: f64,
    /// String parameter value (empty for numeric parameters).
    pub value_string: String,
    /// Conversion factor to SI base unit (`m`, `rad`, `1`).
    pub unit_conv_factor: f64,
    /// Unit name.
    pub unit_name: String,
    /// Unit authority name.
    pub unit_auth_name: String,
    /// Unit code.
    pub unit_code: String,
    /// PROJ unit category (`"linear"`, `"angular"`, `"scale"`).
    pub unit_category: String,
}

/// Normalized `GeoTIFF` Projected CRS (`ModelTypeProjected`) descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifPcsInfo {
    /// Projected CRS EPSG code.
    pub pcs_code: u16,
    /// Projected CRS name.
    pub pcs_name: String,
    /// EPSG conversion (`ProjTRF`) code if known.
    pub proj_trf_code: u16,
    /// Linear UOM EPSG code.
    pub uom_length_code: u16,
    /// Linear UOM conversion factor to meters.
    pub uom_length_to_meter: f64,
    /// Underlying geographic CRS EPSG code.
    pub gcs_code: u16,
    /// UTM zone (`1..=60` north or `-60..=-1` south) if this PCS is UTM.
    pub zone: Option<i16>,
}

/// Normalized `GeoTIFF` projection conversion descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifProjTrfInfo {
    /// EPSG conversion (`ProjTRF`) code.
    pub proj_trf_code: u16,
    /// Conversion name.
    pub proj_name: String,
    /// `GeoTIFF` `CT_*` coordinate transformation method code.
    pub proj_method: u16,
    /// Packed `libgeotiff` parameter array `[p0..p6]` (angles in degrees, lengths in meters).
    pub parms: [f64; 7],
}

/// Normalized `GeoTIFF` Geographic CRS descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifGcsInfo {
    /// Geographic CRS EPSG code.
    pub gcs_code: u16,
    /// Geographic CRS name.
    pub gcs_name: String,
    /// Geodetic datum EPSG code.
    pub datum_code: u16,
    /// Datum name.
    pub datum_name: String,
    /// Prime meridian EPSG code.
    pub pm_code: u16,
    /// Prime meridian name.
    pub pm_name: String,
    /// Prime meridian longitude relative to Greenwich in decimal degrees.
    pub pm_offset_deg: f64,
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major_m: f64,
    /// Semi-minor axis in meters.
    pub semi_minor_m: f64,
    /// Angular UOM EPSG code.
    pub uom_angle_code: u16,
    /// Angular UOM conversion factor to radians.
    pub uom_angle_to_rad: f64,
    /// Optional 7-parameter WGS84 Helmert transform `[tx, ty, tz, rx, ry, rz, ds]`.
    pub towgs84: Option<[f64; 7]>,
}

/// Normalized `GeoTIFF` Geodetic Datum descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GtifDatumInfo {
    /// Datum EPSG code.
    pub datum_code: u16,
    /// Datum name.
    pub datum_name: String,
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
}

/// Normalized `GeoTIFF` Ellipsoid descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifEllipsoidInfo {
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major_m: f64,
    /// Semi-minor axis in meters.
    pub semi_minor_m: f64,
}

/// Normalized `GeoTIFF` Prime Meridian descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifPmInfo {
    /// Prime meridian EPSG code.
    pub pm_code: u16,
    /// Prime meridian name.
    pub pm_name: String,
    /// Longitude offset relative to Greenwich in decimal degrees.
    pub offset_deg: f64,
}

/// Normalized `GeoTIFF` UOM descriptor for `S2-T09`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifUomInfo {
    /// Unit EPSG code.
    pub uom_code: u16,
    /// Unit name.
    pub uom_name: String,
    /// Factor to SI base unit (`m` for length, `rad` for angle).
    pub to_si: f64,
    /// Unit category.
    pub category: UnitCategory,
}

type ObjectCacheBuckets = [HashMap<String, HashMap<String, ProjObject>>; 7];

/// Runtime context managing `proj.db` discovery, handle caching, and fallback mode.
#[derive(Debug)]
pub struct ProjContext {
    search_paths: Vec<PathBuf>,
    explicit_db_path: Option<PathBuf>,
    fallback_enabled: bool,
    db: Option<ProjDb>,
    object_cache: RefCell<Option<Box<ObjectCacheBuckets>>>,
}

impl Default for ProjContext {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjContext {
    /// Create a context using `PROJ_DATA`, `PROJ_LIB`, and `/usr/share/proj`, opening the
    /// first available valid `proj.db` and keeping built-in cleanroom fallback enabled.
    #[must_use]
    pub fn new() -> Self {
        let paths = collect_search_paths(
            [std::env::var_os("PROJ_DATA"), std::env::var_os("PROJ_LIB")],
            Path::new(DEFAULT_PROJ_DATA_DIR),
        );
        let db = open_any_valid_db(&paths);
        Self {
            search_paths: paths,
            explicit_db_path: None,
            fallback_enabled: true,
            db,
            object_cache: RefCell::new(None),
        }
    }

    /// Create a context with no search paths and no `proj.db`, relying solely on the
    /// built-in compact fallback registry.
    #[must_use]
    pub const fn without_database() -> Self {
        Self {
            search_paths: Vec::new(),
            explicit_db_path: None,
            fallback_enabled: true,
            db: None,
            object_cache: RefCell::new(None),
        }
    }

    /// Create a context searching the supplied directories for `proj.db`.
    pub fn with_search_paths<I, P>(paths: I) -> Result<Self, ProjLiteError>
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        let search_paths: Vec<PathBuf> = paths.into_iter().map(Into::into).collect();
        let db = open_first_valid_db(&search_paths)?;
        Ok(Self {
            search_paths,
            explicit_db_path: None,
            fallback_enabled: true,
            db,
            object_cache: RefCell::new(None),
        })
    }

    /// Create a context bound to an explicit `proj.db` file path.
    pub fn from_db_path(path: impl AsRef<Path>) -> Result<Self, ProjLiteError> {
        let db_path = path.as_ref().to_path_buf();
        let db = ProjDb::open(&db_path)?;
        let search_paths = db_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| vec![p.to_path_buf()])
            .unwrap_or_default();
        Ok(Self {
            search_paths,
            explicit_db_path: Some(db_path),
            fallback_enabled: true,
            db: Some(db),
            object_cache: RefCell::new(None),
        })
    }

    /// Create a context from in-memory `proj.db` bytes.
    pub fn from_db_bytes(bytes: &[u8]) -> Result<Self, ProjLiteError> {
        let db = ProjDb::open_bytes(bytes)?;
        Ok(Self {
            search_paths: Vec::new(),
            explicit_db_path: None,
            fallback_enabled: true,
            db: Some(db),
            object_cache: RefCell::new(None),
        })
    }

    /// Replace search paths and refresh the cached `proj.db` handle.
    pub fn set_search_paths(&mut self, paths: Vec<PathBuf>) -> Result<(), ProjLiteError> {
        self.explicit_db_path = None;
        self.db = open_first_valid_db(&paths)?;
        self.search_paths = paths;
        *self.object_cache.borrow_mut() = None;
        Ok(())
    }

    /// Bind an explicit `proj.db` file path and open it immediately.
    pub fn set_db_path(&mut self, path: impl AsRef<Path>) -> Result<(), ProjLiteError> {
        let db_path = path.as_ref().to_path_buf();
        let db = ProjDb::open(&db_path)?;
        self.explicit_db_path = Some(db_path);
        self.db = Some(db);
        *self.object_cache.borrow_mut() = None;
        Ok(())
    }

    /// Enable or disable the built-in cleanroom fallback tables.
    pub fn set_fallback_enabled(&mut self, enabled: bool) {
        self.fallback_enabled = enabled;
        *self.object_cache.borrow_mut() = None;
    }

    /// Whether built-in fallback resolution is enabled.
    #[must_use]
    pub const fn is_fallback_enabled(&self) -> bool {
        self.fallback_enabled
    }

    /// Configured search directories.
    #[must_use]
    pub fn search_paths(&self) -> &[PathBuf] {
        &self.search_paths
    }

    /// Borrow the opened [`ProjDb`], if one is loaded.
    #[must_use]
    pub fn database(&self) -> Option<&ProjDb> {
        self.db.as_ref()
    }

    /// Path of the currently opened `proj.db`, if opened from disk.
    #[must_use]
    pub fn database_path(&self) -> Option<&Path> {
        self.db.as_ref().and_then(ProjDb::path)
    }

    fn resolve_uom(&self, auth: &str, code: &str) -> Result<UomInfo, ProjLiteError> {
        let mut uom = if let Some(ref db) = self.db
            && let Some(u) = db.get_uom(auth, code)?
        {
            u
        } else if self.fallback_enabled
            && let Some(u) = lookup_builtin_uom(auth, code)
        {
            u
        } else {
            return Err(ProjLiteError::NotFound(format!("UOM {auth}:{code}")));
        };
        if uom.auth_name == "EPSG" && uom.code == "9122" {
            "degree".clone_into(&mut uom.name);
        }
        Ok(uom)
    }

    fn resolve_ellipsoid_db(&self, auth: &str, code: &str) -> Result<DbEllipsoid, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(e) = db.get_ellipsoid(auth, code)?
        {
            return Ok(e);
        }
        if self.fallback_enabled
            && let Some(e) = registry::lookup_ellipsoid(auth, code)
        {
            return Ok(e);
        }
        Err(ProjLiteError::NotFound(format!("ellipsoid {auth}:{code}")))
    }

    fn resolve_pm_db(&self, auth: &str, code: &str) -> Result<DbPrimeMeridian, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(p) = db.get_prime_meridian(auth, code)?
        {
            return Ok(p);
        }
        if self.fallback_enabled
            && let Some(p) = registry::lookup_prime_meridian(auth, code)
        {
            return Ok(p);
        }
        Err(ProjLiteError::NotFound(format!(
            "prime meridian {auth}:{code}"
        )))
    }

    fn resolve_geodetic_datum_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<DbGeodeticDatum, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(d) = db.get_geodetic_datum(auth, code)?
        {
            return Ok(d);
        }
        if self.fallback_enabled
            && let Some(d) = registry::lookup_geodetic_datum(auth, code)
        {
            return Ok(d);
        }
        Err(ProjLiteError::NotFound(format!(
            "geodetic datum {auth}:{code}"
        )))
    }

    fn resolve_vertical_datum_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<DbVerticalDatum, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(d) = db.get_vertical_datum(auth, code)?
        {
            return Ok(d);
        }
        if self.fallback_enabled
            && let Some(d) = registry::lookup_vertical_datum(auth, code)
        {
            return Ok(d);
        }
        Err(ProjLiteError::NotFound(format!(
            "vertical datum {auth}:{code}"
        )))
    }

    fn resolve_cs_db(&self, auth: &str, code: &str) -> Result<DbCoordinateSystem, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(cs) = db.get_coordinate_system(auth, code)?
        {
            return Ok(cs);
        }
        if self.fallback_enabled
            && let Some(cs) = registry::lookup_coordinate_system(auth, code)
        {
            return Ok(cs);
        }
        Err(ProjLiteError::NotFound(format!(
            "coordinate system {auth}:{code}"
        )))
    }

    fn resolve_conversion_db(&self, auth: &str, code: &str) -> Result<DbConversion, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(c) = db.get_conversion(auth, code)?
        {
            return Ok(c);
        }
        if self.fallback_enabled
            && let Some(c) = registry::lookup_conversion(auth, code)
        {
            return Ok(c);
        }
        Err(ProjLiteError::NotFound(format!("conversion {auth}:{code}")))
    }

    fn resolve_geodetic_crs_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<Option<DbGeodeticCrs>, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(g) = db.get_geodetic_crs(auth, code)?
        {
            return Ok(Some(g));
        }
        if self.fallback_enabled {
            return Ok(registry::lookup_geodetic_crs(auth, code));
        }
        Ok(None)
    }

    fn resolve_projected_crs_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<Option<DbProjectedCrs>, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(p) = db.get_projected_crs(auth, code)?
        {
            return Ok(Some(p));
        }
        if self.fallback_enabled {
            return Ok(registry::lookup_projected_crs(auth, code));
        }
        Ok(None)
    }

    fn resolve_vertical_crs_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<Option<DbVerticalCrs>, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(v) = db.get_vertical_crs(auth, code)?
        {
            return Ok(Some(v));
        }
        if self.fallback_enabled {
            return Ok(registry::lookup_vertical_crs(auth, code));
        }
        Ok(None)
    }

    fn resolve_compound_crs_db(
        &self,
        auth: &str,
        code: &str,
    ) -> Result<Option<DbCompoundCrs>, ProjLiteError> {
        if let Some(ref db) = self.db
            && let Some(c) = db.get_compound_crs(auth, code)?
        {
            return Ok(Some(c));
        }
        if self.fallback_enabled {
            return Ok(registry::lookup_compound_crs(auth, code));
        }
        Ok(None)
    }
}

fn open_first_valid_db(paths: &[PathBuf]) -> Result<Option<ProjDb>, ProjLiteError> {
    for dir in paths {
        let candidate = dir.join("proj.db");
        if candidate.is_file() {
            return ProjDb::open(&candidate).map(Some);
        }
    }
    Ok(None)
}

fn open_any_valid_db(paths: &[PathBuf]) -> Option<ProjDb> {
    for dir in paths {
        let candidate = dir.join("proj.db");
        if candidate.is_file()
            && let Ok(db) = ProjDb::open(&candidate)
        {
            return Some(db);
        }
    }
    None
}

#[derive(Debug, Clone)]
struct ResolvedEllipsoid {
    auth_name: String,
    code: String,
    name: String,
    math: Ellipsoid,
    info: ProjEllipsoidInfo,
}

#[derive(Debug, Clone)]
struct ResolvedPm {
    auth_name: String,
    code: String,
    name: String,
    lon_deg: f64,
    math: PrimeMeridian,
    info: ProjPrimeMeridianInfo,
}

#[derive(Debug, Clone)]
struct ResolvedDatum {
    auth_name: String,
    code: String,
    name: String,
    is_ensemble: bool,
    deprecated: bool,
    ellipsoid: ResolvedEllipsoid,
    pm: ResolvedPm,
}

#[derive(Debug, Clone)]
struct ResolvedConversion {
    auth_name: String,
    code: String,
    name: String,
    method_auth_name: String,
    method_code: String,
    method_name: String,
    params: Vec<ProjParamInfo>,
    db: DbConversion,
}

#[derive(Debug, Clone)]
struct ResolvedGeodeticCrs {
    auth_name: String,
    code: String,
    name: String,
    pj_type: PjType,
    deprecated: bool,
    datum: ResolvedDatum,
    cs: ProjCoordinateSystem,
}

#[derive(Debug, Clone)]
struct ResolvedProjectedCrs {
    auth_name: String,
    code: String,
    name: String,
    deprecated: bool,
    base_geog: ResolvedGeodeticCrs,
    conversion: ResolvedConversion,
    cs: ProjCoordinateSystem,
    projection: ProjectionSpec,
}

#[derive(Debug, Clone)]
struct ResolvedVerticalCrs {
    auth_name: String,
    code: String,
    name: String,
    deprecated: bool,
    datum: DbVerticalDatum,
    cs: ProjCoordinateSystem,
}

#[derive(Debug, Clone)]
struct ResolvedCompoundCrs {
    auth_name: String,
    code: String,
    name: String,
    deprecated: bool,
    horiz: Box<ProjObject>,
    vert: ResolvedVerticalCrs,
}

#[derive(Debug, Clone)]
enum CustomKind {
    Geographic,
    Geocentric,
    Projected(Box<ProjectionSpec>),
}

#[derive(Debug, Clone)]
struct ResolvedCustomCrs {
    name: String,
    auth_name: Option<String>,
    code: Option<String>,
    pj_type: PjType,
    kind: CustomKind,
    datum_name: String,
    ellipsoid: ResolvedEllipsoid,
    pm: ResolvedPm,
    helmert: HelmertParams,
    no_datum_shift: bool,
    linear_unit: LinearUnit,
    vertical_unit: LinearUnit,
    axis_order: AxisOrder,
    cs: ProjCoordinateSystem,
    conversion: Option<ResolvedConversion>,
    deprecated: bool,
    table_name: Option<&'static str>,
    base_geog: Option<ResolvedGeodeticCrs>,
}

#[derive(Debug, Clone)]
enum ProjObjectInner {
    Ellipsoid(ResolvedEllipsoid),
    PrimeMeridian(ResolvedPm),
    Datum(ResolvedDatum),
    VerticalDatum(DbVerticalDatum),
    GeodeticCrs(ResolvedGeodeticCrs),
    ProjectedCrs(Box<ResolvedProjectedCrs>),
    VerticalCrs(ResolvedVerticalCrs),
    CompoundCrs(ResolvedCompoundCrs),
    Conversion(ResolvedConversion),
    Custom(Box<ResolvedCustomCrs>),
}

/// Unified handle representing any resolved PROJ object (CRS, datum, ellipsoid, PM, or conversion).
#[derive(Debug, Clone)]
pub struct ProjObject(Arc<ProjObjectInner>);

impl ProjObject {
    fn new(inner: ProjObjectInner) -> Self {
        Self(Arc::new(inner))
    }

    fn table_name(&self) -> Option<&'static str> {
        match &*self.0 {
            ProjObjectInner::Datum(_) => Some("geodetic_datum"),
            ProjObjectInner::VerticalDatum(_) => Some("vertical_datum"),
            ProjObjectInner::GeodeticCrs(_) => Some("geodetic_crs"),
            ProjObjectInner::ProjectedCrs(_) => Some("projected_crs"),
            ProjObjectInner::VerticalCrs(_) => Some("vertical_crs"),
            ProjObjectInner::CompoundCrs(_) => Some("compound_crs"),
            ProjObjectInner::Conversion(_) => Some("conversion_table"),
            ProjObjectInner::Custom(c) => c.table_name,
            _ => None,
        }
    }
}

/// Create a default [`ProjContext`] (mirrors `proj_context_create`).
#[must_use]
pub fn proj_context_create() -> ProjContext {
    ProjContext::new()
}

/// Resolve an object by authority, code, and [`PjCategory`] (`proj_create_from_database`).
pub fn proj_create_from_database(
    ctx: &ProjContext,
    auth_name: &str,
    code: &str,
    category: PjCategory,
    _use_proj_db_alternative_grid_names: bool,
) -> Result<ProjObject, ProjLiteError> {
    if auth_name.is_empty() || code.is_empty() {
        return Err(ProjLiteError::InvalidArgument(
            "auth_name and code must be non-empty".to_owned(),
        ));
    }
    let cat_idx = category as usize;
    if let Some(ref buckets) = *ctx.object_cache.borrow()
        && let Some(cached) = buckets[cat_idx].get(auth_name).and_then(|m| m.get(code))
    {
        return Ok(cached.clone());
    }
    let obj = match category {
        PjCategory::Ellipsoid => build_ellipsoid(ctx, auth_name, code)
            .map(|v| ProjObject::new(ProjObjectInner::Ellipsoid(v))),
        PjCategory::PrimeMeridian => build_pm(ctx, auth_name, code)
            .map(|v| ProjObject::new(ProjObjectInner::PrimeMeridian(v))),
        PjCategory::GeodeticReferenceFrame => build_datum(ctx, auth_name, code, true)
            .map(|v| ProjObject::new(ProjObjectInner::Datum(v))),
        PjCategory::DatumEnsemble => {
            let d = build_datum(ctx, auth_name, code, false)?;
            if !d.is_ensemble {
                return Err(ProjLiteError::NotFound(format!(
                    "datum ensemble {auth_name}:{code}"
                )));
            }
            Ok(ProjObject::new(ProjObjectInner::Datum(d)))
        }
        PjCategory::VerticalReferenceFrame => ctx
            .resolve_vertical_datum_db(auth_name, code)
            .map(|v| ProjObject::new(ProjObjectInner::VerticalDatum(v))),
        PjCategory::CoordinateOperation => {
            let db_conv = ctx.resolve_conversion_db(auth_name, code)?;
            build_conversion(ctx, db_conv).map(|v| ProjObject::new(ProjObjectInner::Conversion(v)))
        }
        PjCategory::Crs => resolve_any_crs(ctx, auth_name, code),
    }?;
    if auth_name.len() <= 128 && code.len() <= 128 {
        let mut cache_opt = ctx.object_cache.borrow_mut();
        let buckets =
            cache_opt.get_or_insert_with(|| Box::new(std::array::from_fn(|_| HashMap::new())));
        let total: usize = buckets[cat_idx].values().map(HashMap::len).sum();
        if total >= 4096 {
            buckets[cat_idx].clear();
        }
        buckets[cat_idx]
            .entry(auth_name.to_owned())
            .or_default()
            .insert(code.to_owned(), obj.clone());
    }
    Ok(obj)
}

/// Resolve a CRS or object from an identifier (`"EPSG:4326"`, `"urn:ogc:def:crs:..."`),
/// a PROJ.4 string (`"+proj=..."`), a WKT1/WKT2 string, or an alias name (`proj_create`).
pub fn proj_create(ctx: &ProjContext, definition: &str) -> Result<ProjObject, ProjLiteError> {
    let def = definition.trim();
    if def.is_empty() {
        return Err(ProjLiteError::InvalidArgument(
            "empty CRS definition".to_owned(),
        ));
    }
    if def.starts_with('+') || def.contains("+proj=") {
        let p4 = Proj4Def::parse(def)?;
        return build_custom_from_proj4(ctx, def, &p4, None, None, None);
    }
    let upper_prefix = def
        .split(['[', '('])
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    if matches!(
        upper_prefix.as_str(),
        "GEOGCS" | "GEOGCRS" | "GEODCRS" | "PROJCS" | "PROJCRS" | "GEOCCS" | "BOUNDCRS"
    ) {
        let wkt = WktCrs::parse(def)?;
        return build_custom_from_wkt(ctx, &wkt, None, None);
    }
    if let Some((auth, code)) = parse_authority_identifier(def) {
        return proj_create_from_database(ctx, auth, code, PjCategory::Crs, false);
    }
    // Try alias resolution in proj.db then fallback.
    if let Some(ref db) = ctx.db {
        for table in [Some("projected_crs"), Some("geodetic_crs")] {
            let matches = db.find_by_alias_name(table, def)?;
            if let Some(m) = matches.first() {
                return resolve_any_crs(ctx, &m.auth_name, &m.code);
            }
        }
    }
    if ctx.fallback_enabled
        && let Some(alias) = registry::resolve_builtin_alias_name(def)
    {
        return resolve_any_crs(ctx, &alias.auth_name, &alias.code);
    }
    Err(ProjLiteError::NotFound(format!(
        "unrecognized CRS identifier or definition '{def}'"
    )))
}

fn parse_authority_identifier(spec: &str) -> Option<(&str, &str)> {
    // Support OGC URN: urn:ogc:def:crs:EPSG::4326 or urn:ogc:def:crs:EPSG:9.9:4326
    if let Some(rest) = spec.strip_prefix("urn:ogc:def:") {
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() >= 4 {
            let auth = parts[1].trim();
            let code = parts[parts.len() - 1].trim();
            if !auth.is_empty() && !code.is_empty() {
                return Some((auth, code));
            }
        }
        return None;
    }
    let (auth, code) = spec.split_once(':')?;
    let auth = auth.trim();
    let code = code.trim();
    if auth.is_empty() || code.is_empty() || code.contains(' ') {
        return None;
    }
    Some((auth, code))
}

const MAX_CRS_DEPTH: usize = 4;

fn resolve_any_crs(
    ctx: &ProjContext,
    auth_name: &str,
    code: &str,
) -> Result<ProjObject, ProjLiteError> {
    let mut visited = Vec::new();
    resolve_any_crs_bounded(ctx, auth_name, code, 0, &mut visited)
}

fn resolve_any_crs_bounded(
    ctx: &ProjContext,
    auth_name: &str,
    code: &str,
    depth: usize,
    visited: &mut Vec<(String, String)>,
) -> Result<ProjObject, ProjLiteError> {
    if depth > MAX_CRS_DEPTH
        || visited
            .iter()
            .any(|(a, c)| a.eq_ignore_ascii_case(auth_name) && c == code)
    {
        return Err(ProjLiteError::DatabaseUnavailable(format!(
            "cyclic or overly deep compound CRS at {auth_name}:{code}"
        )));
    }
    if let Some(p) = ctx.resolve_projected_crs_db(auth_name, code)? {
        return build_projected_crs(ctx, p);
    }
    if let Some(g) = ctx.resolve_geodetic_crs_db(auth_name, code)? {
        return build_geodetic_crs(ctx, g)
            .map(|v| ProjObject::new(ProjObjectInner::GeodeticCrs(v)));
    }
    if let Some(v) = ctx.resolve_vertical_crs_db(auth_name, code)? {
        return build_vertical_crs(ctx, v)
            .map(|v| ProjObject::new(ProjObjectInner::VerticalCrs(v)));
    }
    if let Some(c) = ctx.resolve_compound_crs_db(auth_name, code)? {
        visited.push((auth_name.to_owned(), code.to_owned()));
        let res = build_compound_crs(ctx, c, depth + 1, visited);
        visited.pop();
        return res.map(|v| ProjObject::new(ProjObjectInner::CompoundCrs(v)));
    }
    Err(ProjLiteError::NotFound(format!("CRS {auth_name}:{code}")))
}

fn build_ellipsoid(
    ctx: &ProjContext,
    auth: &str,
    code: &str,
) -> Result<ResolvedEllipsoid, ProjLiteError> {
    let row = ctx.resolve_ellipsoid_db(auth, code)?;
    let unit_to_meter = if row.uom_auth_name == "EPSG" && row.uom_code == "9001" {
        1.0
    } else {
        ctx.resolve_uom(&row.uom_auth_name, &row.uom_code)?
            .conv_factor
            .ok_or_else(|| {
                ProjLiteError::Unsupported(format!(
                    "ellipsoid UOM {}:{} lacks linear conversion factor",
                    row.uom_auth_name, row.uom_code
                ))
            })?
    };
    let a_m = row.semi_major_axis * unit_to_meter;
    let (math, b_m, is_b_computed, inv_f) = if let Some(b_raw) = row.semi_minor_axis {
        let b = b_raw * unit_to_meter;
        let math = Ellipsoid::from_a_b(a_m, b)?;
        if (a_m - b).abs() <= 1.0e-12 * a_m {
            (math, a_m, true, 0.0)
        } else {
            (math, b, false, a_m / (a_m - b))
        }
    } else if let Some(rf) = row.inv_flattening {
        let math = if rf == 0.0 {
            Ellipsoid::sphere(a_m)?
        } else {
            Ellipsoid::from_a_rf(a_m, rf)?
        };
        (math, math.b(), true, rf)
    } else {
        return Err(ProjLiteError::DatabaseUnavailable(format!(
            "ellipsoid {auth}:{code} defines neither inv_flattening nor semi_minor_axis"
        )));
    };
    Ok(ResolvedEllipsoid {
        auth_name: row.auth_name,
        code: row.code,
        name: row.name,
        math,
        info: ProjEllipsoidInfo {
            semi_major_metre: a_m,
            semi_minor_metre: b_m,
            is_semi_minor_computed: is_b_computed,
            inv_flattening: inv_f,
        },
    })
}

fn build_pm(ctx: &ProjContext, auth: &str, code: &str) -> Result<ResolvedPm, ProjLiteError> {
    let row = ctx.resolve_pm_db(auth, code)?;
    let uom = ctx.resolve_uom(&row.uom_auth_name, &row.uom_code)?;
    let lon_deg = angle_to_deg(
        row.longitude,
        &row.uom_auth_name,
        &row.uom_code,
        uom.conv_factor,
    )?;
    let (reported_lon, unit_cf, unit_name) =
        if is_sexagesimal_uom(&row.uom_auth_name, &row.uom_code) {
            (lon_deg, DEG_TO_RAD, "degree".to_owned())
        } else {
            let cf = uom.conv_factor.unwrap_or(DEG_TO_RAD);
            (row.longitude, cf, uom.name)
        };
    Ok(ResolvedPm {
        auth_name: row.auth_name,
        code: row.code,
        name: row.name,
        lon_deg,
        math: PrimeMeridian::from_deg(lon_deg)?,
        info: ProjPrimeMeridianInfo {
            longitude: reported_lon,
            unit_conv_factor: unit_cf,
            unit_name,
        },
    })
}

fn build_datum(
    ctx: &ProjContext,
    auth: &str,
    code: &str,
    strip_ensemble_suffix: bool,
) -> Result<ResolvedDatum, ProjLiteError> {
    let row = ctx.resolve_geodetic_datum_db(auth, code)?;
    let ellipsoid = build_ellipsoid(ctx, &row.ellipsoid_auth_name, &row.ellipsoid_code)?;
    let pm = build_pm(ctx, &row.prime_meridian_auth_name, &row.prime_meridian_code)?;
    let is_ensemble = row.ensemble_accuracy.is_some();
    let effective_name = if strip_ensemble_suffix && is_ensemble {
        row.name
            .strip_suffix(" ensemble")
            .unwrap_or(&row.name)
            .to_owned()
    } else {
        row.name.clone()
    };
    Ok(ResolvedDatum {
        auth_name: row.auth_name,
        code: row.code,
        name: effective_name,
        is_ensemble,
        deprecated: row.deprecated,
        ellipsoid,
        pm,
    })
}

fn normalize_axis_direction(orientation: &str) -> String {
    if orientation.starts_with("North along ") {
        "north".to_owned()
    } else if orientation.starts_with("South along ") {
        "south".to_owned()
    } else {
        orientation.to_owned()
    }
}

fn build_cs(
    ctx: &ProjContext,
    auth: &str,
    code: &str,
) -> Result<ProjCoordinateSystem, ProjLiteError> {
    let row = ctx.resolve_cs_db(auth, code)?;
    let cs_type = match row.cs_type.as_str() {
        "Cartesian" => PjCoordinateSystemType::Cartesian,
        "ellipsoidal" => PjCoordinateSystemType::Ellipsoidal,
        "vertical" => PjCoordinateSystemType::Vertical,
        "spherical" => PjCoordinateSystemType::Spherical,
        "ordinal" => PjCoordinateSystemType::Ordinal,
        _ => PjCoordinateSystemType::Unknown,
    };
    let mut axes = Vec::with_capacity(row.axes.len());
    for ax in row.axes {
        let (cf, unit_name, unit_auth_name, unit_code) =
            if let (Some(ua), Some(uc)) = (&ax.uom_auth_name, &ax.uom_code) {
                let uom = ctx.resolve_uom(ua, uc)?;
                let cf = effective_axis_conv_factor(&uom);
                if !cf.is_finite() {
                    return Err(ProjLiteError::InvalidArgument(format!(
                        "invalid axis UOM {ua}:{uc} conversion factor"
                    )));
                }
                (cf, uom.name, ua.clone(), uc.clone())
            } else {
                (1.0, String::new(), String::new(), String::new())
            };
        axes.push(ProjAxisInfo {
            name: ax.name,
            abbreviation: ax.abbrev,
            direction: normalize_axis_direction(&ax.orientation),
            unit_conv_factor: cf,
            unit_name,
            unit_auth_name,
            unit_code,
        });
    }
    Ok(ProjCoordinateSystem {
        auth_name: row.auth_name,
        code: row.code,
        cs_type,
        axes,
    })
}

fn build_conversion(
    ctx: &ProjContext,
    db_conv: DbConversion,
) -> Result<ResolvedConversion, ProjLiteError> {
    let mut params = Vec::with_capacity(db_conv.params.len());
    for p in &db_conv.params {
        let uom = ctx.resolve_uom(&p.uom_auth_name, &p.uom_code)?;
        let (val, unit_cf, unit_name, unit_auth, unit_code) =
            if is_sexagesimal_uom(&p.uom_auth_name, &p.uom_code) {
                let deg = angle_to_deg(p.value, &p.uom_auth_name, &p.uom_code, uom.conv_factor)?;
                (
                    deg,
                    DEG_TO_RAD,
                    "degree".to_owned(),
                    "EPSG".to_owned(),
                    "9122".to_owned(),
                )
            } else {
                let cf = uom.conv_factor.ok_or_else(|| {
                    ProjLiteError::Unsupported(format!(
                        "parameter UOM {}:{} lacks conversion factor",
                        p.uom_auth_name, p.uom_code
                    ))
                })?;
                (
                    p.value,
                    cf,
                    uom.name.clone(),
                    p.uom_auth_name.clone(),
                    p.uom_code.clone(),
                )
            };
        params.push(ProjParamInfo {
            name: p.name.clone(),
            auth_name: p.auth_name.clone(),
            code: p.code.clone(),
            value: val,
            value_string: String::new(),
            unit_conv_factor: unit_cf,
            unit_name,
            unit_auth_name: unit_auth,
            unit_code,
            unit_category: uom.category.as_proj_str().to_owned(),
        });
    }
    Ok(ResolvedConversion {
        auth_name: db_conv.auth_name.clone(),
        code: db_conv.code.clone(),
        name: db_conv.name.clone(),
        method_auth_name: db_conv.method_auth_name.clone(),
        method_code: db_conv.method_code.clone(),
        method_name: db_conv.method_name.clone(),
        params,
        db: db_conv,
    })
}

fn build_geodetic_crs(
    ctx: &ProjContext,
    row: DbGeodeticCrs,
) -> Result<ResolvedGeodeticCrs, ProjLiteError> {
    if row.datum_code.is_none()
        && let Some(ref wkt_str) = row.text_definition
    {
        // Text-defined geodetic CRS (parsed via WKT when decomposed columns are absent).
        let wkt = WktCrs::parse(wkt_str)?;
        let WktCrs::Geographic(g) = wkt else {
            return Err(ProjLiteError::Unsupported(format!(
                "non-geographic text_definition on geodetic_crs {}:{}",
                row.auth_name, row.code
            )));
        };
        let ell = if g.inv_flattening == 0.0 {
            Ellipsoid::sphere(g.semi_major)?
        } else {
            Ellipsoid::from_a_rf(g.semi_major, g.inv_flattening)?
        };
        return Ok(ResolvedGeodeticCrs {
            auth_name: row.auth_name,
            code: row.code,
            name: row.name,
            pj_type: PjType::Geographic2dCrs,
            deprecated: row.deprecated,
            datum: ResolvedDatum {
                auth_name: String::new(),
                code: String::new(),
                name: g.datum_name,
                is_ensemble: false,
                deprecated: row.deprecated,
                ellipsoid: ResolvedEllipsoid {
                    auth_name: String::new(),
                    code: String::new(),
                    name: g.ellipsoid_name,
                    math: ell,
                    info: ProjEllipsoidInfo {
                        semi_major_metre: g.semi_major,
                        semi_minor_metre: ell.b(),
                        is_semi_minor_computed: true,
                        inv_flattening: g.inv_flattening,
                    },
                },
                pm: ResolvedPm {
                    auth_name: String::new(),
                    code: String::new(),
                    name: g.pm_name,
                    lon_deg: g.pm_lon_deg,
                    math: PrimeMeridian::from_deg(g.pm_lon_deg)?,
                    info: ProjPrimeMeridianInfo {
                        longitude: g.pm_lon_deg,
                        unit_conv_factor: g.angular_unit_rad,
                        unit_name: g.angular_unit_name.clone(),
                    },
                },
            },
            cs: cs_from_deg_axes(&g.axes),
        });
    }

    let datum_auth = row.datum_auth_name.as_deref().unwrap_or("EPSG");
    let datum_code = row.datum_code.as_deref().ok_or_else(|| {
        ProjLiteError::DatabaseUnavailable(format!(
            "geodetic_crs {}:{} missing datum",
            row.auth_name, row.code
        ))
    })?;
    let cs_auth = row.cs_auth_name.as_deref().unwrap_or("EPSG");
    let cs_code = row.cs_code.as_deref().unwrap_or("6422");
    let pj_type = match row.crs_type.as_str() {
        "geographic 3D" => PjType::Geographic3dCrs,
        "geocentric" => PjType::GeocentricCrs,
        _ => PjType::Geographic2dCrs,
    };
    let datum = build_datum(ctx, datum_auth, datum_code, true)?;
    let cs = build_cs(ctx, cs_auth, cs_code)?;
    Ok(ResolvedGeodeticCrs {
        auth_name: row.auth_name,
        code: row.code,
        name: row.name,
        pj_type,
        deprecated: row.deprecated,
        datum,
        cs,
    })
}

fn build_projected_crs(
    ctx: &ProjContext,
    row: DbProjectedCrs,
) -> Result<ProjObject, ProjLiteError> {
    if row.conversion_code.is_none()
        && let Some(ref wkt_str) = row.text_definition
    {
        let wkt = WktCrs::parse(wkt_str)?;
        let mut obj =
            build_custom_from_wkt(ctx, &wkt, Some(row.auth_name), Some((row.code, row.name)))?;
        if let ProjObjectInner::Custom(ref mut custom) = *Arc::make_mut(&mut obj.0) {
            custom.deprecated = row.deprecated;
            custom.table_name = Some("projected_crs");
            if let Some(bg_row) =
                ctx.resolve_geodetic_crs_db(&row.geodetic_crs_auth_name, &row.geodetic_crs_code)?
            {
                custom.base_geog = Some(build_geodetic_crs(ctx, bg_row)?);
            }
        }
        return Ok(obj);
    }

    let geog_row = ctx
        .resolve_geodetic_crs_db(&row.geodetic_crs_auth_name, &row.geodetic_crs_code)?
        .ok_or_else(|| {
            ProjLiteError::NotFound(format!(
                "base geodetic_crs {}:{}",
                row.geodetic_crs_auth_name, row.geodetic_crs_code
            ))
        })?;
    let base_geog = build_geodetic_crs(ctx, geog_row)?;
    let conv_auth = row.conversion_auth_name.as_deref().unwrap_or("EPSG");
    let conv_code = row.conversion_code.as_deref().ok_or_else(|| {
        ProjLiteError::DatabaseUnavailable(format!(
            "projected_crs {}:{} missing conversion",
            row.auth_name, row.code
        ))
    })?;
    let db_conv = ctx.resolve_conversion_db(conv_auth, conv_code)?;
    let conversion = build_conversion(ctx, db_conv)?;
    let cs_auth = row.cs_auth_name.as_deref().unwrap_or("EPSG");
    let cs_code = row.cs_code.as_deref().unwrap_or("4499");
    let cs = build_cs(ctx, cs_auth, cs_code)?;
    let projection = build_projection_spec(
        base_geog.datum.ellipsoid.math,
        &conversion.params,
        &conversion.method_code,
    )?;
    Ok(ProjObject::new(ProjObjectInner::ProjectedCrs(Box::new(
        ResolvedProjectedCrs {
            auth_name: row.auth_name,
            code: row.code,
            name: row.name,
            deprecated: row.deprecated,
            base_geog,
            conversion,
            cs,
            projection,
        },
    ))))
}

fn build_vertical_crs(
    ctx: &ProjContext,
    row: DbVerticalCrs,
) -> Result<ResolvedVerticalCrs, ProjLiteError> {
    let datum = ctx.resolve_vertical_datum_db(&row.datum_auth_name, &row.datum_code)?;
    let cs = build_cs(ctx, &row.cs_auth_name, &row.cs_code)?;
    Ok(ResolvedVerticalCrs {
        auth_name: row.auth_name,
        code: row.code,
        name: row.name,
        deprecated: row.deprecated,
        datum,
        cs,
    })
}

fn build_compound_crs(
    ctx: &ProjContext,
    row: DbCompoundCrs,
    depth: usize,
    visited: &mut Vec<(String, String)>,
) -> Result<ResolvedCompoundCrs, ProjLiteError> {
    let horiz = resolve_any_crs_bounded(
        ctx,
        &row.horiz_crs_auth_name,
        &row.horiz_crs_code,
        depth,
        visited,
    )?;
    let v_row = ctx
        .resolve_vertical_crs_db(&row.vertical_crs_auth_name, &row.vertical_crs_code)?
        .ok_or_else(|| {
            ProjLiteError::NotFound(format!(
                "vertical_crs {}:{}",
                row.vertical_crs_auth_name, row.vertical_crs_code
            ))
        })?;
    let vert = build_vertical_crs(ctx, v_row)?;
    Ok(ResolvedCompoundCrs {
        auth_name: row.auth_name,
        code: row.code,
        name: row.name,
        deprecated: row.deprecated,
        horiz: Box::new(horiz),
        vert,
    })
}

fn build_custom_from_wkt(
    ctx: &ProjContext,
    wkt: &WktCrs,
    auth: Option<String>,
    code_name: Option<(String, String)>,
) -> Result<ProjObject, ProjLiteError> {
    let p4 = wkt.to_proj4()?;
    let (wkt_name, datum_name, ell_name, pm_name, wkt_axes_orientations, pj_hint) = match wkt {
        WktCrs::Geographic(g) => (
            g.name.clone(),
            g.datum_name.clone(),
            g.ellipsoid_name.clone(),
            g.pm_name.clone(),
            g.axes
                .iter()
                .map(|a| a.orientation.clone())
                .collect::<Vec<_>>(),
            PjType::Geographic2dCrs,
        ),
        WktCrs::Geocentric(gc) => (
            gc.name.clone(),
            gc.datum_name.clone(),
            gc.ellipsoid_name.clone(),
            gc.pm_name.clone(),
            Vec::new(),
            PjType::GeocentricCrs,
        ),
        WktCrs::Projected(p) => (
            p.name.clone(),
            p.base_geog.datum_name.clone(),
            p.base_geog.ellipsoid_name.clone(),
            p.base_geog.pm_name.clone(),
            p.axes
                .iter()
                .map(|a| a.orientation.clone())
                .collect::<Vec<_>>(),
            PjType::ProjectedCrs,
        ),
    };
    let (code, name) = match code_name {
        Some((c, n)) => (Some(c), n),
        None => (None, wkt_name),
    };
    let mut obj = build_custom_from_proj4(
        ctx,
        &p4.format(),
        &p4,
        auth,
        code,
        Some((
            name,
            datum_name,
            ell_name,
            pm_name,
            wkt_axes_orientations,
            pj_hint,
        )),
    )?;
    if let ProjObjectInner::Custom(ref mut custom) = *Arc::make_mut(&mut obj.0)
        && let WktCrs::Projected(p) = wkt
    {
        custom.conversion = Some(ResolvedConversion {
            auth_name: String::new(),
            code: String::new(),
            name: p.conversion_name.clone(),
            method_auth_name: String::new(),
            method_code: String::new(),
            method_name: p.method_name.clone(),
            params: p
                .params
                .iter()
                .map(|wp| ProjParamInfo {
                    name: wp.name.clone(),
                    auth_name: String::new(),
                    code: String::new(),
                    value: wp.value,
                    value_string: String::new(),
                    unit_conv_factor: 1.0,
                    unit_name: String::new(),
                    unit_auth_name: String::new(),
                    unit_code: String::new(),
                    unit_category: "unknown".to_owned(),
                })
                .collect(),
            db: DbConversion {
                auth_name: String::new(),
                code: String::new(),
                name: p.conversion_name.clone(),
                method_auth_name: String::new(),
                method_code: String::new(),
                method_name: p.method_name.clone(),
                params: Vec::new(),
                deprecated: false,
            },
        });
    }
    Ok(obj)
}

#[allow(clippy::type_complexity)]
fn build_custom_from_proj4(
    _ctx: &ProjContext,
    raw_name: &str,
    def: &Proj4Def,
    auth: Option<String>,
    code: Option<String>,
    wkt_meta: Option<(String, String, String, String, Vec<String>, PjType)>,
) -> Result<ProjObject, ProjLiteError> {
    let proj = def
        .proj
        .as_deref()
        .ok_or_else(|| ProjLiteError::InvalidArgument("missing +proj parameter".to_owned()))?;
    let ell_math = def.resolve_ellipsoid()?;
    let mut helmert = def.resolve_helmert()?;
    let pm_math = def.resolve_pm()?;
    let linear_unit = def.resolve_linear_unit()?;
    let vertical_unit = def.resolve_vertical_unit()?;
    let mut axis_order = def.resolve_axis_order()?;
    let no_datum_shift = !def.has_datum_shift(&ell_math);
    if no_datum_shift {
        helmert = HelmertParams::Identity;
    }
    let (name, datum_name, ell_name, pm_name, wkt_axes, pj_hint) = wkt_meta.unwrap_or_else(|| {
        (
            raw_name.to_owned(),
            def.datum.clone().unwrap_or_else(|| "unknown".to_owned()),
            def.ellps.clone().unwrap_or_else(|| "unknown".to_owned()),
            def.pm.clone().unwrap_or_else(|| "Greenwich".to_owned()),
            Vec::new(),
            PjType::Unknown,
        )
    });
    if wkt_axes.len() >= 2 && wkt_axes[0] == "NORTH" && wkt_axes[1] == "EAST" {
        axis_order = AxisOrder::neu();
    }
    let (kind, pj_type, cs) = match proj {
        "longlat" | "latlon" => {
            let cs = ProjCoordinateSystem {
                auth_name: String::new(),
                code: String::new(),
                cs_type: PjCoordinateSystemType::Ellipsoidal,
                axes: deg_axes_from_order(axis_order),
            };
            (CustomKind::Geographic, PjType::Geographic2dCrs, cs)
        }
        "geocent" | "cart" => {
            let cs = ProjCoordinateSystem {
                auth_name: String::new(),
                code: String::new(),
                cs_type: PjCoordinateSystemType::Cartesian,
                axes: vec![
                    meter_axis("Geocentric X", "X", "geocentricX", linear_unit.to_meter()),
                    meter_axis("Geocentric Y", "Y", "geocentricY", linear_unit.to_meter()),
                    meter_axis("Geocentric Z", "Z", "geocentricZ", linear_unit.to_meter()),
                ],
            };
            (CustomKind::Geocentric, PjType::GeocentricCrs, cs)
        }
        _ => {
            let spec = def.to_projection()?;
            if matches!(spec, ProjectionSpec::TransverseMercatorSouthOrientated(_))
                && axis_order == AxisOrder::wsu()
            {
                // `TransverseMercatorSouthOrientated` emits West/South coordinates directly.
                axis_order = AxisOrder::enu();
            }
            let cs = ProjCoordinateSystem {
                auth_name: String::new(),
                code: String::new(),
                cs_type: PjCoordinateSystemType::Cartesian,
                axes: proj_axes_from_order(axis_order, linear_unit.to_meter()),
            };
            let pt = if pj_hint == PjType::Unknown {
                PjType::ProjectedCrs
            } else {
                pj_hint
            };
            (CustomKind::Projected(Box::new(spec)), pt, cs)
        }
    };
    let inv_f = if ell_math.is_sphere() {
        0.0
    } else {
        ell_math.rf()
    };
    let ellipsoid = ResolvedEllipsoid {
        auth_name: String::new(),
        code: String::new(),
        name: ell_name,
        math: ell_math,
        info: ProjEllipsoidInfo {
            semi_major_metre: ell_math.a(),
            semi_minor_metre: ell_math.b(),
            is_semi_minor_computed: true,
            inv_flattening: inv_f,
        },
    };
    let pm_deg = pm_math.lon_rad() * RAD_TO_DEG;
    let pm = ResolvedPm {
        auth_name: String::new(),
        code: String::new(),
        name: pm_name,
        lon_deg: pm_deg,
        math: pm_math,
        info: ProjPrimeMeridianInfo {
            longitude: pm_deg,
            unit_conv_factor: DEG_TO_RAD,
            unit_name: "degree".to_owned(),
        },
    };
    Ok(ProjObject::new(ProjObjectInner::Custom(Box::new(
        ResolvedCustomCrs {
            name,
            auth_name: auth,
            code,
            pj_type,
            kind,
            datum_name,
            ellipsoid,
            pm,
            helmert,
            no_datum_shift,
            linear_unit,
            vertical_unit,
            axis_order,
            cs,
            conversion: None,
            deprecated: false,
            table_name: None,
            base_geog: None,
        },
    ))))
}

fn cs_from_deg_axes(axes: &[crate::wkt::WktAxis]) -> ProjCoordinateSystem {
    let out = if axes.len() >= 2 && axes[0].orientation == "NORTH" && axes[1].orientation == "EAST"
    {
        deg_axes_from_order(AxisOrder::neu())
    } else {
        deg_axes_from_order(AxisOrder::enu())
    };
    ProjCoordinateSystem {
        auth_name: String::new(),
        code: String::new(),
        cs_type: PjCoordinateSystemType::Ellipsoidal,
        axes: out,
    }
}

fn deg_axes_from_order(order: AxisOrder) -> Vec<ProjAxisInfo> {
    let lat = ProjAxisInfo {
        name: "Geodetic latitude".to_owned(),
        abbreviation: "Lat".to_owned(),
        direction: "north".to_owned(),
        unit_conv_factor: DEG_TO_RAD,
        unit_name: "degree".to_owned(),
        unit_auth_name: "EPSG".to_owned(),
        unit_code: "9122".to_owned(),
    };
    let lon = ProjAxisInfo {
        name: "Geodetic longitude".to_owned(),
        abbreviation: "Lon".to_owned(),
        direction: "east".to_owned(),
        unit_conv_factor: DEG_TO_RAD,
        unit_name: "degree".to_owned(),
        unit_auth_name: "EPSG".to_owned(),
        unit_code: "9122".to_owned(),
    };
    if order == AxisOrder::neu() {
        vec![lat, lon]
    } else {
        vec![lon, lat]
    }
}

fn proj_axes_from_order(order: AxisOrder, to_meter: f64) -> Vec<ProjAxisInfo> {
    let e = meter_axis("Easting", "E", "east", to_meter);
    let n = meter_axis("Northing", "N", "north", to_meter);
    if order == AxisOrder::neu() {
        vec![n, e]
    } else {
        vec![e, n]
    }
}

fn meter_axis(name: &str, abbrev: &str, direction: &str, cf: f64) -> ProjAxisInfo {
    ProjAxisInfo {
        name: name.to_owned(),
        abbreviation: abbrev.to_owned(),
        direction: direction.to_owned(),
        unit_conv_factor: cf,
        unit_name: "metre".to_owned(),
        unit_auth_name: "EPSG".to_owned(),
        unit_code: "9001".to_owned(),
    }
}

fn build_projection_spec(
    ell: Ellipsoid,
    params: &[ProjParamInfo],
    method_code: &str,
) -> Result<ProjectionSpec, ProjLiteError> {
    let p_rad = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(0.0, |p| p.value * p.unit_conv_factor)
    };
    let p_rad_opt = |code: &str| -> Option<f64> {
        params
            .iter()
            .find(|p| p.code == code)
            .map(|p| p.value * p.unit_conv_factor)
    };
    let p_m = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(0.0, |p| p.value * p.unit_conv_factor)
    };
    let p_scale = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(1.0, |p| p.value * p.unit_conv_factor)
    };

    let spec_res: Result<ProjectionSpec, crate::ProjError> = match method_code {
        "1024" => WebMercator::new(ell, p_rad("8802"), p_m("8806"), p_m("8807"))
            .map(ProjectionSpec::WebMercator),
        "9841" | "9804" | "1026" => Mercator::new_1sp(
            ell,
            p_rad("8802"),
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::Mercator),
        "9805" => Mercator::new_2sp(ell, p_rad("8802"), p_rad("8823"), p_m("8806"), p_m("8807"))
            .map(ProjectionSpec::Mercator),
        "9807" => TransverseMercator::new(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::TransverseMercator),
        "9808" => TransverseMercatorSouthOrientated::new(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::TransverseMercatorSouthOrientated),
        "9801" => LambertConformalConic::new_1sp(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::LambertConformalConic),
        "1102" => LambertConformalConic::new_1sp_variant_b(
            ell,
            p_rad("8801"),
            p_scale("8805"),
            p_rad("8822"),
            p_rad("8821"),
            p_m("8826"),
            p_m("8827"),
        )
        .map(ProjectionSpec::LambertConformalConic),
        "9802" => LambertConformalConic::new_2sp(
            ell,
            p_rad("8822"),
            p_rad("8821"),
            p_rad("8823"),
            p_rad("8824"),
            p_m("8826"),
            p_m("8827"),
        )
        .map(ProjectionSpec::LambertConformalConic),
        "9803" => LambertConformalConic::new_belgium(
            ell,
            p_rad("8822"),
            p_rad("8821"),
            p_rad("8823"),
            p_rad("8824"),
            p_m("8826"),
            p_m("8827"),
        )
        .map(ProjectionSpec::LambertConformalConic),
        "9809" => ObliqueStereographic::new(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::ObliqueStereographic),
        "9810" => PolarStereographic::new_variant_a(
            ell,
            p_rad("8802"),
            p_rad("8801") >= 0.0,
            p_scale("8805"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::PolarStereographic),
        "9829" => PolarStereographic::new_variant_b(
            ell,
            p_rad("8833"),
            p_rad("8832"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::PolarStereographic),
        "9830" => PolarStereographic::new_variant_c(
            ell,
            p_rad("8833"),
            p_rad("8832"),
            p_m("8826"),
            p_m("8827"),
        )
        .map(ProjectionSpec::PolarStereographic),
        "9822" => AlbersEqualArea::new(
            ell,
            p_rad("8822"),
            p_rad("8821"),
            p_rad("8823"),
            p_rad("8824"),
            p_m("8826"),
            p_m("8827"),
        )
        .map(ProjectionSpec::AlbersEqualArea),
        "9820" | "1027" | "9821" => LambertAzimuthalEqualArea::new(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::LambertAzimuthalEqualArea),
        "9835" | "9834" => {
            CylindricalEqualArea::new(ell, p_rad("8802"), p_rad("8823"), p_m("8806"), p_m("8807"))
                .map(ProjectionSpec::CylindricalEqualArea)
        }
        "9818" => Polyconic::new(ell, p_rad("8802"), p_rad("8801"), p_m("8806"), p_m("8807"))
            .map(ProjectionSpec::Polyconic),
        "9806" => CassiniSoldner::new(ell, p_rad("8802"), p_rad("8801"), p_m("8806"), p_m("8807"))
            .map(ProjectionSpec::CassiniSoldner),
        "1028" | "1029" | "9823" | "9842" => Equirectangular::new(
            ell,
            p_rad("8802"),
            p_rad("8801"),
            p_rad("8823"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::Equirectangular),
        "9811" => {
            NewZealandMapGrid::new(ell, p_rad("8802"), p_rad("8801"), p_m("8806"), p_m("8807"))
                .map(ProjectionSpec::NewZealandMapGrid)
        }
        "9812" | "9815" => {
            let no_uoff = method_code == "9812";
            let (fe, fn_) = if no_uoff {
                (p_m("8806"), p_m("8807"))
            } else {
                (p_m("8816"), p_m("8817"))
            };
            ObliqueMercator::new_azimuth(
                ell,
                p_rad("8812"),
                p_rad("8811"),
                p_rad("8813"),
                p_rad_opt("8814"),
                p_scale("8815"),
                fe,
                fn_,
                no_uoff,
                false,
            )
            .map(ProjectionSpec::ObliqueMercator)
        }
        "9813" => Laborde::new(
            ell,
            p_rad("8812"),
            p_rad("8811"),
            p_rad("8813"),
            p_scale("8815"),
            p_m("8806"),
            p_m("8807"),
        )
        .map(ProjectionSpec::Laborde),
        "1125" => {
            AzimuthalEquidistant::new(ell, p_rad("8802"), p_rad("8801"), p_m("8806"), p_m("8807"))
                .map(ProjectionSpec::AzimuthalEquidistant)
        }
        "9840" => Orthographic::new(ell, p_rad("8802"), p_rad("8801"), p_m("8806"), p_m("8807"))
            .map(ProjectionSpec::Orthographic),
        _ => {
            return Err(ProjLiteError::Unsupported(format!(
                "unsupported EPSG conversion method '{method_code}'"
            )));
        }
    };
    Ok(spec_res?)
}

/// Inspect object type (`proj_get_type`).
#[must_use]
pub fn proj_get_type(obj: &ProjObject) -> PjType {
    match &*obj.0 {
        ProjObjectInner::Ellipsoid(_) => PjType::Ellipsoid,
        ProjObjectInner::PrimeMeridian(_) => PjType::PrimeMeridian,
        ProjObjectInner::Datum(d) => {
            if d.is_ensemble {
                PjType::DatumEnsemble
            } else {
                PjType::GeodeticReferenceFrame
            }
        }
        ProjObjectInner::VerticalDatum(_) => PjType::VerticalReferenceFrame,
        ProjObjectInner::GeodeticCrs(g) => g.pj_type,
        ProjObjectInner::ProjectedCrs(_) => PjType::ProjectedCrs,
        ProjObjectInner::VerticalCrs(_) => PjType::VerticalCrs,
        ProjObjectInner::CompoundCrs(_) => PjType::CompoundCrs,
        ProjObjectInner::Conversion(_) => PjType::Conversion,
        ProjObjectInner::Custom(c) => c.pj_type,
    }
}

/// Inspect object name (`proj_get_name`).
#[must_use]
pub fn proj_get_name(obj: &ProjObject) -> Option<&str> {
    Some(match &*obj.0 {
        ProjObjectInner::Ellipsoid(e) => &e.name,
        ProjObjectInner::PrimeMeridian(p) => &p.name,
        ProjObjectInner::Datum(d) => &d.name,
        ProjObjectInner::VerticalDatum(v) => &v.name,
        ProjObjectInner::GeodeticCrs(g) => &g.name,
        ProjObjectInner::ProjectedCrs(p) => &p.name,
        ProjObjectInner::VerticalCrs(v) => &v.name,
        ProjObjectInner::CompoundCrs(c) => &c.name,
        ProjObjectInner::Conversion(c) => &c.name,
        ProjObjectInner::Custom(c) => &c.name,
    })
}

/// Inspect authority name at identifier `index` (`proj_get_id_auth_name`).
#[must_use]
pub fn proj_get_id_auth_name(obj: &ProjObject, index: usize) -> Option<&str> {
    if index != 0 {
        return None;
    }
    let auth = match &*obj.0 {
        ProjObjectInner::Ellipsoid(e) => &e.auth_name,
        ProjObjectInner::PrimeMeridian(p) => &p.auth_name,
        ProjObjectInner::Datum(d) => &d.auth_name,
        ProjObjectInner::VerticalDatum(v) => &v.auth_name,
        ProjObjectInner::GeodeticCrs(g) => &g.auth_name,
        ProjObjectInner::ProjectedCrs(p) => &p.auth_name,
        ProjObjectInner::VerticalCrs(v) => &v.auth_name,
        ProjObjectInner::CompoundCrs(c) => &c.auth_name,
        ProjObjectInner::Conversion(c) => &c.auth_name,
        ProjObjectInner::Custom(c) => return c.auth_name.as_deref(),
    };
    (!auth.is_empty()).then_some(auth.as_str())
}

/// Inspect authority code at identifier `index` (`proj_get_id_code`).
#[must_use]
pub fn proj_get_id_code(obj: &ProjObject, index: usize) -> Option<&str> {
    if index != 0 {
        return None;
    }
    let code = match &*obj.0 {
        ProjObjectInner::Ellipsoid(e) => &e.code,
        ProjObjectInner::PrimeMeridian(p) => &p.code,
        ProjObjectInner::Datum(d) => &d.code,
        ProjObjectInner::VerticalDatum(v) => &v.code,
        ProjObjectInner::GeodeticCrs(g) => &g.code,
        ProjObjectInner::ProjectedCrs(p) => &p.code,
        ProjObjectInner::VerticalCrs(v) => &v.code,
        ProjObjectInner::CompoundCrs(c) => &c.code,
        ProjObjectInner::Conversion(c) => &c.code,
        ProjObjectInner::Custom(c) => return c.code.as_deref(),
    };
    (!code.is_empty()).then_some(code.as_str())
}

/// Return `true` if the object is flagged deprecated (`proj_is_deprecated`).
#[must_use]
pub fn proj_is_deprecated(obj: &ProjObject) -> bool {
    match &*obj.0 {
        ProjObjectInner::Datum(d) => d.deprecated,
        ProjObjectInner::VerticalDatum(v) => v.deprecated,
        ProjObjectInner::GeodeticCrs(g) => g.deprecated,
        ProjObjectInner::ProjectedCrs(p) => p.deprecated,
        ProjObjectInner::VerticalCrs(v) => v.deprecated,
        ProjObjectInner::CompoundCrs(c) => c.deprecated,
        ProjObjectInner::Conversion(c) => c.db.deprecated,
        ProjObjectInner::Custom(c) => c.deprecated,
        _ => false,
    }
}

/// Resolve non-deprecated replacements for a deprecated object (`proj_get_non_deprecated`).
pub fn proj_get_non_deprecated(
    ctx: &ProjContext,
    obj: &ProjObject,
) -> Result<Vec<ProjObject>, ProjLiteError> {
    if !proj_is_deprecated(obj) {
        return Ok(vec![obj.clone()]);
    }
    let (Some(table), Some(auth), Some(code)) = (
        obj.table_name(),
        proj_get_id_auth_name(obj, 0),
        proj_get_id_code(obj, 0),
    ) else {
        return Ok(Vec::new());
    };
    if let Some(ref db) = ctx.db {
        if let Some(dep) = db.get_deprecation(table, auth, code)? {
            return resolve_replacement(ctx, &dep.replacement_auth_name, &dep.replacement_code);
        }
        return Ok(Vec::new());
    }
    if ctx.fallback_enabled
        && let Some(dep) = registry::lookup_deprecation(auth, code)
    {
        return resolve_replacement(ctx, &dep.replacement_auth_name, &dep.replacement_code);
    }
    Ok(Vec::new())
}

fn resolve_replacement(
    ctx: &ProjContext,
    auth: &str,
    code: &str,
) -> Result<Vec<ProjObject>, ProjLiteError> {
    Ok(vec![resolve_any_crs(ctx, auth, code)?])
}

/// Check whether a CRS is derived (`ProjectedCrs`, `proj_crs_is_derived`).
#[must_use]
pub fn proj_crs_is_derived(crs: &ProjObject) -> bool {
    matches!(&*crs.0, ProjObjectInner::ProjectedCrs(_))
        || matches!(&*crs.0, ProjObjectInner::Custom(c) if matches!(c.kind, CustomKind::Projected(_)))
}

fn unwrap_horiz(mut obj: &ProjObject) -> &ProjObject {
    while let ProjObjectInner::CompoundCrs(c) = &*obj.0 {
        obj = &c.horiz;
    }
    obj
}

fn custom_datum(c: &ResolvedCustomCrs) -> ResolvedDatum {
    if let Some(ref bg) = c.base_geog {
        return bg.datum.clone();
    }
    ResolvedDatum {
        auth_name: String::new(),
        code: String::new(),
        name: c.datum_name.clone(),
        is_ensemble: false,
        deprecated: false,
        ellipsoid: c.ellipsoid.clone(),
        pm: c.pm.clone(),
    }
}

/// Extract base geodetic CRS (`proj_crs_get_geodetic_crs`).
pub fn proj_crs_get_geodetic_crs(
    _ctx: &ProjContext,
    crs: &ProjObject,
) -> Result<ProjObject, ProjLiteError> {
    match &*unwrap_horiz(crs).0 {
        ProjObjectInner::GeodeticCrs(g) => {
            Ok(ProjObject::new(ProjObjectInner::GeodeticCrs(g.clone())))
        }
        ProjObjectInner::ProjectedCrs(p) => Ok(ProjObject::new(ProjObjectInner::GeodeticCrs(
            p.base_geog.clone(),
        ))),
        ProjObjectInner::Custom(c) => {
            if let Some(ref bg) = c.base_geog {
                return Ok(ProjObject::new(ProjObjectInner::GeodeticCrs(bg.clone())));
            }
            Ok(ProjObject::new(ProjObjectInner::Custom(Box::new(
                ResolvedCustomCrs {
                    name: c.name.clone(),
                    auth_name: None,
                    code: None,
                    pj_type: PjType::Geographic2dCrs,
                    kind: CustomKind::Geographic,
                    datum_name: c.datum_name.clone(),
                    ellipsoid: c.ellipsoid.clone(),
                    pm: c.pm.clone(),
                    helmert: c.helmert,
                    no_datum_shift: c.no_datum_shift,
                    linear_unit: LinearUnit::meter(),
                    vertical_unit: c.vertical_unit,
                    axis_order: c.axis_order,
                    cs: ProjCoordinateSystem {
                        auth_name: String::new(),
                        code: String::new(),
                        cs_type: PjCoordinateSystemType::Ellipsoidal,
                        axes: deg_axes_from_order(AxisOrder::enu()),
                    },
                    conversion: None,
                    deprecated: false,
                    table_name: None,
                    base_geog: None,
                },
            ))))
        }
        _ => Err(ProjLiteError::InvalidArgument(
            "object does not have a base geodetic CRS".to_owned(),
        )),
    }
}

/// Extract datum if the CRS references a non-ensemble single CRS datum (`proj_crs_get_datum`).
/// Returns `None` for datum ensembles (`EPSG:4326`) and compound CRSs (`EPSG:5498`), matching `libproj`.
#[must_use]
pub fn proj_crs_get_datum(_ctx: &ProjContext, crs: &ProjObject) -> Option<ProjObject> {
    match &*crs.0 {
        ProjObjectInner::GeodeticCrs(g) if !g.datum.is_ensemble => {
            Some(ProjObject::new(ProjObjectInner::Datum(g.datum.clone())))
        }
        ProjObjectInner::ProjectedCrs(p) if !p.base_geog.datum.is_ensemble => Some(
            ProjObject::new(ProjObjectInner::Datum(p.base_geog.datum.clone())),
        ),
        ProjObjectInner::VerticalCrs(v) if v.datum.ensemble_accuracy.is_none() => Some(
            ProjObject::new(ProjObjectInner::VerticalDatum(v.datum.clone())),
        ),
        ProjObjectInner::Custom(c) => {
            Some(ProjObject::new(ProjObjectInner::Datum(custom_datum(c))))
        }
        _ => None,
    }
}

/// Extract datum ensemble if present (`proj_crs_get_datum_ensemble`).
#[must_use]
pub fn proj_crs_get_datum_ensemble(ctx: &ProjContext, crs: &ProjObject) -> Option<ProjObject> {
    let raw_datum = match &*crs.0 {
        ProjObjectInner::GeodeticCrs(g) if g.datum.is_ensemble => Some(&g.datum),
        ProjObjectInner::ProjectedCrs(p) if p.base_geog.datum.is_ensemble => {
            Some(&p.base_geog.datum)
        }
        _ => None,
    }?;
    // Re-resolve without stripping `" ensemble"` suffix for `DatumEnsemble` view.
    let unstripped = build_datum(ctx, &raw_datum.auth_name, &raw_datum.code, false).ok()?;
    Some(ProjObject::new(ProjObjectInner::Datum(unstripped)))
}

/// Extract datum forcing conversion of datum ensembles into a datum name without `" ensemble"`
/// (`proj_crs_get_datum_forced`). Returns an error on `CompoundCrs` ("Object is not a `SingleCRS`").
pub fn proj_crs_get_datum_forced(
    _ctx: &ProjContext,
    crs: &ProjObject,
) -> Result<ProjObject, ProjLiteError> {
    match &*crs.0 {
        ProjObjectInner::GeodeticCrs(g) => {
            Ok(ProjObject::new(ProjObjectInner::Datum(g.datum.clone())))
        }
        ProjObjectInner::ProjectedCrs(p) => Ok(ProjObject::new(ProjObjectInner::Datum(
            p.base_geog.datum.clone(),
        ))),
        ProjObjectInner::VerticalCrs(v) => Ok(ProjObject::new(ProjObjectInner::VerticalDatum(
            v.datum.clone(),
        ))),
        ProjObjectInner::Custom(c) => Ok(ProjObject::new(ProjObjectInner::Datum(custom_datum(c)))),
        _ => Err(ProjLiteError::InvalidArgument(
            "object is not a SingleCRS or has no datum".to_owned(),
        )),
    }
}

/// Extract sub-CRS from a compound CRS (`proj_crs_get_sub_crs`, `index` `0` = horizontal, `1` = vertical).
#[must_use]
pub fn proj_crs_get_sub_crs(crs: &ProjObject, index: usize) -> Option<ProjObject> {
    let ProjObjectInner::CompoundCrs(c) = &*crs.0 else {
        return None;
    };
    match index {
        0 => Some((*c.horiz).clone()),
        1 => Some(ProjObject::new(ProjObjectInner::VerticalCrs(
            c.vert.clone(),
        ))),
        _ => None,
    }
}

/// Extract ellipsoid from a CRS or datum (`proj_get_ellipsoid`).
pub fn proj_get_ellipsoid(
    _ctx: &ProjContext,
    obj: &ProjObject,
) -> Result<ProjObject, ProjLiteError> {
    let ell = match &*unwrap_horiz(obj).0 {
        ProjObjectInner::Ellipsoid(e) => e.clone(),
        ProjObjectInner::Datum(d) => d.ellipsoid.clone(),
        ProjObjectInner::GeodeticCrs(g) => g.datum.ellipsoid.clone(),
        ProjObjectInner::ProjectedCrs(p) => p.base_geog.datum.ellipsoid.clone(),
        ProjObjectInner::Custom(c) => c.ellipsoid.clone(),
        _ => {
            return Err(ProjLiteError::InvalidArgument(
                "object does not have an ellipsoid".to_owned(),
            ));
        }
    };
    Ok(ProjObject::new(ProjObjectInner::Ellipsoid(ell)))
}

/// Read ellipsoid parameters (`proj_ellipsoid_get_parameters`).
pub fn proj_ellipsoid_get_parameters(
    _ctx: &ProjContext,
    obj: &ProjObject,
) -> Result<ProjEllipsoidInfo, ProjLiteError> {
    let ProjObjectInner::Ellipsoid(e) = &*obj.0 else {
        return Err(ProjLiteError::InvalidArgument(
            "expected Ellipsoid object".to_owned(),
        ));
    };
    Ok(e.info)
}

/// Extract prime meridian from a CRS or datum (`proj_get_prime_meridian`).
pub fn proj_get_prime_meridian(
    _ctx: &ProjContext,
    obj: &ProjObject,
) -> Result<ProjObject, ProjLiteError> {
    let pm = match &*unwrap_horiz(obj).0 {
        ProjObjectInner::PrimeMeridian(p) => p.clone(),
        ProjObjectInner::Datum(d) => d.pm.clone(),
        ProjObjectInner::GeodeticCrs(g) => g.datum.pm.clone(),
        ProjObjectInner::ProjectedCrs(p) => p.base_geog.datum.pm.clone(),
        ProjObjectInner::Custom(c) => c.pm.clone(),
        _ => {
            return Err(ProjLiteError::InvalidArgument(
                "object does not have a prime meridian".to_owned(),
            ));
        }
    };
    Ok(ProjObject::new(ProjObjectInner::PrimeMeridian(pm)))
}

/// Read prime meridian parameters (`proj_prime_meridian_get_parameters`).
pub fn proj_prime_meridian_get_parameters(
    _ctx: &ProjContext,
    obj: &ProjObject,
) -> Result<ProjPrimeMeridianInfo, ProjLiteError> {
    let ProjObjectInner::PrimeMeridian(p) = &*obj.0 else {
        return Err(ProjLiteError::InvalidArgument(
            "expected PrimeMeridian object".to_owned(),
        ));
    };
    Ok(p.info.clone())
}

/// Extract coordinate system descriptor (`proj_crs_get_coordinate_system`).
pub fn proj_crs_get_coordinate_system(
    _ctx: &ProjContext,
    crs: &ProjObject,
) -> Result<ProjCoordinateSystem, ProjLiteError> {
    Ok(match &*crs.0 {
        ProjObjectInner::GeodeticCrs(g) => g.cs.clone(),
        ProjObjectInner::ProjectedCrs(p) => p.cs.clone(),
        ProjObjectInner::VerticalCrs(v) => v.cs.clone(),
        ProjObjectInner::Custom(c) => c.cs.clone(),
        _ => {
            return Err(ProjLiteError::InvalidArgument(
                "object is not a SingleCRS or has no coordinate system".to_owned(),
            ));
        }
    })
}

/// Inspect coordinate system type (`proj_cs_get_type`).
#[must_use]
pub const fn proj_cs_get_type(
    _ctx: &ProjContext,
    cs: &ProjCoordinateSystem,
) -> PjCoordinateSystemType {
    cs.cs_type
}

/// Count axes in a coordinate system (`proj_cs_get_axis_count`).
#[must_use]
pub const fn proj_cs_get_axis_count(_ctx: &ProjContext, cs: &ProjCoordinateSystem) -> usize {
    cs.axes.len()
}

/// Inspect axis info by zero-based index (`proj_cs_get_axis_info`).
pub fn proj_cs_get_axis_info(
    _ctx: &ProjContext,
    cs: &ProjCoordinateSystem,
    index: usize,
) -> Result<ProjAxisInfo, ProjLiteError> {
    cs.axes.get(index).cloned().ok_or_else(|| {
        ProjLiteError::InvalidArgument(format!(
            "axis index {index} out of bounds (len={})",
            cs.axes.len()
        ))
    })
}

/// Query unit-of-measure info (`proj_uom_get_info_from_database`).
/// Rejects sexagesimal units without a scalar conversion factor, matching `libproj`.
pub fn proj_uom_get_info_from_database(
    ctx: &ProjContext,
    auth_name: &str,
    code: &str,
) -> Result<ProjUnitInfo, ProjLiteError> {
    let uom = ctx.resolve_uom(auth_name, code)?;
    let conv_factor = uom.conv_factor.ok_or_else(|| {
        ProjLiteError::Unsupported(format!(
            "UOM {auth_name}:{code} ('{}') has no scalar conversion factor",
            uom.name
        ))
    })?;
    Ok(ProjUnitInfo {
        auth_name: uom.auth_name,
        code: uom.code,
        name: uom.name,
        conv_factor,
        category: uom.category.as_proj_str().to_owned(),
    })
}

/// Extract the deriving conversion of a projected CRS (`proj_crs_get_coordoperation`).
pub fn proj_crs_get_coordoperation(
    _ctx: &ProjContext,
    crs: &ProjObject,
) -> Result<ProjObject, ProjLiteError> {
    match &*crs.0 {
        ProjObjectInner::ProjectedCrs(p) => Ok(ProjObject::new(ProjObjectInner::Conversion(
            p.conversion.clone(),
        ))),
        ProjObjectInner::Custom(c) => c
            .conversion
            .as_ref()
            .map(|conv| ProjObject::new(ProjObjectInner::Conversion(conv.clone())))
            .ok_or_else(|| ProjLiteError::InvalidArgument("CRS has no conversion".to_owned())),
        _ => Err(ProjLiteError::InvalidArgument(
            "expected ProjectedCrs object".to_owned(),
        )),
    }
}

/// Inspect conversion method metadata (`proj_coordoperation_get_method_info`).
pub fn proj_coordoperation_get_method_info(
    _ctx: &ProjContext,
    op: &ProjObject,
) -> Result<ProjMethodInfo, ProjLiteError> {
    let ProjObjectInner::Conversion(c) = &*op.0 else {
        return Err(ProjLiteError::InvalidArgument(
            "expected Conversion object".to_owned(),
        ));
    };
    Ok(ProjMethodInfo {
        method_name: c.method_name.clone(),
        method_auth_name: c.method_auth_name.clone(),
        method_code: c.method_code.clone(),
    })
}

/// Count parameters on a conversion operation (`proj_coordoperation_get_param_count`).
#[must_use]
pub fn proj_coordoperation_get_param_count(_ctx: &ProjContext, op: &ProjObject) -> usize {
    match &*op.0 {
        ProjObjectInner::Conversion(c) => c.params.len(),
        _ => 0,
    }
}

/// Read a conversion parameter by zero-based index (`proj_coordoperation_get_param`).
pub fn proj_coordoperation_get_param(
    _ctx: &ProjContext,
    op: &ProjObject,
    index: usize,
) -> Result<ProjParamInfo, ProjLiteError> {
    let ProjObjectInner::Conversion(c) = &*op.0 else {
        return Err(ProjLiteError::InvalidArgument(
            "expected Conversion object".to_owned(),
        ));
    };
    c.params.get(index).cloned().ok_or_else(|| {
        ProjLiteError::InvalidArgument(format!(
            "parameter index {index} out of bounds (len={})",
            c.params.len()
        ))
    })
}

// ============================================================================
// Coordinate transformation pipeline (`proj_create_crs_to_crs` + `proj_trans`)
// ============================================================================

#[derive(Debug, Clone)]
enum EndpointKind {
    Geographic {
        pm: PrimeMeridian,
        angle_to_rad: f64,
        sexagesimal_dms: bool,
    },
    Geocentric {
        linear_to_meter: f64,
    },
    Projected {
        projection: Box<ProjectionSpec>,
        pm: PrimeMeridian,
        linear_to_meter: f64,
    },
    VerticalOnly {
        linear_to_meter: f64,
        downward: bool,
    },
}

#[derive(Debug, Clone)]
struct CrsEndpoint {
    crs_key: Option<(&'static str, String, String)>,
    datum_key: Option<(String, String)>,
    geog_key: Option<(String, String)>,
    ellipsoid: Ellipsoid,
    axis_order: AxisOrder,
    kind: EndpointKind,
    vertical_to_meter: f64,
    vertical_down: bool,
    explicit_helmert: Option<HelmertParams>,
    no_datum_shift: bool,
}

#[derive(Debug, Clone, Copy)]
struct DirectedHelmert {
    params: HelmertParams,
    inverse: bool,
}

impl DirectedHelmert {
    const fn identity() -> Self {
        Self {
            params: HelmertParams::Identity,
            inverse: false,
        }
    }

    const fn fwd(params: HelmertParams) -> Self {
        Self {
            params,
            inverse: false,
        }
    }

    const fn inv(params: HelmertParams) -> Self {
        Self {
            params,
            inverse: true,
        }
    }

    const fn flipped(self) -> Self {
        Self {
            params: self.params,
            inverse: !self.inverse,
        }
    }

    fn apply(self, x: f64, y: f64, z: f64) -> Result<(f64, f64, f64), ProjError> {
        if self.inverse {
            self.params.inverse(x, y, z)
        } else {
            self.params.forward(x, y, z)
        }
    }
}

#[derive(Debug, Clone)]
enum DatumBridge {
    SameDatum,
    Single(DirectedHelmert),
    ViaWgs84 {
        src_to_wgs84: DirectedHelmert,
        wgs84_to_dst: DirectedHelmert,
    },
}

/// Compiled coordinate transformation pipeline between two CRSs (`PJ*` from `proj_create_crs_to_crs`).
#[derive(Debug, Clone)]
pub struct ProjPipeline {
    src: CrsEndpoint,
    dst: CrsEndpoint,
    bridge: DatumBridge,
    bridge_inv: DatumBridge,
}

impl CrsEndpoint {
    fn from_object(obj: &ProjObject) -> Result<Self, ProjLiteError> {
        match &*obj.0 {
            ProjObjectInner::GeodeticCrs(g) => Ok(Self::from_geodetic(g)),
            ProjObjectInner::ProjectedCrs(p) => {
                let mut axis_order = axis_order_from_cs(&p.cs);
                if p.conversion.method_code == "9808" && axis_order == AxisOrder::wsu() {
                    // `TransverseMercatorSouthOrientated` emits West/South coordinates directly.
                    axis_order = AxisOrder::enu();
                }
                let linear_to_meter = p.cs.axes.first().map_or(1.0, |a| a.unit_conv_factor);
                let datum = &p.base_geog.datum;
                Ok(Self {
                    crs_key: Some(("projected_crs", p.auth_name.clone(), p.code.clone())),
                    datum_key: Some((datum.auth_name.clone(), datum.code.clone())),
                    geog_key: Some((p.base_geog.auth_name.clone(), p.base_geog.code.clone())),
                    ellipsoid: datum.ellipsoid.math,
                    axis_order,
                    kind: EndpointKind::Projected {
                        projection: Box::new(p.projection),
                        pm: datum.pm.math,
                        linear_to_meter,
                    },
                    vertical_to_meter: 1.0,
                    vertical_down: false,
                    explicit_helmert: None,
                    no_datum_shift: p.conversion.method_code == "9841",
                })
            }
            ProjObjectInner::VerticalCrs(v) => {
                let (linear_to_meter, downward) = vertical_metrics(&v.cs);
                Ok(Self {
                    crs_key: None,
                    datum_key: None,
                    geog_key: None,
                    ellipsoid: Ellipsoid::wgs84(),
                    axis_order: AxisOrder::enu(),
                    kind: EndpointKind::VerticalOnly {
                        linear_to_meter,
                        downward,
                    },
                    vertical_to_meter: linear_to_meter,
                    vertical_down: downward,
                    explicit_helmert: None,
                    no_datum_shift: true,
                })
            }
            ProjObjectInner::CompoundCrs(c) => {
                let mut base = Self::from_object(&c.horiz)?;
                let (vertical_to_meter, vertical_down) = vertical_metrics(&c.vert.cs);
                base.vertical_to_meter = vertical_to_meter;
                base.vertical_down = vertical_down;
                Ok(base)
            }
            ProjObjectInner::Custom(c) => Ok(Self {
                crs_key: None,
                datum_key: None,
                geog_key: None,
                ellipsoid: c.ellipsoid.math,
                axis_order: c.axis_order,
                kind: match &c.kind {
                    CustomKind::Geographic => EndpointKind::Geographic {
                        pm: c.pm.math,
                        angle_to_rad: DEG_TO_RAD,
                        sexagesimal_dms: false,
                    },
                    CustomKind::Geocentric => EndpointKind::Geocentric {
                        linear_to_meter: c.linear_unit.to_meter(),
                    },
                    CustomKind::Projected(spec) => EndpointKind::Projected {
                        projection: spec.clone(),
                        pm: c.pm.math,
                        linear_to_meter: c.linear_unit.to_meter(),
                    },
                },
                vertical_to_meter: c.vertical_unit.to_meter(),
                vertical_down: false,
                explicit_helmert: Some(c.helmert),
                no_datum_shift: c.no_datum_shift,
            }),
            _ => Err(ProjLiteError::InvalidArgument(
                "object cannot be used as a CRS pipeline endpoint".to_owned(),
            )),
        }
    }

    fn from_geodetic(g: &ResolvedGeodeticCrs) -> Self {
        let axis_order = axis_order_from_cs(&g.cs);
        let first_axis = g.cs.axes.first();
        let kind = if g.pj_type == PjType::GeocentricCrs {
            EndpointKind::Geocentric {
                linear_to_meter: first_axis.map_or(1.0, |a| a.unit_conv_factor),
            }
        } else {
            let angle_to_rad = first_axis.map_or(DEG_TO_RAD, |a| a.unit_conv_factor);
            let sexagesimal_dms =
                first_axis.is_some_and(|a| is_sexagesimal_uom(&a.unit_auth_name, &a.unit_code));
            EndpointKind::Geographic {
                pm: g.datum.pm.math,
                angle_to_rad,
                sexagesimal_dms,
            }
        };
        let vertical_to_meter = if g.pj_type == PjType::Geographic3dCrs {
            g.cs.axes.get(2).map_or(1.0, |a| a.unit_conv_factor)
        } else {
            1.0
        };
        Self {
            crs_key: Some(("geodetic_crs", g.auth_name.clone(), g.code.clone())),
            datum_key: Some((g.datum.auth_name.clone(), g.datum.code.clone())),
            geog_key: Some((g.auth_name.clone(), g.code.clone())),
            ellipsoid: g.datum.ellipsoid.math,
            axis_order,
            kind,
            vertical_to_meter,
            vertical_down: false,
            explicit_helmert: None,
            no_datum_shift: false,
        }
    }

    fn normalize_xy_axes(&mut self) {
        if !matches!(self.kind, EndpointKind::Geocentric { .. }) {
            self.axis_order = AxisOrder::enu();
        }
    }
}

fn axis_order_from_cs(cs: &ProjCoordinateSystem) -> AxisOrder {
    if cs.axes.len() >= 2 {
        let d0 = cs.axes[0].direction.to_ascii_lowercase();
        let d1 = cs.axes[1].direction.to_ascii_lowercase();
        if (d0 == "north" || d0 == "south") && (d1 == "east" || d1 == "west") {
            return AxisOrder::neu();
        }
        if d0 == "west" && d1 == "south" {
            return AxisOrder::wsu();
        }
    }
    AxisOrder::enu()
}

/// Create a coordinate transformation pipeline between two CRS strings (`proj_create_crs_to_crs`).
pub fn proj_create_crs_to_crs(
    ctx: &ProjContext,
    source_crs: &str,
    target_crs: &str,
    area: Option<&ProjArea>,
) -> Result<ProjPipeline, ProjLiteError> {
    let src_obj = proj_create(ctx, source_crs)?;
    let dst_obj = proj_create(ctx, target_crs)?;
    proj_create_crs_to_crs_from_pj(ctx, &src_obj, &dst_obj, area)
}

/// Create a coordinate transformation pipeline from two resolved [`ProjObject`] CRSs
/// (`proj_create_crs_to_crs_from_pj`).
pub fn proj_create_crs_to_crs_from_pj(
    ctx: &ProjContext,
    source_crs: &ProjObject,
    target_crs: &ProjObject,
    area: Option<&ProjArea>,
) -> Result<ProjPipeline, ProjLiteError> {
    let src = CrsEndpoint::from_object(source_crs)?;
    let dst = CrsEndpoint::from_object(target_crs)?;
    let bridge = build_datum_bridge(ctx, &src, &dst, area)?;
    let bridge_inv = invert_bridge(&bridge);
    Ok(ProjPipeline {
        src,
        dst,
        bridge,
        bridge_inv,
    })
}

/// Swap horizontal coordinate axes so both input and output use `(lon/easting, lat/northing)`
/// visualization order (`proj_normalize_for_visualization`).
#[must_use]
pub fn proj_normalize_for_visualization(_ctx: &ProjContext, op: &ProjPipeline) -> ProjPipeline {
    let mut normalized = op.clone();
    normalized.src.normalize_xy_axes();
    normalized.dst.normalize_xy_axes();
    normalized
}

fn build_datum_bridge(
    ctx: &ProjContext,
    src: &CrsEndpoint,
    dst: &CrsEndpoint,
    area: Option<&ProjArea>,
) -> Result<DatumBridge, ProjLiteError> {
    if let (Some(sk), Some(dk)) = (&src.datum_key, &dst.datum_key)
        && !sk.1.is_empty()
        && sk == dk
    {
        return Ok(DatumBridge::SameDatum);
    }
    if let Some(sh) = src.explicit_helmert
        && let Some(dh) = dst.explicit_helmert
    {
        if src.no_datum_shift || dst.no_datum_shift {
            return Ok(DatumBridge::SameDatum);
        }
        return Ok(DatumBridge::ViaWgs84 {
            src_to_wgs84: DirectedHelmert::fwd(sh),
            wgs84_to_dst: DirectedHelmert::inv(dh),
        });
    }
    let aoi = resolve_bridge_aoi(ctx, src.crs_key.as_ref(), dst.crs_key.as_ref(), area)?;
    if let (Some((sa, sc)), Some((da, dc))) = (&src.geog_key, &dst.geog_key)
        && let Some(dh) = find_best_directed_helmert(ctx, sa, sc, da, dc, aoi.as_deref())?
    {
        return Ok(DatumBridge::Single(dh));
    }
    let src_to_wgs84 = match &src.geog_key {
        Some((sa, sc)) if sa == "EPSG" && (sc == "4326" || sc == "4978" || sc == "4979") => {
            DirectedHelmert::identity()
        }
        Some((sa, sc)) => find_wgs84_shift(ctx, sa, sc, aoi.as_deref())?,
        None => src
            .explicit_helmert
            .map_or_else(DirectedHelmert::identity, DirectedHelmert::fwd),
    };
    let dst_to_wgs84 = match &dst.geog_key {
        Some((da, dc)) if da == "EPSG" && (dc == "4326" || dc == "4978" || dc == "4979") => {
            DirectedHelmert::identity()
        }
        Some((da, dc)) => find_wgs84_shift(ctx, da, dc, aoi.as_deref())?,
        None => dst
            .explicit_helmert
            .map_or_else(DirectedHelmert::identity, DirectedHelmert::fwd),
    };
    if src_to_wgs84.params.is_identity()
        && dst_to_wgs84.params.is_identity()
        && (src.ellipsoid == dst.ellipsoid || src.no_datum_shift || dst.no_datum_shift)
    {
        return Ok(DatumBridge::SameDatum);
    }
    Ok(DatumBridge::ViaWgs84 {
        src_to_wgs84,
        wgs84_to_dst: dst_to_wgs84.flipped(),
    })
}

fn find_wgs84_shift(
    ctx: &ProjContext,
    auth: &str,
    code: &str,
    aoi: Option<&[AoiBox]>,
) -> Result<DirectedHelmert, ProjLiteError> {
    if (auth == "OGC" && code == "CRS84")
        || (auth == "EPSG" && (code == "4326" || code == "4978" || code == "4979"))
    {
        return Ok(DirectedHelmert::identity());
    }
    if let Some(dh) = find_best_directed_helmert(ctx, auth, code, "EPSG", "4326", aoi)? {
        return Ok(dh);
    }
    // Check Greenwich equivalent datum (e.g. NTF Paris 4807 -> NTF 4275 -> WGS 84 4326,
    // Monte Mario Rome 4806 -> 4265 -> 4326, etc. via EPSG 9601 Longitude rotation).
    if let Some(ref db) = ctx.db
        && let Ok(Some(geog)) = ctx.resolve_geodetic_crs_db(auth, code)
        && let (Some(da), Some(dc)) = (geog.datum_auth_name, geog.datum_code)
        && let Ok(Some(datum)) = db.get_geodetic_datum(&da, &dc)
        && datum.prime_meridian_code != "8901"
    {
        let mut hubs = db.find_greenwich_hubs(auth, code)?;
        if hubs.is_empty() && auth.eq_ignore_ascii_case("EPSG") && code == "4807" {
            hubs.push(("EPSG".to_owned(), "4275".to_owned()));
        }
        for (ha, hc) in hubs {
            if let Some(dh) = find_best_directed_helmert(ctx, &ha, &hc, "EPSG", "4326", aoi)? {
                return Ok(dh);
            }
        }
    }
    Ok(DirectedHelmert::identity())
}

#[derive(Debug, Clone, Copy)]
struct AoiBox {
    south: f64,
    north: f64,
    spans: [(f64, f64); 2],
    span_len: usize,
}

impl AoiBox {
    const fn from_bounds(south: f64, north: f64, west: f64, east: f64) -> Self {
        if west <= east {
            Self {
                south,
                north,
                spans: [(west, east), (0.0, 0.0)],
                span_len: 1,
            }
        } else {
            Self {
                south,
                north,
                spans: [(west, 180.0), (-180.0, east)],
                span_len: 2,
            }
        }
    }

    fn from_extent(ext: &DbExtent) -> Self {
        Self::from_bounds(ext.south_lat, ext.north_lat, ext.west_lon, ext.east_lon)
    }

    fn area(self) -> f64 {
        let h = (self.north - self.south).max(0.0);
        let w: f64 = self.spans[..self.span_len]
            .iter()
            .map(|(w, e)| (e - w).max(0.0))
            .sum();
        h * w
    }

    fn overlap_area(self, other: Self) -> f64 {
        let s = self.south.max(other.south);
        let n = self.north.min(other.north);
        if n <= s {
            return 0.0;
        }
        let mut w = 0.0;
        for &(w1, e1) in &self.spans[..self.span_len] {
            for &(w2, e2) in &other.spans[..other.span_len] {
                let ov = e1.min(e2) - w1.max(w2);
                if ov > 0.0 {
                    w += ov;
                }
            }
        }
        (n - s) * w
    }
}

fn intersect_aoi_lists(list_a: &[AoiBox], list_b: &[AoiBox]) -> Vec<AoiBox> {
    let mut out = Vec::new();
    for &box_a in list_a {
        for &box_b in list_b {
            let lat_s = box_a.south.max(box_b.south);
            let lat_n = box_a.north.min(box_b.north);
            if lat_n <= lat_s {
                continue;
            }
            for &(west_a, east_a) in &box_a.spans[..box_a.span_len] {
                for &(west_b, east_b) in &box_b.spans[..box_b.span_len] {
                    let lon_w = west_a.max(west_b);
                    let lon_e = east_a.min(east_b);
                    if lon_e > lon_w {
                        out.push(AoiBox::from_bounds(lat_s, lat_n, lon_w, lon_e));
                    }
                }
            }
        }
    }
    out
}

fn aoi_overlap_ratio(ext: &DbExtent, aoi: &[AoiBox]) -> f64 {
    let total: f64 = aoi.iter().map(|b| b.area()).sum();
    if total <= 0.0 {
        return 1.0;
    }
    let ext_box = AoiBox::from_extent(ext);
    let hit: f64 = aoi.iter().map(|b| b.overlap_area(ext_box)).sum();
    (hit / total).clamp(0.0, 1.0)
}

fn resolve_bridge_aoi(
    ctx: &ProjContext,
    src_crs: Option<&(&'static str, String, String)>,
    dst_crs: Option<&(&'static str, String, String)>,
    area: Option<&ProjArea>,
) -> Result<Option<Vec<AoiBox>>, ProjLiteError> {
    if let Some(a) = area {
        return Ok(Some(vec![AoiBox::from_bounds(
            a.south_lat_deg,
            a.north_lat_deg,
            a.west_lon_deg,
            a.east_lon_deg,
        )]));
    }
    let Some(ref db) = ctx.db else {
        return Ok(None);
    };
    if !db.has_extent_tables() {
        return Ok(None);
    }
    let src_boxes: Vec<AoiBox> = match src_crs {
        Some((t, a, c)) => db
            .get_object_extents(t, a, c)?
            .iter()
            .map(AoiBox::from_extent)
            .collect(),
        None => Vec::new(),
    };
    let dst_boxes: Vec<AoiBox> = match dst_crs {
        Some((t, a, c)) => db
            .get_object_extents(t, a, c)?
            .iter()
            .map(AoiBox::from_extent)
            .collect(),
        None => Vec::new(),
    };
    let chosen = match (src_boxes.is_empty(), dst_boxes.is_empty()) {
        (true, true) => return Ok(None),
        (false, true) => src_boxes,
        (true, false) => dst_boxes,
        (false, false) => {
            let inter = intersect_aoi_lists(&src_boxes, &dst_boxes);
            if inter.is_empty() {
                return Ok(None);
            }
            inter
        }
    };
    Ok(Some(chosen))
}

fn gather_helmert_candidates(
    ctx: &ProjContext,
    src_auth: &str,
    src_code: &str,
    dst_auth: &str,
    dst_code: &str,
) -> Result<Vec<DbHelmertTransformation>, ProjLiteError> {
    let mut rows = Vec::new();
    if let Some(ref db) = ctx.db {
        rows.extend(db.query_helmert_transformations(src_auth, src_code, dst_auth, dst_code)?);
    }
    if rows.is_empty() && ctx.fallback_enabled {
        rows.extend(registry::lookup_helmert_transformations(
            src_auth, src_code, dst_auth, dst_code,
        ));
    }
    Ok(rows)
}

fn find_best_directed_helmert(
    ctx: &ProjContext,
    src_auth: &str,
    src_code: &str,
    dst_auth: &str,
    dst_code: &str,
    aoi: Option<&[AoiBox]>,
) -> Result<Option<DirectedHelmert>, ProjLiteError> {
    let mut pooled: Vec<(bool, DbHelmertTransformation)> = Vec::new();
    for h in gather_helmert_candidates(ctx, src_auth, src_code, dst_auth, dst_code)? {
        pooled.push((false, h));
    }
    for h in gather_helmert_candidates(ctx, dst_auth, dst_code, src_auth, src_code)? {
        pooled.push((true, h));
    }
    pooled.retain(|(_, h)| !h.deprecated && is_supported_helmert_method(&h.method_code));
    if pooled.is_empty() {
        return Ok(None);
    }
    if let Some(ref db) = ctx.db {
        let mut non_superseded = Vec::with_capacity(pooled.len());
        for (inv, h) in &pooled {
            let sups = db.get_supersessions("helmert_transformation", &h.auth_name, &h.code)?;
            let is_superseded = sups.iter().any(|s| {
                s.replacement_table_name == "helmert_transformation"
                    && pooled.iter().any(|(_, cand)| {
                        cand.auth_name == s.replacement_auth_name && cand.code == s.replacement_code
                    })
            });
            if !is_superseded {
                non_superseded.push((*inv, h.clone()));
            }
        }
        if !non_superseded.is_empty() {
            pooled = non_superseded;
        }
    }

    let mut scored: Vec<(bool, f64, u8, f64, bool, DbHelmertTransformation)> =
        Vec::with_capacity(pooled.len());
    for (inv, h) in pooled {
        let ratio = match (aoi, ctx.db.as_ref()) {
            (Some(boxes), Some(db)) => {
                let exts =
                    db.get_object_extents("helmert_transformation", &h.auth_name, &h.code)?;
                exts.iter()
                    .map(|ext| aoi_overlap_ratio(ext, boxes))
                    .fold(None, |acc: Option<f64>, r| {
                        Some(acc.map_or(r, |prev| prev.max(r)))
                    })
                    .unwrap_or(1.0)
            }
            _ => 1.0,
        };
        let overlaps = ratio > 0.0;
        let ratio_bucket = (ratio * 100.0).round();
        let auth_rank = u8::from(!h.auth_name.eq_ignore_ascii_case("EPSG"));
        let acc = h.accuracy.unwrap_or(9999.0);
        scored.push((overlaps, ratio_bucket, auth_rank, acc, inv, h));
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.total_cmp(&b.3))
    });
    let (_, _, _, _, inv, best) = &scored[0];
    let math = db_helmert_to_math(ctx, best)?;
    Ok(Some(DirectedHelmert {
        params: math,
        inverse: *inv,
    }))
}

fn is_supported_helmert_method(code: &str) -> bool {
    matches!(
        code,
        "9603" | "9606" | "9607" | "1031" | "1032" | "1033" | "1035" | "1037" | "1133" | "1140"
    )
}

fn db_helmert_to_math(
    ctx: &ProjContext,
    h: &DbHelmertTransformation,
) -> Result<HelmertParams, ProjLiteError> {
    let t_factor = ctx
        .resolve_uom(&h.translation_uom_auth_name, &h.translation_uom_code)?
        .conv_factor
        .ok_or_else(|| {
            ProjLiteError::DatabaseUnavailable(format!(
                "Helmert {}:{} translation UOM lacks linear conversion factor",
                h.auth_name, h.code
            ))
        })?;
    let dx = h.tx * t_factor;
    let dy = h.ty * t_factor;
    let dz = h.tz * t_factor;
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
        return Err(ProjLiteError::DatabaseUnavailable(format!(
            "non-finite Helmert translation on {}:{}",
            h.auth_name, h.code
        )));
    }
    let conv = match h.method_code.as_str() {
        "9603" | "1031" | "1035" | "1037" => return Ok(HelmertParams::Shift3 { dx, dy, dz }),
        "9606" | "1033" => HelmertConvention::PositionVector,
        _ => HelmertConvention::CoordinateFrame,
    };
    let rot_to_arcsec = match (&h.rotation_uom_auth_name, &h.rotation_uom_code) {
        (Some(ra), Some(rc)) => {
            ctx.resolve_uom(ra, rc)?.conv_factor.ok_or_else(|| {
                ProjLiteError::DatabaseUnavailable(format!(
                    "Helmert {}:{} rotation UOM lacks angular conversion factor",
                    h.auth_name, h.code
                ))
            })? / ARCSEC_TO_RAD
        }
        _ => 1.0,
    };
    let rx_arcsec = h.rx.unwrap_or(0.0) * rot_to_arcsec;
    let ry_arcsec = h.ry.unwrap_or(0.0) * rot_to_arcsec;
    let rz_arcsec = h.rz.unwrap_or(0.0) * rot_to_arcsec;
    let scale_to_ppm = match (
        &h.scale_difference_uom_auth_name,
        &h.scale_difference_uom_code,
    ) {
        (Some(sa), Some(sc)) => {
            ctx.resolve_uom(sa, sc)?.conv_factor.ok_or_else(|| {
                ProjLiteError::DatabaseUnavailable(format!(
                    "Helmert {}:{} scale UOM lacks scale conversion factor",
                    h.auth_name, h.code
                ))
            })? * 1.0e6
        }
        _ => 1.0,
    };
    let ds_ppm = h.scale_difference.unwrap_or(0.0) * scale_to_ppm;
    if ![rx_arcsec, ry_arcsec, rz_arcsec, ds_ppm]
        .into_iter()
        .all(f64::is_finite)
        || ds_ppm <= -1_000_000.0
    {
        return Err(ProjLiteError::DatabaseUnavailable(format!(
            "invalid Helmert parameters on {}:{}",
            h.auth_name, h.code
        )));
    }
    Ok(HelmertParams::Transform7 {
        dx,
        dy,
        dz,
        rx_arcsec,
        ry_arcsec,
        rz_arcsec,
        ds_ppm,
        convention: conv,
    })
}

/// Transform one 4D coordinate `[x, y, z, t]` (`proj_trans`).
#[inline]
pub fn proj_trans(
    op: &ProjPipeline,
    direction: PjDirection,
    coord: [f64; 4],
) -> Result<[f64; 4], ProjLiteError> {
    let (src, dst, bridge) = match direction {
        PjDirection::Fwd => (&op.src, &op.dst, &op.bridge),
        PjDirection::Inv => (&op.dst, &op.src, &op.bridge_inv),
        PjDirection::Ident => return Ok(coord),
    };
    transform_endpoint(src, dst, bridge, coord)
}

/// Transform a slice of 4D coordinates in place (`proj_trans_array`).
pub fn proj_trans_array(
    op: &ProjPipeline,
    direction: PjDirection,
    coords: &mut [[f64; 4]],
) -> Result<(), ProjLiteError> {
    let (src, dst, bridge) = match direction {
        PjDirection::Fwd => (&op.src, &op.dst, &op.bridge),
        PjDirection::Inv => (&op.dst, &op.src, &op.bridge_inv),
        PjDirection::Ident => return Ok(()),
    };
    for c in coords {
        *c = transform_endpoint(src, dst, bridge, *c)?;
    }
    Ok(())
}

/// Convenience 2D coordinate transform helper (`z = 0.0`, `t = 0.0`).
pub fn proj_trans_2d(
    op: &ProjPipeline,
    direction: PjDirection,
    x: f64,
    y: f64,
) -> Result<(f64, f64), ProjLiteError> {
    let out = proj_trans(op, direction, [x, y, 0.0, 0.0])?;
    Ok((out[0], out[1]))
}

fn invert_bridge(bridge: &DatumBridge) -> DatumBridge {
    match bridge {
        DatumBridge::SameDatum => DatumBridge::SameDatum,
        DatumBridge::Single(h) => DatumBridge::Single(h.flipped()),
        DatumBridge::ViaWgs84 {
            src_to_wgs84,
            wgs84_to_dst,
        } => DatumBridge::ViaWgs84 {
            src_to_wgs84: wgs84_to_dst.flipped(),
            wgs84_to_dst: src_to_wgs84.flipped(),
        },
    }
}

#[inline(never)]
fn transform_vertical_dst(
    src: &CrsEndpoint,
    dm: f64,
    dd: bool,
    coord: [f64; 4],
) -> Result<[f64; 4], ProjLiteError> {
    if let EndpointKind::VerticalOnly {
        linear_to_meter: sm,
        downward: sd,
    } = &src.kind
    {
        let [x, y, z, time_t] = coord;
        let h_m = x * sm * if *sd { -1.0 } else { 1.0 };
        let out_x = h_m * if dd { -1.0 } else { 1.0 } / dm;
        if !out_x.is_finite() {
            return Err(ProjError::OutOfDomain(
                "vertical coordinate unit scaling overflowed".to_owned(),
            )
            .into());
        }
        return Ok([out_x, y, z, time_t]);
    }
    Err(ProjLiteError::Unsupported(
        "cannot directly transform between horizontal CRS and standalone vertical CRS".to_owned(),
    ))
}

#[cold]
#[inline(never)]
fn err_vertical_src_mismatch() -> ProjLiteError {
    ProjLiteError::Unsupported(
        "cannot directly transform between standalone vertical CRS and horizontal CRS".to_owned(),
    )
}

type BridgeStepResult = Result<(f64, f64, f64, Option<(f64, f64, f64)>), ProjLiteError>;

#[inline(never)]
fn step_geocentric_in(
    src: &CrsEndpoint,
    linear_to_meter: f64,
    x: f64,
    y: f64,
    z: f64,
) -> BridgeStepResult {
    let xm = x * linear_to_meter;
    let ym = y * linear_to_meter;
    let zm = z * linear_to_meter;
    let (lon_r, lat_r, h_m) = geocentric_to_geodetic(&src.ellipsoid, xm, ym, zm)?;
    Ok((lon_r, lat_r, h_m, Some((xm, ym, zm))))
}

#[inline(never)]
fn step_geocentric_out(
    dst: &CrsEndpoint,
    linear_to_meter: f64,
    lon_dst_g: f64,
    lat_dst: f64,
    h_dst: f64,
    dst_ecef: Option<(f64, f64, f64)>,
    time_t: f64,
) -> Result<[f64; 4], ProjLiteError> {
    let (dx, dy, dz) = match dst_ecef {
        Some(xyz) => xyz,
        None => geodetic_to_geocentric(&dst.ellipsoid, lon_dst_g, lat_dst, h_dst)?,
    };
    let ox = dx / linear_to_meter;
    let oy = dy / linear_to_meter;
    let oz = dz / linear_to_meter;
    check_finite_3d(ox, oy, oz)?;
    Ok([ox, oy, oz, time_t])
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn apply_datum_steps(
    src_ellipsoid: &Ellipsoid,
    dst_ellipsoid: &Ellipsoid,
    step1: &DirectedHelmert,
    step2: Option<&DirectedHelmert>,
    lon_src_g: f64,
    lat_src: f64,
    h_src: f64,
    src_ecef: Option<(f64, f64, f64)>,
) -> BridgeStepResult {
    let (gx, gy, gz) = match src_ecef {
        Some(xyz) => xyz,
        None => geodetic_to_geocentric(src_ellipsoid, lon_src_g, lat_src, h_src)?,
    };
    let (wx, wy, wz) = step1.apply(gx, gy, gz)?;
    let (dx, dy, dz) = if let Some(s2) = step2 {
        s2.apply(wx, wy, wz)?
    } else {
        (wx, wy, wz)
    };
    let (lon_r, lat_r, h_m) = geocentric_to_geodetic(dst_ellipsoid, dx, dy, dz)?;
    Ok((lon_r, lat_r, h_m, Some((dx, dy, dz))))
}

#[inline]
fn transform_endpoint(
    src: &CrsEndpoint,
    dst: &CrsEndpoint,
    bridge: &DatumBridge,
    coord: [f64; 4],
) -> Result<[f64; 4], ProjLiteError> {
    let [x, y, z, time_t] = coord;
    check_finite_3d(x, y, z)?;

    if let EndpointKind::VerticalOnly {
        linear_to_meter: dm,
        downward: dd,
    } = &dst.kind
    {
        return transform_vertical_dst(src, *dm, *dd, coord);
    }

    // Step 1: Convert source coordinate -> Greenwich `(lon_rad, lat_rad, h_m)` OR ECEF `(gx, gy, gz)`
    let (lon_src_g, lat_src, h_src, src_ecef) = match &src.kind {
        EndpointKind::Geographic {
            pm,
            angle_to_rad,
            sexagesimal_dms,
        } => {
            let (lon_raw, lat_raw, z_raw) = src.axis_order.to_internal_3d(x, y, z);
            let h_m = z_raw * src.vertical_to_meter * if src.vertical_down { -1.0 } else { 1.0 };
            let (lon_local, lat_r) = if *sexagesimal_dms {
                (
                    sexagesimal_dms_to_deg(lon_raw).unwrap_or(lon_raw) * DEG_TO_RAD,
                    validate_lat_rad(
                        sexagesimal_dms_to_deg(lat_raw).unwrap_or(lat_raw) * DEG_TO_RAD,
                    )?,
                )
            } else {
                (
                    lon_raw * angle_to_rad,
                    validate_lat_rad(lat_raw * angle_to_rad)?,
                )
            };
            if !lon_local.is_finite() {
                return Err(crate::err_out_of_domain("longitude is NaN or infinite").into());
            }
            let lon_g = if pm.lon_deg() == 0.0 {
                lon_local
            } else {
                pm.to_greenwich_rad(lon_local)
            };
            (lon_g, lat_r, h_m, None)
        }
        EndpointKind::Projected {
            projection,
            pm,
            linear_to_meter,
        } => {
            let z_src_m = z * src.vertical_to_meter * if src.vertical_down { -1.0 } else { 1.0 };
            let (e_u, n_u) = src.axis_order.to_internal_2d(x, y)?;
            let (lon_local, lat_r) =
                projection.inverse(e_u * linear_to_meter, n_u * linear_to_meter)?;
            let lon_g = if pm.lon_deg() == 0.0 {
                lon_local
            } else {
                pm.to_greenwich_rad(lon_local)
            };
            (lon_g, lat_r, z_src_m, None)
        }
        EndpointKind::Geocentric { linear_to_meter } => {
            step_geocentric_in(src, *linear_to_meter, x, y, z)?
        }
        EndpointKind::VerticalOnly { .. } => return Err(err_vertical_src_mismatch()),
    };

    // Step 2: Apply datum bridge to target Greenwich `(lon_rad, lat_rad, h_m)` or target ECEF.
    let (lon_dst_g, lat_dst, h_dst, dst_ecef) = match bridge {
        DatumBridge::SameDatum => (lon_src_g, lat_src, h_src, src_ecef),
        DatumBridge::Single(dh) => apply_datum_steps(
            &src.ellipsoid,
            &dst.ellipsoid,
            dh,
            None,
            lon_src_g,
            lat_src,
            h_src,
            src_ecef,
        )?,
        DatumBridge::ViaWgs84 {
            src_to_wgs84,
            wgs84_to_dst,
        } => apply_datum_steps(
            &src.ellipsoid,
            &dst.ellipsoid,
            src_to_wgs84,
            Some(wgs84_to_dst),
            lon_src_g,
            lat_src,
            h_src,
            src_ecef,
        )?,
    };

    // Step 3: Encode into destination CRS units & axis order.
    let z_dst_out = h_dst * if dst.vertical_down { -1.0 } else { 1.0 } / dst.vertical_to_meter;
    match &dst.kind {
        EndpointKind::Geographic {
            pm, angle_to_rad, ..
        } => {
            let lon_local = pm.from_greenwich_rad(lon_dst_g);
            let lon_u = lon_local / angle_to_rad;
            let lat_u = lat_dst / angle_to_rad;
            let (ox, oy, oz) = dst.axis_order.from_internal_3d(lon_u, lat_u, z_dst_out);
            check_finite_3d(ox, oy, oz)?;
            Ok([ox, oy, oz, time_t])
        }
        EndpointKind::Projected {
            projection,
            pm,
            linear_to_meter,
        } => {
            let lon_local = if pm.lon_deg() == 0.0 {
                lon_dst_g
            } else {
                pm.from_greenwich_rad(lon_dst_g)
            };
            let (e_m, n_m) = projection.forward_validated(lon_local, lat_dst)?;
            #[expect(clippy::float_cmp)]
            let (e_u, n_u) = if *linear_to_meter == 1.0 {
                (e_m, n_m)
            } else {
                (e_m / linear_to_meter, n_m / linear_to_meter)
            };
            let (ox, oy) = dst.axis_order.from_internal_2d(e_u, n_u)?;
            check_finite_3d(ox, oy, z_dst_out)?;
            Ok([ox, oy, z_dst_out, time_t])
        }
        EndpointKind::Geocentric { linear_to_meter } => step_geocentric_out(
            dst,
            *linear_to_meter,
            lon_dst_g,
            lat_dst,
            h_dst,
            dst_ecef,
            time_t,
        ),
        EndpointKind::VerticalOnly { .. } => Err(err_vertical_src_mismatch()),
    }
}

// ============================================================================
// Strongly-typed `libgeotiff` `S2-T09` metadata lookup helpers
// ============================================================================

fn parse_epsg_u16(code: &str) -> Result<u16, ProjLiteError> {
    code.parse::<u16>()
        .map_err(|_| ProjLiteError::InvalidArgument(format!("non-u16 EPSG code '{code}'")))
}

/// `libgeotiff` `GTIFGetUOMLengthInfoEx` equivalent.
pub fn gtif_get_uom_length_info(
    ctx: &ProjContext,
    uom_code: u16,
) -> Result<GtifUomInfo, ProjLiteError> {
    let code_str = uom_code.to_string();
    let uom = ctx.resolve_uom("EPSG", &code_str)?;
    if uom.category != UnitCategory::Linear {
        return Err(ProjLiteError::InvalidArgument(format!(
            "EPSG:{uom_code} is not a linear unit"
        )));
    }
    let to_si = uom.conv_factor.ok_or_else(|| {
        ProjLiteError::Unsupported(format!("EPSG:{uom_code} missing linear factor"))
    })?;
    Ok(GtifUomInfo {
        uom_code,
        uom_name: uom.name,
        to_si,
        category: UnitCategory::Linear,
    })
}

/// `libgeotiff` `GTIFGetUOMAngleInfoEx` equivalent.
pub fn gtif_get_uom_angle_info(
    ctx: &ProjContext,
    uom_code: u16,
) -> Result<GtifUomInfo, ProjLiteError> {
    let code_str = uom_code.to_string();
    let uom = ctx.resolve_uom("EPSG", &code_str)?;
    if uom.category != UnitCategory::Angular {
        return Err(ProjLiteError::InvalidArgument(format!(
            "EPSG:{uom_code} is not an angular unit"
        )));
    }
    let to_si = effective_axis_conv_factor(&uom);
    if !to_si.is_finite() {
        return Err(ProjLiteError::Unsupported(format!(
            "EPSG:{uom_code} missing angular factor"
        )));
    }
    Ok(GtifUomInfo {
        uom_code,
        uom_name: uom.name,
        to_si,
        category: UnitCategory::Angular,
    })
}

/// `libgeotiff` `GTIFGetPMInfoEx` equivalent.
pub fn gtif_get_pm_info(ctx: &ProjContext, pm_code: u16) -> Result<GtifPmInfo, ProjLiteError> {
    let code_str = pm_code.to_string();
    let pm = build_pm(ctx, "EPSG", &code_str)?;
    Ok(GtifPmInfo {
        pm_code,
        pm_name: pm.name,
        offset_deg: pm.lon_deg,
    })
}

/// `libgeotiff` `GTIFGetEllipsoidInfoEx` equivalent.
pub fn gtif_get_ellipsoid_info(
    ctx: &ProjContext,
    ellipsoid_code: u16,
) -> Result<GtifEllipsoidInfo, ProjLiteError> {
    let code_str = ellipsoid_code.to_string();
    let ell = build_ellipsoid(ctx, "EPSG", &code_str)?;
    Ok(GtifEllipsoidInfo {
        ellipsoid_code,
        ellipsoid_name: ell.name,
        semi_major_m: ell.info.semi_major_metre,
        semi_minor_m: ell.info.semi_minor_metre,
    })
}

/// `libgeotiff` `GTIFGetDatumInfoEx` equivalent.
pub fn gtif_get_datum_info(
    ctx: &ProjContext,
    datum_code: u16,
) -> Result<GtifDatumInfo, ProjLiteError> {
    let code_str = datum_code.to_string();
    let datum = build_datum(ctx, "EPSG", &code_str, true)?;
    Ok(GtifDatumInfo {
        datum_code,
        datum_name: datum.name,
        ellipsoid_code: parse_epsg_u16(&datum.ellipsoid.code)?,
    })
}

/// `libgeotiff` `GTIFGetGCSInfoEx` equivalent.
pub fn gtif_get_gcs_info(ctx: &ProjContext, gcs_code: u16) -> Result<GtifGcsInfo, ProjLiteError> {
    let code_str = gcs_code.to_string();
    let obj = proj_create_from_database(ctx, "EPSG", &code_str, PjCategory::Crs, false)?;
    let ProjObjectInner::GeodeticCrs(g) = &*obj.0 else {
        return Err(ProjLiteError::InvalidArgument(format!(
            "EPSG:{gcs_code} is not a geographic CRS"
        )));
    };
    let uom_angle_code =
        g.cs.axes
            .first()
            .and_then(|a| a.unit_code.parse::<u16>().ok())
            .unwrap_or(9102);
    let uom_angle_to_rad = g.cs.axes.first().map_or(DEG_TO_RAD, |a| a.unit_conv_factor);
    let gcs_ref = ("geodetic_crs", "EPSG".to_owned(), code_str.clone());
    let gcs_aoi = resolve_bridge_aoi(ctx, Some(&gcs_ref), None, None)?;
    let directed = find_wgs84_shift(ctx, "EPSG", &code_str, gcs_aoi.as_deref())?;
    let towgs84 = if directed.params.is_identity() {
        None
    } else {
        let mut vals = directed.params.to_towgs84();
        if directed.inverse {
            for v in &mut vals {
                *v = -*v;
            }
        }
        let mut arr = [0.0_f64; 7];
        for (slot, val) in arr.iter_mut().zip(vals) {
            *slot = val;
        }
        Some(arr)
    };
    Ok(GtifGcsInfo {
        gcs_code,
        gcs_name: g.name.clone(),
        datum_code: parse_epsg_u16(&g.datum.code)?,
        datum_name: g.datum.name.clone(),
        pm_code: parse_epsg_u16(&g.datum.pm.code)?,
        pm_name: g.datum.pm.name.clone(),
        pm_offset_deg: g.datum.pm.lon_deg,
        ellipsoid_code: parse_epsg_u16(&g.datum.ellipsoid.code)?,
        ellipsoid_name: g.datum.ellipsoid.name.clone(),
        semi_major_m: g.datum.ellipsoid.info.semi_major_metre,
        semi_minor_m: g.datum.ellipsoid.info.semi_minor_metre,
        uom_angle_code,
        uom_angle_to_rad,
        towgs84,
    })
}

/// `libgeotiff` `GTIFGetProjTRFInfoEx` equivalent mapping EPSG conversion methods into `CT_*` codes
/// and packed `[f64; 7]` parameters (angles in degrees, linear offsets in meters).
pub fn gtif_get_proj_trf_info(
    ctx: &ProjContext,
    proj_trf_code: u16,
) -> Result<GtifProjTrfInfo, ProjLiteError> {
    let code_str = proj_trf_code.to_string();
    let db_conv = ctx.resolve_conversion_db("EPSG", &code_str)?;
    let conv = build_conversion(ctx, db_conv)?;
    let (ct_method, parms) = pack_geotiff_parms(&conv.method_code, &conv.params)?;
    Ok(GtifProjTrfInfo {
        proj_trf_code,
        proj_name: conv.name,
        proj_method: ct_method,
        parms,
    })
}

/// `libgeotiff` `GTIFGetPCSInfoEx` equivalent resolving PCS name, base GCS, linear unit, `ProjTRF`, and UTM zone.
pub fn gtif_get_pcs_info(ctx: &ProjContext, pcs_code: u16) -> Result<GtifPcsInfo, ProjLiteError> {
    let code_str = pcs_code.to_string();
    let obj = proj_create_from_database(ctx, "EPSG", &code_str, PjCategory::Crs, false)?;
    let ProjObjectInner::ProjectedCrs(p) = &*obj.0 else {
        return Err(ProjLiteError::InvalidArgument(format!(
            "EPSG:{pcs_code} is not a projected CRS"
        )));
    };
    let uom_length_code =
        p.cs.axes
            .first()
            .and_then(|a| a.unit_code.parse::<u16>().ok())
            .unwrap_or(9001);
    let uom_length_to_meter = p.cs.axes.first().map_or(1.0, |a| a.unit_conv_factor);
    let proj_trf_code = p.conversion.code.parse::<u16>().unwrap_or(0);
    let zone = match proj_trf_code {
        16001..=16060 => i16::try_from(proj_trf_code - 16000).ok(),
        16101..=16160 => i16::try_from(proj_trf_code - 16100).ok().map(|z| -z),
        _ => None,
    };
    Ok(GtifPcsInfo {
        pcs_code,
        pcs_name: p.name.clone(),
        proj_trf_code,
        uom_length_code,
        uom_length_to_meter,
        gcs_code: parse_epsg_u16(&p.base_geog.code)?,
        zone,
    })
}

fn pack_geotiff_parms(
    method_code: &str,
    params: &[ProjParamInfo],
) -> Result<(u16, [f64; 7]), ProjLiteError> {
    let deg = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(0.0, |p| p.value * p.unit_conv_factor / DEG_TO_RAD)
    };
    let meter = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(0.0, |p| p.value * p.unit_conv_factor)
    };
    let scale = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(1.0, |p| p.value * p.unit_conv_factor)
    };
    // GeoTIFF `CT_*` codes per GeoTIFF 1.1 / `geo_ctrans.inc`:
    match method_code {
        "9807" => Ok((
            1,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9808" => Ok((
            27,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "1024" => Ok((
            7,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                1.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9804" | "9841" | "1026" => Ok((
            7,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9805" => Ok((
            7,
            [
                deg("8823"),
                deg("8802"),
                0.0,
                0.0,
                1.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9802" | "9803" => Ok((
            8,
            [
                deg("8821"),
                deg("8822"),
                deg("8823"),
                deg("8824"),
                0.0,
                meter("8826"),
                meter("8827"),
            ],
        )),
        "9801" => Ok((
            9,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "1102" => Ok((
            9,
            [
                deg("8801"),
                deg("8822"),
                deg("8821"),
                0.0,
                scale("8805"),
                meter("8826"),
                meter("8827"),
            ],
        )),
        "9820" | "1027" | "9821" => Ok((
            10,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9822" => Ok((
            11,
            [
                deg("8821"),
                deg("8822"),
                deg("8823"),
                deg("8824"),
                0.0,
                meter("8826"),
                meter("8827"),
            ],
        )),
        "9810" => Ok((
            15,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9829" => Ok((
            15,
            [
                deg("8832"),
                deg("8833"),
                0.0,
                0.0,
                1.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9830" => Ok((
            15,
            [
                deg("8832"),
                deg("8833"),
                0.0,
                0.0,
                1.0,
                meter("8826"),
                meter("8827"),
            ],
        )),
        "9809" => Ok((
            16,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                scale("8805"),
                meter("8806"),
                meter("8807"),
            ],
        )),
        "1028" | "1029" | "9823" | "9842" => Ok((
            17,
            [
                deg("8801"),
                deg("8802"),
                deg("8823"),
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9806" => Ok((
            18,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9818" => Ok((
            22,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9811" => Ok((
            26,
            [
                deg("8801"),
                deg("8802"),
                0.0,
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9835" | "9834" => Ok((
            28,
            [
                deg("8823"),
                deg("8802"),
                0.0,
                0.0,
                0.0,
                meter("8806"),
                meter("8807"),
            ],
        )),
        "9812" | "9815" => {
            let (fe, fn_) = if method_code == "9812" {
                (meter("8806"), meter("8807"))
            } else {
                (meter("8816"), meter("8817"))
            };
            Ok((
                3,
                [
                    deg("8811"),
                    deg("8812"),
                    deg("8813"),
                    deg("8814"),
                    scale("8815"),
                    fe,
                    fn_,
                ],
            ))
        }
        _ => Err(ProjLiteError::Unsupported(format!(
            "conversion method '{method_code}' has no GeoTIFF CT_* mapping"
        ))),
    }
}

fn collect_search_paths(vars: [Option<std::ffi::OsString>; 2], default_dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for val in vars.into_iter().flatten() {
        for entry in std::env::split_paths(&val) {
            if !entry.as_os_str().is_empty() && !paths.contains(&entry) {
                paths.push(entry);
            }
        }
    }
    let default_buf = default_dir.to_path_buf();
    if !paths.contains(&default_buf) {
        paths.push(default_buf);
    }
    paths
}

fn vertical_metrics(cs: &ProjCoordinateSystem) -> (f64, bool) {
    match cs.axes.first() {
        Some(ax) => (
            ax.unit_conv_factor,
            ax.direction.eq_ignore_ascii_case("down"),
        ),
        None => (1.0, false),
    }
}

#[cfg(test)]
mod tests {
    use super::collect_search_paths;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    #[test]
    fn collect_search_paths_deduplicates_and_appends_default() {
        let paths = collect_search_paths(
            [
                Some(OsString::from("/tmp/a:/tmp/b")),
                Some(OsString::from("/tmp/b:/usr/share/proj")),
            ],
            Path::new("/usr/share/proj"),
        );
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/tmp/a"),
                PathBuf::from("/tmp/b"),
                PathBuf::from("/usr/share/proj"),
            ]
        );

        let fallback_default =
            collect_search_paths([None, None], Path::new("/opt/proj_default_dir"));
        assert_eq!(
            fallback_default,
            vec![PathBuf::from("/opt/proj_default_dir")]
        );
    }

    #[test]
    fn object_cache_skips_oversized_and_clears_at_capacity() {
        use super::{PjCategory, ProjContext, proj_create_from_database, proj_get_name};
        use std::collections::HashMap;

        let ctx = ProjContext::without_database();
        let long_code = "X".repeat(129);
        assert!(
            proj_create_from_database(&ctx, "EPSG", &long_code, PjCategory::Ellipsoid, false)
                .is_err()
        );

        // Seed object_cache at the Ellipsoid bucket to 4096 entries and verify insertion clears safely.
        let ell =
            proj_create_from_database(&ctx, "EPSG", "7030", PjCategory::Ellipsoid, false).unwrap();
        {
            let mut cache_opt = ctx.object_cache.borrow_mut();
            let buckets = cache_opt.as_mut().unwrap();
            let bucket = &mut buckets[PjCategory::Ellipsoid as usize];
            let fake_map = bucket.entry("FAKE".to_owned()).or_default();
            for i in 0..4095 {
                fake_map.insert(i.to_string(), ell.clone());
            }
            assert_eq!(
                buckets[PjCategory::Ellipsoid as usize]
                    .values()
                    .map(HashMap::len)
                    .sum::<usize>(),
                4096
            );
        }
        let grs =
            proj_create_from_database(&ctx, "EPSG", "7019", PjCategory::Ellipsoid, false).unwrap();
        assert!(proj_get_name(&grs).is_some());
        let cache_opt = ctx.object_cache.borrow();
        let buckets = cache_opt.as_ref().unwrap();
        assert_eq!(
            buckets[PjCategory::Ellipsoid as usize]
                .values()
                .map(HashMap::len)
                .sum::<usize>(),
            1
        );
    }
}
