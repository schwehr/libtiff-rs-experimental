// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust PROJ 9.x-aligned CRS registry, runtime `proj.db` adapter,
//! cartographic projections, Helmert datum transforms, PROJ.4 strings,
//! WKT1/WKT2 formatting/parsing, and `libgeotiff` normalization helpers.
//!
//! Coordinate conventions throughout the core projection and geodetic APIs use
//! radians for geographic `(lon, lat)` coordinates and meters for projected
//! `(x, y)` and geocentric `(X, Y, Z)` coordinates, unless explicitly stated
//! otherwise (e.g., degree-based helper functions or [`proj4`] / [`wkt`] I/O).
//!
//! Runtime lookups consult `/usr/share/proj/proj.db` (or `PROJ_DATA` /
//! `PROJ_LIB` / explicit search paths) via [`sqlite3_readonly_rs`] first and
//! seamlessly fall back to compact cleanroom EPSG / `GeoTIFF` tables when no
//! database is available.

#![forbid(unsafe_code)]

use core::fmt;
use std::error::Error;

pub mod context;
pub mod ellipsoid;
pub mod helmert;
pub mod proj4;
pub mod proj_db;
pub mod projections;
pub mod registry;
pub mod uom;
pub mod wkt;

pub use context::{
    GtifDatumInfo, GtifEllipsoidInfo, GtifGcsInfo, GtifPcsInfo, GtifPmInfo, GtifProjTrfInfo,
    GtifUomInfo, PjCategory, PjCoordinateSystemType, PjDirection, PjType, ProjArea, ProjAxisInfo,
    ProjContext, ProjCoordinateSystem, ProjEllipsoidInfo, ProjMethodInfo, ProjObject,
    ProjParamInfo, ProjPipeline, ProjPrimeMeridianInfo, ProjUnitInfo, gtif_get_datum_info,
    gtif_get_ellipsoid_info, gtif_get_gcs_info, gtif_get_pcs_info, gtif_get_pm_info,
    gtif_get_proj_trf_info, gtif_get_uom_angle_info, gtif_get_uom_length_info, proj_context_create,
    proj_coordoperation_get_method_info, proj_coordoperation_get_param,
    proj_coordoperation_get_param_count, proj_create, proj_create_crs_to_crs,
    proj_create_crs_to_crs_from_pj, proj_create_from_database, proj_crs_get_coordinate_system,
    proj_crs_get_coordoperation, proj_crs_get_datum, proj_crs_get_datum_ensemble,
    proj_crs_get_datum_forced, proj_crs_get_geodetic_crs, proj_crs_get_sub_crs,
    proj_crs_is_derived, proj_cs_get_axis_count, proj_cs_get_axis_info, proj_cs_get_type,
    proj_ellipsoid_get_parameters, proj_get_ellipsoid, proj_get_id_auth_name, proj_get_id_code,
    proj_get_name, proj_get_non_deprecated, proj_get_prime_meridian, proj_get_type,
    proj_is_deprecated, proj_normalize_for_visualization, proj_prime_meridian_get_parameters,
    proj_trans, proj_trans_2d, proj_trans_array, proj_uom_get_info_from_database,
};
pub use ellipsoid::Ellipsoid;
pub use helmert::{
    AngularUnit, AxisDirection, AxisOrder, HelmertConvention, HelmertParams, LinearUnit,
    PrimeMeridian, datum_shift_geographic, geocentric_to_geodetic, geodetic_to_geocentric,
};
pub use proj_db::ProjDb;
pub use proj4::{Proj4Def, lonlat_to_proj4, proj4_to_lonlat, proj4_transform};
pub use projections::{GeoTiffMethod, Projection, ProjectionSpec};
pub use wkt::{WktCrs, WktDialect, WktNode};

/// Multiplier converting decimal degrees to radians (`pi / 180`).
pub const DEG_TO_RAD: f64 = core::f64::consts::PI / 180.0;

/// Multiplier converting radians to decimal degrees (`180 / pi`).
pub const RAD_TO_DEG: f64 = 180.0 / core::f64::consts::PI;

/// Multiplier converting arc-seconds to radians (`pi / (180 * 3600)`).
pub const ARCSEC_TO_RAD: f64 = core::f64::consts::PI / (180.0 * 3600.0);

/// PROJ-compatible error code: invalid operation definition.
pub const PROJ_ERR_INVALID_OP: i32 = 1024;
/// PROJ-compatible error code: wrong syntax in CRS/pipeline definition.
pub const PROJ_ERR_INVALID_OP_WRONG_SYNTAX: i32 = 1025;
/// PROJ-compatible error code: missing argument.
pub const PROJ_ERR_INVALID_OP_MISSING_ARG: i32 = 1026;
/// PROJ-compatible error code: illegal argument value.
pub const PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE: i32 = 1029;
/// PROJ-compatible error code: coordinate transformation failure.
pub const PROJ_ERR_COORD_TRANSFM: i32 = 2048;
/// PROJ-compatible error code: invalid input coordinate.
pub const PROJ_ERR_COORD_TRANSFM_INVALID_COORD: i32 = 2049;
/// PROJ-compatible error code: coordinate outside projection domain.
pub const PROJ_ERR_COORD_TRANSFM_OUTSIDE_DOMAIN: i32 = 2050;
/// PROJ-compatible error code: no transformation found between source and target CRS.
pub const PROJ_ERR_COORD_TRANSFM_NO_OPERATION: i32 = 2051;
/// PROJ-compatible error code: unspecified other error.
pub const PROJ_ERR_OTHER: i32 = 4096;

/// Errors returned by projection initialization, coordinate transformation,
/// or PROJ.4 / WKT parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjError {
    /// Invalid ellipsoid, datum, unit, or projection parameter.
    InvalidParameter(String),
    /// Input coordinate falls outside the domain or singular boundary of a transform.
    OutOfDomain(String),
    /// An iterative solver failed to converge within its bounded step count.
    NonConvergence(&'static str),
    /// Projection method or identifier is unrecognized or unsupported.
    UnsupportedMethod(String),
    /// Named ellipsoid, datum, prime meridian, or unit identifier is unknown.
    UnknownIdentifier(String),
    /// Syntax or semantic error while parsing a PROJ.4 or WKT definition.
    ParseError(String),
}

impl fmt::Display for ProjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::OutOfDomain(msg) => write!(f, "coordinate out of domain: {msg}"),
            Self::NonConvergence(ctx) => write!(f, "iterative solver did not converge: {ctx}"),
            Self::UnsupportedMethod(msg) => write!(f, "unsupported projection method: {msg}"),
            Self::UnknownIdentifier(msg) => write!(f, "unknown identifier: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl Error for ProjError {}

/// Unified error type returned by `proj-lite-rs` context, database, and transformation APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjLiteError {
    /// Underlying read-only `SQLite3` database error.
    Sqlite(String),
    /// Mathematical / projection / parsing error from projection and parser kernels.
    Math(ProjError),
    /// Requested authority code, alias, or UOM was not found in `proj.db` or fallback tables.
    NotFound(String),
    /// Invalid API argument, axis index out of range, or mismatched object category.
    InvalidArgument(String),
    /// `proj.db` could not be opened or is missing required schema/columns.
    DatabaseUnavailable(String),
    /// Unsupported conversion method or CRS combination.
    Unsupported(String),
}

impl ProjLiteError {
    /// Map this error to the closest PROJ 9.x `PROJ_ERR_*` integer code.
    #[must_use]
    pub const fn errno(&self) -> i32 {
        match self {
            Self::Sqlite(_) | Self::DatabaseUnavailable(_) => PROJ_ERR_OTHER,
            Self::NotFound(_) => PROJ_ERR_INVALID_OP_MISSING_ARG,
            Self::InvalidArgument(_) => PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE,
            Self::Unsupported(_) => PROJ_ERR_COORD_TRANSFM_NO_OPERATION,
            Self::Math(err) => match err {
                ProjError::InvalidParameter(_) => PROJ_ERR_INVALID_OP_ILLEGAL_ARG_VALUE,
                ProjError::OutOfDomain(_) | ProjError::NonConvergence(_) => {
                    PROJ_ERR_COORD_TRANSFM_OUTSIDE_DOMAIN
                }
                ProjError::UnsupportedMethod(_) | ProjError::UnknownIdentifier(_) => {
                    PROJ_ERR_COORD_TRANSFM_NO_OPERATION
                }
                ProjError::ParseError(_) => PROJ_ERR_INVALID_OP_WRONG_SYNTAX,
            },
        }
    }
}

impl fmt::Display for ProjLiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sqlite(msg) => write!(f, "proj.db sqlite error: {msg}"),
            Self::Math(err) => write!(f, "{err}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::DatabaseUnavailable(msg) => write!(f, "database unavailable: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported operation: {msg}"),
        }
    }
}

impl Error for ProjLiteError {}

impl From<ProjError> for ProjLiteError {
    fn from(value: ProjError) -> Self {
        Self::Math(value)
    }
}

impl From<sqlite3_readonly_rs::SqliteError> for ProjLiteError {
    fn from(value: sqlite3_readonly_rs::SqliteError) -> Self {
        Self::Sqlite(value.to_string())
    }
}

/// Convert an angle in decimal degrees to radians.
#[must_use]
#[inline]
pub fn deg_to_rad(deg: f64) -> f64 {
    deg * DEG_TO_RAD
}

/// Convert an angle in radians to decimal degrees.
#[must_use]
#[inline]
pub fn rad_to_deg(rad: f64) -> f64 {
    rad * RAD_TO_DEG
}

#[cold]
#[inline(never)]
pub(crate) fn err_out_of_domain(msg: &'static str) -> ProjError {
    ProjError::OutOfDomain(msg.to_owned())
}

#[cold]
#[inline(never)]
fn err_lat_range(phi: f64) -> ProjError {
    ProjError::OutOfDomain(format!("latitude {phi} rad exceeds [-pi/2, pi/2]"))
}

/// Normalize an angle in radians to the range `[-pi, pi]`, preserving exact `pi` / `-pi`
/// and returning `NaN` if input is not finite.
#[must_use]
#[inline]
pub fn wrap_lon_rad(lon: f64) -> f64 {
    if !lon.is_finite() {
        return f64::NAN;
    }
    let pi = core::f64::consts::PI;
    let tau = core::f64::consts::TAU;
    if (-pi..=pi).contains(&lon) {
        return lon;
    }
    let wrapped = (lon + pi).rem_euclid(tau) - pi;
    #[expect(clippy::float_cmp)]
    if wrapped == -pi && lon > 0.0 {
        pi
    } else {
        wrapped
    }
}

/// Normalize an angle in decimal degrees to the range `[-180, 180]`, preserving
/// exact `180.0` / `-180.0` and returning `NaN` if input is not finite.
#[must_use]
#[inline]
pub fn wrap_lon_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return f64::NAN;
    }
    if (-180.0..=180.0).contains(&deg) {
        return deg;
    }
    let wrapped = (deg + 180.0).rem_euclid(360.0) - 180.0;
    #[expect(clippy::float_cmp)]
    if wrapped == -180.0 && deg > 0.0 {
        180.0
    } else {
        wrapped
    }
}

/// Verify that two `f64` coordinate components are finite (not `NaN` or `+-inf`).
#[inline]
pub fn check_finite_2d(a: f64, b: f64) -> Result<(), ProjError> {
    if a.is_finite() && b.is_finite() {
        Ok(())
    } else {
        Err(err_out_of_domain("coordinate contains NaN or infinity"))
    }
}

/// Verify that three `f64` coordinate components are finite (not `NaN` or `+-inf`).
#[inline]
pub fn check_finite_3d(a: f64, b: f64, c: f64) -> Result<(), ProjError> {
    if a.is_finite() && b.is_finite() && c.is_finite() {
        Ok(())
    } else {
        Err(err_out_of_domain("3D coordinate contains NaN or infinity"))
    }
}

/// Validate a geodetic latitude in radians within `[-pi/2, pi/2]` (allowing a
/// tiny `1e-11` rad floating-point overshoot at the poles, which is clamped).
#[inline]
pub fn validate_lat_rad(phi: f64) -> Result<f64, ProjError> {
    if !phi.is_finite() {
        return Err(err_out_of_domain("latitude is NaN or infinite"));
    }
    let half_pi = core::f64::consts::FRAC_PI_2;
    if phi.abs() > half_pi + 1e-11 {
        return Err(err_lat_range(phi));
    }
    Ok(phi.clamp(-half_pi, half_pi))
}

/// Validate a longitude in radians as finite and normalize delta from `lon_0`
/// into `[-pi, pi]` unless `allow_over` is true.
#[inline]
pub fn normalize_dlam(lon: f64, lon_0: f64, allow_over: bool) -> Result<f64, ProjError> {
    if !lon.is_finite() {
        return Err(err_out_of_domain("longitude is NaN or infinite"));
    }
    let dlam = lon - lon_0;
    if allow_over {
        Ok(dlam)
    } else {
        Ok(wrap_lon_rad(dlam))
    }
}
