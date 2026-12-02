// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Mercator (1SP, 2SP) and Web Mercator (`EPSG:3857`) projections.

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

const POLE_EPS: f64 = 1.0e-10;

/// Mercator cylindrical conformal projection (`CT_Mercator = 7`, 1SP & 2SP).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mercator {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_ts: Option<f64>,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    scale_a_k0: f64,
}

impl Mercator {
    /// Construct Mercator 1SP (`Variant A`) with explicit central scale factor `k_0`.
    pub fn new_1sp(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        k_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite()
            || !k_0.is_finite()
            || k_0 <= 0.0
            || !x_0.is_finite()
            || !y_0.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "invalid Mercator 1SP parameters".to_owned(),
            ));
        }
        let scale_a_k0 = check_positive_scale(ellipsoid.a() * k_0, "Mercator 1SP")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_ts: None,
            k_0,
            x_0,
            y_0,
            scale_a_k0,
        })
    }

    /// Construct Mercator 2SP (`Variant B`) with latitude of true scale `lat_ts` (radians).
    pub fn new_2sp(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_ts: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Mercator 2SP parameters".to_owned(),
            ));
        }
        let phi_ts = validate_lat_rad(lat_ts)?;
        if phi_ts.abs() >= core::f64::consts::FRAC_PI_2 - POLE_EPS {
            return Err(ProjError::InvalidParameter(
                "Mercator lat_ts cannot be at the pole".to_owned(),
            ));
        }
        let (sin_ts, cos_ts) = phi_ts.sin_cos();
        let k_0 = check_positive_scale(ellipsoid.msfn(sin_ts, cos_ts), "Mercator 2SP")?;
        let scale_a_k0 = check_positive_scale(ellipsoid.a() * k_0, "Mercator 2SP")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_ts: Some(phi_ts),
            k_0,
            x_0,
            y_0,
            scale_a_k0,
        })
    }

    /// Underlying ellipsoid.
    #[must_use]
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Central meridian in radians.
    #[must_use]
    pub fn lon_0(&self) -> f64 {
        self.lon_0
    }

    /// Latitude of true scale in radians (if constructed as 2SP).
    #[must_use]
    pub fn lat_ts(&self) -> Option<f64> {
        self.lat_ts
    }

    /// Scale factor at the equator.
    #[must_use]
    pub fn k_0(&self) -> f64 {
        self.k_0
    }

    /// False easting in meters.
    #[must_use]
    pub fn x_0(&self) -> f64 {
        self.x_0
    }

    /// False northing in meters.
    #[must_use]
    pub fn y_0(&self) -> f64 {
        self.y_0
    }
}

impl Projection for Mercator {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - POLE_EPS {
            return Err(ProjError::OutOfDomain(
                "Mercator projection is singular at the poles".to_owned(),
            ));
        }
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let x = self.x_0 + self.scale_a_k0 * dlam;
        let y = self.y_0 + self.scale_a_k0 * self.ellipsoid.isometric_lat(phi);
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dlam = (x - self.x_0) / self.scale_a_k0;
        let psi = (y - self.y_0) / self.scale_a_k0;
        let lat = self.ellipsoid.inv_isometric_lat(psi)?;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, lat)
    }
}

/// Popular Visualisation Pseudo-Mercator / Web Mercator (`EPSG:3857`, `+proj=webmerc`).
///
/// Uses the spherical Mercator formula with the ellipsoid's semi-major radius `a`
/// and ignores flattening (`e = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WebMercator {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
}

impl WebMercator {
    /// Construct Web Mercator using `ellipsoid.a()` as the sphere radius.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid WebMercator parameters".to_owned(),
            ));
        }
        Ok(Self {
            ellipsoid,
            lon_0,
            x_0,
            y_0,
        })
    }

    /// Underlying ellipsoid (semi-major axis `a` is used).
    #[must_use]
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Central meridian in radians.
    #[must_use]
    pub fn lon_0(&self) -> f64 {
        self.lon_0
    }

    /// False easting in meters.
    #[must_use]
    pub fn x_0(&self) -> f64 {
        self.x_0
    }

    /// False northing in meters.
    #[must_use]
    pub fn y_0(&self) -> f64 {
        self.y_0
    }
}

impl Projection for WebMercator {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - POLE_EPS {
            return Err(ProjError::OutOfDomain(
                "WebMercator projection is singular at the poles".to_owned(),
            ));
        }
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let a = self.ellipsoid.a();
        let x = self.x_0 + a * dlam;
        let y = self.y_0 + a * phi.tan().asinh();
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let dlam = (x - self.x_0) / a;
        let psi = (y - self.y_0) / a;
        let lat = psi.sinh().atan();
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, lat)
    }
}
