// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Lambert Conformal Conic projections (`1SP`, `2SP`, `1SP Variant B`, and `2SP Belgium`).

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    ARCSEC_TO_RAD, Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad,
    wrap_lon_rad,
};

const BELGIUM_ANGLE_ADJ_RAD: f64 = 29.2985 * ARCSEC_TO_RAD;

/// Lambert Conformal Conic (`CT_LambertConfConic_2SP = 8`, `CT_LambertConfConic_1SP = 9`, Belgium).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertConformalConic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    lat_1: f64,
    lat_2: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    n: f64,
    c_rho: f64,
    rho_0: f64,
    belgian_adj: f64,
}

impl LambertConformalConic {
    /// Construct Lambert Conformal Conic 1SP (`EPSG:9801`, `CT_LambertConfConic_1SP = 9`).
    pub fn new_1sp(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        k_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        Self::new_1sp_variant_b(ellipsoid, lat_0, k_0, lon_0, lat_0, x_0, y_0)
    }

    /// Construct Lambert Conformal Conic 1SP Variant B (`EPSG:1051` / West Orientated or split origins).
    pub fn new_1sp_variant_b(
        ellipsoid: Ellipsoid,
        lat_nat_origin: f64,
        k_0: f64,
        lon_false_origin: f64,
        lat_false_origin: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_false_origin.is_finite()
            || !k_0.is_finite()
            || k_0 <= 0.0
            || !x_0.is_finite()
            || !y_0.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "invalid LambertConformalConic 1SP parameters".to_owned(),
            ));
        }
        let phi_nat = validate_lat_rad(lat_nat_origin)?;
        let phi_0 = validate_lat_rad(lat_false_origin)?;
        if phi_nat.abs() < 1.0e-10 || phi_nat.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "LCC 1SP natural origin latitude cannot be 0 or +-90 deg".to_owned(),
            ));
        }
        let (sin_nat, cos_nat) = phi_nat.sin_cos();
        let n = sin_nat;
        let m_nat = ellipsoid.msfn(sin_nat, cos_nat);
        let t_nat = ellipsoid.tsfn(phi_nat, sin_nat);
        let c_rho = ellipsoid.a() * k_0 * m_nat / (n * t_nat.powf(n));
        let rho_0 = if phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            if phi_0 * n > 0.0 {
                0.0
            } else {
                return Err(ProjError::InvalidParameter(
                    "LCC false origin lies on opposite singular pole".to_owned(),
                ));
            }
        } else {
            c_rho * ellipsoid.tsfn(phi_0, phi_0.sin()).powf(n)
        };
        let _ = check_positive_scale(c_rho.abs(), "LambertConformalConic")?;
        if !rho_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "LambertConformalConic scale constant overflowed".to_owned(),
            ));
        }
        Ok(Self {
            ellipsoid,
            lon_0: lon_false_origin,
            lat_0: phi_0,
            lat_1: phi_nat,
            lat_2: phi_nat,
            k_0,
            x_0,
            y_0,
            n,
            c_rho,
            rho_0,
            belgian_adj: 0.0,
        })
    }

    /// Construct Lambert Conformal Conic 2SP (`EPSG:9802`, `CT_LambertConfConic_2SP = 8`).
    pub fn new_2sp(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        lat_1: f64,
        lat_2: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        Self::new_2sp_with_belgian(ellipsoid, lon_0, lat_0, (lat_1, lat_2), x_0, y_0, 0.0)
    }

    /// Construct Lambert Conformal Conic 2SP Belgium (`EPSG:9803`) with `-29.2985"` rotation.
    pub fn new_belgium(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        lat_1: f64,
        lat_2: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        Self::new_2sp_with_belgian(
            ellipsoid,
            lon_0,
            lat_0,
            (lat_1, lat_2),
            x_0,
            y_0,
            BELGIUM_ANGLE_ADJ_RAD,
        )
    }

    fn new_2sp_with_belgian(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        parallels: (f64, f64),
        x_0: f64,
        y_0: f64,
        belgian_adj: f64,
    ) -> Result<Self, ProjError> {
        let (lat_1, lat_2) = parallels;
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid LambertConformalConic 2SP parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let phi_1 = validate_lat_rad(lat_1)?;
        let phi_2 = validate_lat_rad(lat_2)?;
        if (phi_1 + phi_2).abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "LCC 2SP standard parallels cannot sum to 0".to_owned(),
            ));
        }
        if phi_1.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
            || phi_2.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
        {
            return Err(ProjError::InvalidParameter(
                "LCC 2SP standard parallels cannot be at the poles".to_owned(),
            ));
        }
        let (sin_1, cos_1) = phi_1.sin_cos();
        let t_1 = ellipsoid.tsfn(phi_1, sin_1);
        let m_1 = ellipsoid.msfn(sin_1, cos_1);
        let n = if (phi_1 - phi_2).abs() <= 1.0e-10 {
            sin_1
        } else {
            let (sin_2, cos_2) = phi_2.sin_cos();
            let t_2 = ellipsoid.tsfn(phi_2, sin_2);
            let m_2 = ellipsoid.msfn(sin_2, cos_2);
            (m_1.ln() - m_2.ln()) / (t_1.ln() - t_2.ln())
        };
        if n.abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "LCC cone factor n is degenerate (0)".to_owned(),
            ));
        }
        let c_rho = ellipsoid.a() * m_1 / (n * t_1.powf(n));
        let rho_0 = if phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            if phi_0 * n > 0.0 {
                0.0
            } else {
                return Err(ProjError::InvalidParameter(
                    "LCC false origin lies on opposite singular pole".to_owned(),
                ));
            }
        } else {
            c_rho * ellipsoid.tsfn(phi_0, phi_0.sin()).powf(n)
        };
        let _ = check_positive_scale(c_rho.abs(), "LambertConformalConic")?;
        if !rho_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "LambertConformalConic scale constant overflowed".to_owned(),
            ));
        }
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            lat_1: phi_1,
            lat_2: phi_2,
            k_0: 1.0,
            x_0,
            y_0,
            n,
            c_rho,
            rho_0,
            belgian_adj,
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

    /// Origin latitude in radians.
    #[must_use]
    pub fn lat_0(&self) -> f64 {
        self.lat_0
    }

    /// First standard parallel in radians.
    #[must_use]
    pub fn lat_1(&self) -> f64 {
        self.lat_1
    }

    /// Second standard parallel in radians.
    #[must_use]
    pub fn lat_2(&self) -> f64 {
        self.lat_2
    }

    /// Scale factor (`1.0` for 2SP).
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

    /// Cone constant `n`.
    #[must_use]
    pub fn cone_constant(&self) -> f64 {
        self.n
    }

    /// `true` when constructed with the Belgian Lambert 72 (`-29.2985"`) adjustment.
    #[must_use]
    pub fn is_belgium(&self) -> bool {
        self.belgian_adj != 0.0
    }
}

impl Projection for LambertConformalConic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let rho = if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            if phi * self.n > 0.0 {
                0.0
            } else {
                return Err(ProjError::OutOfDomain(
                    "LCC is infinite at the opposite pole".to_owned(),
                ));
            }
        } else {
            self.c_rho * self.ellipsoid.tsfn(phi, phi.sin()).powf(self.n)
        };
        let theta = self.n * dlam - self.belgian_adj;
        let (sin_t, cos_t) = theta.sin_cos();
        let x = self.x_0 + rho * sin_t;
        let y = self.y_0 + self.rho_0 - rho * cos_t;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = self.rho_0 - (y - self.y_0);
        let rho = dx.hypot(dy) * self.n.signum();
        if rho.abs() <= 1.0e-12 {
            let lat = self.n.signum() * core::f64::consts::FRAC_PI_2;
            return ok_finite_2d(self.lon_0, lat);
        }
        let theta = if self.n < 0.0 {
            (-dx).atan2(-dy)
        } else {
            dx.atan2(dy)
        };
        let t = (rho / self.c_rho).powf(1.0 / self.n);
        let lat = self.ellipsoid.phi2(t)?;
        let dlam = (theta + self.belgian_adj) / self.n;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, lat)
    }
}
