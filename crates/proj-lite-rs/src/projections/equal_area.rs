// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Equal-area projections: Lambert Azimuthal Equal Area (`CT_LambertAzimEqualArea = 10`),
//! Albers Equal Area (`CT_AlbersEqualArea = 11`), and Cylindrical Equal Area (`CT_CylindricalEqualArea = 28`).

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaeaMode {
    NorthPole,
    SouthPole,
    Equatorial,
    Oblique,
}

/// Lambert Azimuthal Equal Area projection (`CT_LambertAzimEqualArea = 10`, `+proj=laea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertAzimuthalEqualArea {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    mode: LaeaMode,
    rq: f64,
    sin_beta0: f64,
    cos_beta0: f64,
    dd: f64,
    ymf: f64,
    xmf: f64,
}

impl LambertAzimuthalEqualArea {
    /// Construct a Lambert Azimuthal Equal Area projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid LambertAzimuthalEqualArea parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let mode = if (phi_0 - core::f64::consts::FRAC_PI_2).abs() < 1.0e-10 {
            LaeaMode::NorthPole
        } else if (phi_0 + core::f64::consts::FRAC_PI_2).abs() < 1.0e-10 {
            LaeaMode::SouthPole
        } else if phi_0.abs() < 1.0e-10 {
            LaeaMode::Equatorial
        } else {
            LaeaMode::Oblique
        };
        let rq = ellipsoid.authalic_radius();
        let (sin_beta0, cos_beta0, dd, ymf, xmf) = if ellipsoid.is_sphere() {
            let (s0, c0) = phi_0.sin_cos();
            (s0, c0, 1.0, rq, rq)
        } else {
            let beta_0 = ellipsoid.authalic_beta(phi_0);
            let (sb0, cb0) = beta_0.sin_cos();
            let (sin_p0, cos_p0) = phi_0.sin_cos();
            match mode {
                LaeaMode::NorthPole | LaeaMode::SouthPole => (sb0, 0.0, 1.0, rq, rq),
                LaeaMode::Equatorial => {
                    let dd = ellipsoid.a() / rq;
                    (0.0, 1.0, dd, rq / dd, ellipsoid.a())
                }
                LaeaMode::Oblique => {
                    let m_0 = ellipsoid.msfn(sin_p0, cos_p0);
                    let dd = ellipsoid.a() * m_0 / (rq * cb0);
                    (sb0, cb0, dd, rq / dd, rq * dd)
                }
            }
        };
        let _ = check_positive_scale(rq, "LambertAzimuthalEqualArea")?;
        let _ = check_positive_scale(dd, "LambertAzimuthalEqualArea")?;
        let _ = check_positive_scale(ymf, "LambertAzimuthalEqualArea")?;
        let _ = check_positive_scale(xmf, "LambertAzimuthalEqualArea")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            mode,
            rq,
            sin_beta0,
            cos_beta0,
            dd,
            ymf,
            xmf,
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

    /// Latitude of origin in radians.
    #[must_use]
    pub fn lat_0(&self) -> f64 {
        self.lat_0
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

impl Projection for LambertAzimuthalEqualArea {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let (sin_lam, cos_lam) = dlam.sin_cos();
        let (x_rel, y_rel) = if self.ellipsoid.is_sphere() {
            let (sin_phi, cos_phi) = phi.sin_cos();
            let a = self.ellipsoid.a();
            match self.mode {
                LaeaMode::NorthPole => {
                    if (phi + core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal south pole singularity".to_owned(),
                        ));
                    }
                    let cos_half = (core::f64::consts::FRAC_PI_4 + 0.5 * phi).cos();
                    let rho = 2.0 * a * cos_half;
                    (rho * sin_lam, -rho * cos_lam)
                }
                LaeaMode::SouthPole => {
                    if (phi - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal north pole singularity".to_owned(),
                        ));
                    }
                    let sin_half = (core::f64::consts::FRAC_PI_4 + 0.5 * phi).sin();
                    let rho = 2.0 * a * sin_half;
                    (rho * sin_lam, rho * cos_lam)
                }
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    let denom = 1.0 + self.sin_beta0 * sin_phi + self.cos_beta0 * cos_phi * cos_lam;
                    if denom <= 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal point out of domain".to_owned(),
                        ));
                    }
                    let k = a * (2.0 / denom).sqrt();
                    (
                        k * cos_phi * sin_lam,
                        k * (self.cos_beta0 * sin_phi - self.sin_beta0 * cos_phi * cos_lam),
                    )
                }
            }
        } else {
            let sin_phi = phi.sin();
            let q = self.ellipsoid.qsfn(sin_phi);
            let qp = self.ellipsoid.qp();
            let a = self.ellipsoid.a();
            match self.mode {
                LaeaMode::NorthPole => {
                    let diff = (qp - q).max(0.0);
                    if (phi + core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal south pole singularity".to_owned(),
                        ));
                    }
                    let rho = a * diff.sqrt();
                    (rho * sin_lam, -rho * cos_lam)
                }
                LaeaMode::SouthPole => {
                    let sum = (qp + q).max(0.0);
                    if (phi - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal north pole singularity".to_owned(),
                        ));
                    }
                    let rho = a * sum.sqrt();
                    (rho * sin_lam, rho * cos_lam)
                }
                LaeaMode::Equatorial => {
                    let sin_beta = (q / qp).clamp(-1.0, 1.0);
                    let cos_beta = (1.0 - sin_beta * sin_beta).max(0.0).sqrt();
                    let denom = 1.0 + cos_beta * cos_lam;
                    if denom <= 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal point out of domain".to_owned(),
                        ));
                    }
                    let b_fac = (2.0 / denom).sqrt();
                    (
                        self.xmf * b_fac * cos_beta * sin_lam,
                        self.ymf * b_fac * sin_beta,
                    )
                }
                LaeaMode::Oblique => {
                    let sin_beta = (q / qp).clamp(-1.0, 1.0);
                    let cos_beta = (1.0 - sin_beta * sin_beta).max(0.0).sqrt();
                    let denom =
                        1.0 + self.sin_beta0 * sin_beta + self.cos_beta0 * cos_beta * cos_lam;
                    if denom <= 1.0e-12 {
                        return Err(ProjError::OutOfDomain(
                            "LAEA antipodal point out of domain".to_owned(),
                        ));
                    }
                    let b_fac = (2.0 / denom).sqrt();
                    (
                        self.xmf * b_fac * cos_beta * sin_lam,
                        self.ymf
                            * b_fac
                            * (self.cos_beta0 * sin_beta - self.sin_beta0 * cos_beta * cos_lam),
                    )
                }
            }
        };
        let x = self.x_0 + x_rel;
        let y = self.y_0 + y_rel;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = y - self.y_0;
        if self.ellipsoid.is_sphere() {
            let a = self.ellipsoid.a();
            let rho = dx.hypot(dy);
            if rho > 2.0 * a + 1.0e-6 {
                return Err(ProjError::OutOfDomain(
                    "LAEA inverse point outside projection disk".to_owned(),
                ));
            }
            if rho <= 1.0e-14 {
                return ok_finite_2d(self.lon_0, self.lat_0);
            }
            let c = 2.0 * (rho / (2.0 * a)).clamp(-1.0, 1.0).asin();
            let (sin_c, cos_c) = c.sin_cos();
            let phi = (cos_c * self.sin_beta0 + dy * sin_c * self.cos_beta0 / rho)
                .clamp(-1.0, 1.0)
                .asin();
            let dlam = match self.mode {
                LaeaMode::NorthPole => dx.atan2(-dy),
                LaeaMode::SouthPole => dx.atan2(dy),
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    (dx * sin_c).atan2(rho * self.cos_beta0 * cos_c - dy * self.sin_beta0 * sin_c)
                }
            };
            let lon = wrap_lon_rad(self.lon_0 + dlam);
            return ok_finite_2d(lon, phi);
        }

        let a = self.ellipsoid.a();
        let qp = self.ellipsoid.qp();
        let (lon, phi) = match self.mode {
            LaeaMode::NorthPole | LaeaMode::SouthPole => {
                let rho = dx.hypot(dy);
                if rho <= 1.0e-14 {
                    return ok_finite_2d(self.lon_0, self.lat_0);
                }
                let q_mag = rho * rho / (a * a);
                if q_mag > 2.0 * qp + 1.0e-9 {
                    return Err(ProjError::OutOfDomain(
                        "LAEA polar inverse outside projection disk".to_owned(),
                    ));
                }
                let (q, dlam) = if matches!(self.mode, LaeaMode::NorthPole) {
                    (qp - q_mag, dx.atan2(-dy))
                } else {
                    (q_mag - qp, dx.atan2(dy))
                };
                let phi = self.ellipsoid.inv_authalic_q(q)?;
                (wrap_lon_rad(self.lon_0 + dlam), phi)
            }
            LaeaMode::Equatorial | LaeaMode::Oblique => {
                let rho = (dx / self.dd).hypot(self.dd * dy);
                if rho > 2.0 * self.rq + 1.0e-6 {
                    return Err(ProjError::OutOfDomain(
                        "LAEA inverse point outside projection disk".to_owned(),
                    ));
                }
                if rho <= 1.0e-14 {
                    return ok_finite_2d(self.lon_0, self.lat_0);
                }
                let ce = 2.0 * (rho / (2.0 * self.rq)).clamp(-1.0, 1.0).asin();
                let (sin_ce, cos_ce) = ce.sin_cos();
                let sin_beta =
                    cos_ce * self.sin_beta0 + (self.dd * dy * sin_ce / rho) * self.cos_beta0;
                let q = qp * sin_beta;
                let phi = self.ellipsoid.inv_authalic_q(q)?;
                let dlam = (dx * sin_ce).atan2(
                    self.dd * rho * self.cos_beta0 * cos_ce
                        - self.dd * self.dd * dy * self.sin_beta0 * sin_ce,
                );
                (wrap_lon_rad(self.lon_0 + dlam), phi)
            }
        };
        ok_finite_2d(lon, phi)
    }
}

/// Albers Equal Area Conic projection (`CT_AlbersEqualArea = 11`, `+proj=aea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbersEqualArea {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    lat_1: f64,
    lat_2: f64,
    x_0: f64,
    y_0: f64,
    n: f64,
    c: f64,
    rho_0: f64,
    dd_a: f64,
}

impl AlbersEqualArea {
    /// Construct an Albers Equal Area Conic projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        lat_1: f64,
        lat_2: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid AlbersEqualArea parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let phi_1 = validate_lat_rad(lat_1)?;
        let phi_2 = validate_lat_rad(lat_2)?;
        if (phi_1 + phi_2).abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "Albers standard parallels cannot sum to 0".to_owned(),
            ));
        }
        let (sin_1, cos_1) = phi_1.sin_cos();
        let (sin_2, cos_2) = phi_2.sin_cos();
        let m_1 = ellipsoid.msfn(sin_1, cos_1);
        let m1_sq = m_1 * m_1;
        let q_1 = ellipsoid.qsfn(sin_1);
        let n = if (phi_1 - phi_2).abs() <= 1.0e-10 {
            sin_1
        } else {
            let m_2 = ellipsoid.msfn(sin_2, cos_2);
            let q_2 = ellipsoid.qsfn(sin_2);
            if ellipsoid.is_sphere() {
                0.5 * (sin_1 + sin_2)
            } else {
                (m1_sq - m_2 * m_2) / (q_2 - q_1)
            }
        };
        if n.abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "Albers cone factor n is degenerate (0)".to_owned(),
            ));
        }
        let c = m1_sq + n * q_1;
        let q_0 = ellipsoid.qsfn(phi_0.sin());
        let rho_0_sq = c - n * q_0;
        let rho_0 = if rho_0_sq <= 0.0 {
            0.0
        } else {
            ellipsoid.a() * rho_0_sq.sqrt() / n
        };
        let dd_a = ellipsoid.a() / n;
        if !rho_0.is_finite() || !dd_a.is_finite() {
            return Err(ProjError::InvalidParameter(
                "AlbersEqualArea scale constant overflowed".to_owned(),
            ));
        }
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            lat_1: phi_1,
            lat_2: phi_2,
            x_0,
            y_0,
            n,
            c,
            rho_0,
            dd_a,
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

impl Projection for AlbersEqualArea {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let q = self.ellipsoid.qsfn(phi.sin());
        let rho_sq = self.c - self.n * q;
        if rho_sq < -1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "Albers coordinate outside valid cone domain".to_owned(),
            ));
        }
        let rho = if rho_sq <= 0.0 {
            0.0
        } else {
            self.dd_a * rho_sq.sqrt()
        };
        let theta = self.n * dlam;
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
        let dlam = if rho == 0.0 {
            0.0
        } else {
            let theta = if self.n < 0.0 {
                (-dx).atan2(-dy)
            } else {
                dx.atan2(dy)
            };
            theta / self.n
        };
        let rho_n = rho / self.dd_a;
        let q = (self.c - rho_n * rho_n) / self.n;
        let phi = self.ellipsoid.inv_authalic_q(q)?;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}

/// Cylindrical Equal Area projection (`CT_CylindricalEqualArea = 28`, `+proj=cea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylindricalEqualArea {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_ts: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
}

impl CylindricalEqualArea {
    /// Construct Cylindrical Equal Area from latitude of true scale `lat_ts` (radians).
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_ts: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid CylindricalEqualArea parameters".to_owned(),
            ));
        }
        let phi_ts = validate_lat_rad(lat_ts)?;
        if phi_ts.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "CylindricalEqualArea lat_ts cannot be at the pole".to_owned(),
            ));
        }
        let (sin_ts, cos_ts) = phi_ts.sin_cos();
        let k_0 = check_positive_scale(ellipsoid.msfn(sin_ts, cos_ts), "CylindricalEqualArea")?;
        let _ = check_positive_scale(ellipsoid.a() * k_0, "CylindricalEqualArea")?;
        let _ = check_positive_scale(0.5 * ellipsoid.a() / k_0, "CylindricalEqualArea")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_ts: phi_ts,
            k_0,
            x_0,
            y_0,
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

    /// Latitude of true scale in radians.
    #[must_use]
    pub fn lat_ts(&self) -> f64 {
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

impl Projection for CylindricalEqualArea {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let a = self.ellipsoid.a();
        let x = self.x_0 + a * self.k_0 * dlam;
        let q = self.ellipsoid.qsfn(phi.sin());
        let y = self.y_0 + 0.5 * a * q / self.k_0;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let dlam = (x - self.x_0) / (a * self.k_0);
        let q = 2.0 * (y - self.y_0) * self.k_0 / a;
        let phi = self.ellipsoid.inv_authalic_q(q)?;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}
