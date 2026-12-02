// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Conic and cylindrical projections: Equirectangular (`CT_Equirectangular = 17`),
//! Cassini-Soldner (`CT_CassiniSoldner = 18`), American Polyconic (`CT_Polyconic = 22`),
//! Equidistant Conic (`CT_EquidistantConic = 13`), and Miller Cylindrical (`CT_MillerCylindrical = 20`).

use crate::projections::{Projection, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

/// Equirectangular / Equidistant Cylindrical (`CT_Equirectangular = 17`, `+proj=eqc`).
///
/// Matches PROJ / EPSG:1029 ellipsoidal formulation (`x = x_0 + R_c * dlam`,
/// `y = y_0 + M(phi) - M(lat_0)` where `R_c = a * msfn(lat_ts)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equirectangular {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    lat_ts: f64,
    x_0: f64,
    y_0: f64,
    r_c: f64,
    m_0: f64,
}

impl Equirectangular {
    /// Construct an Equirectangular projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        lat_ts: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Equirectangular parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let phi_ts = validate_lat_rad(lat_ts)?;
        let (sin_ts, cos_ts) = phi_ts.sin_cos();
        let r_c = ellipsoid.a() * ellipsoid.msfn(sin_ts, cos_ts);
        if phi_ts.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
            || r_c <= 1.0e-12
            || !r_c.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "Equirectangular lat_ts or scale constant is invalid".to_owned(),
            ));
        }
        let m_0 = ellipsoid.meridional_distance(phi_0);
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            lat_ts: phi_ts,
            x_0,
            y_0,
            r_c,
            m_0,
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

    /// Latitude of true scale in radians.
    #[must_use]
    pub fn lat_ts(&self) -> f64 {
        self.lat_ts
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

impl Projection for Equirectangular {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let x = self.x_0 + self.r_c * dlam;
        let y = self.y_0 + self.ellipsoid.meridional_distance(phi) - self.m_0;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dlam = (x - self.x_0) / self.r_c;
        let m = (y - self.y_0) + self.m_0;
        let phi = self.ellipsoid.inv_meridional_distance(m)?;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}

/// Cassini-Soldner projection (`CT_CassiniSoldner = 18`, `+proj=cass`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CassiniSoldner {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    m_0: f64,
}

impl CassiniSoldner {
    /// Construct a Cassini-Soldner projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid CassiniSoldner parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let m_0 = ellipsoid.meridional_distance(phi_0);
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            m_0,
        })
    }

    fn ell_forward_raw(&self, dlam: f64, phi: f64) -> (f64, f64) {
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            return (0.0, self.ellipsoid.meridional_distance(phi) - self.m_0);
        }
        let (sin_p, cos_p) = phi.sin_cos();
        let tan_p = sin_p / cos_p;
        let nu = self.ellipsoid.prime_vertical_radius(sin_p);
        let a_term = dlam * cos_p;
        let a2 = a_term * a_term;
        let t_term = tan_p * tan_p;
        let c_term = self.ellipsoid.ep2() * cos_p * cos_p;
        let x = nu
            * a_term
            * (1.0 - a2 * t_term / 6.0 * (1.0 + (8.0 - t_term + 8.0 * c_term) * a2 / 20.0));
        let m = self.ellipsoid.meridional_distance(phi);
        let y = m - self.m_0 + nu * tan_p * a2 * (0.5 + (5.0 - t_term + 6.0 * c_term) * a2 / 24.0);
        (x, y)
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

impl Projection for CassiniSoldner {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let (x_rel, y_rel) = if self.ellipsoid.is_sphere() {
            let a = self.ellipsoid.a();
            let (sin_p, cos_p) = phi.sin_cos();
            let (sin_l, cos_l) = dlam.sin_cos();
            let x = a * (cos_p * sin_l).clamp(-1.0, 1.0).asin();
            let y = a * (sin_p.atan2(cos_p * cos_l) - self.lat_0);
            (x, y)
        } else {
            self.ell_forward_raw(dlam, phi)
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
            let dd = dy / a + self.lat_0;
            let xa = dx / a;
            if xa.abs() > core::f64::consts::FRAC_PI_2 + 1.0e-12 {
                return Err(ProjError::OutOfDomain(
                    "CassiniSoldner inverse x exceeds spherical quadrant".to_owned(),
                ));
            }
            let phi = (dd.sin() * xa.cos()).clamp(-1.0, 1.0).asin();
            let dlam = xa.tan().atan2(dd.cos());
            return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi);
        }

        let phi_1 = self.ellipsoid.inv_meridional_distance(self.m_0 + dy)?;
        if phi_1.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-11 {
            return ok_finite_2d(self.lon_0, phi_1);
        }
        let (sin_1, cos_1) = phi_1.sin_cos();
        let tan_1 = sin_1 / cos_1;
        let nu_1 = self.ellipsoid.prime_vertical_radius(sin_1);
        let rho_1 = self.ellipsoid.meridional_radius(sin_1);
        let d = dx / nu_1;
        let d2 = d * d;
        let t_1 = tan_1 * tan_1;
        let mut phi = phi_1 - (nu_1 * tan_1 / rho_1) * d2 * (0.5 - (1.0 + 3.0 * t_1) * d2 / 24.0);
        let mut dlam =
            d * (1.0 - d2 * t_1 / 3.0 + d2 * d2 * t_1 * (1.0 + 3.0 * t_1) / 15.0) / cos_1;

        // 2D Newton polish against the exact forward series for machine-precision round-trips.
        let eps_step = 1.0e-7;
        for _ in 0..8 {
            let (fx, fy) = self.ell_forward_raw(dlam, phi);
            let ex = dx - fx;
            let ey = dy - fy;
            if ex.hypot(ey) <= 1.0e-9 {
                return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), validate_lat_rad(phi)?);
            }
            let (fx_l, fy_l) = self.ell_forward_raw(dlam + eps_step, phi);
            let (fx_p, fy_p) = self.ell_forward_raw(dlam, phi + eps_step);
            let j11 = (fx_l - fx) / eps_step;
            let j21 = (fy_l - fy) / eps_step;
            let j12 = (fx_p - fx) / eps_step;
            let j22 = (fy_p - fy) / eps_step;
            let det = j11 * j22 - j12 * j21;
            if det.abs() <= 1.0e-6 {
                break;
            }
            dlam += (j22 * ex - j12 * ey) / det;
            phi += (-j21 * ex + j11 * ey) / det;
        }
        Err(ProjError::NonConvergence("CassiniSoldner inverse"))
    }
}

/// American Polyconic projection (`CT_Polyconic = 22`, `+proj=poly`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Polyconic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    m_0: f64,
}

impl Polyconic {
    /// Construct an American Polyconic projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Polyconic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let m_0 = ellipsoid.meridional_distance(phi_0);
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            m_0,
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

impl Projection for Polyconic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let a = self.ellipsoid.a();
        let (x, y) = if phi.abs() <= 1.0e-12 {
            (self.x_0 + a * dlam, self.y_0 - self.m_0)
        } else if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            let m_p = self.ellipsoid.meridional_distance(phi);
            (self.x_0, self.y_0 + m_p - self.m_0)
        } else {
            let (sin_p, cos_p) = phi.sin_cos();
            let cot_p = cos_p / sin_p;
            let e_ang = dlam * sin_p;
            let (sin_e, cos_e) = e_ang.sin_cos();
            let nu = self.ellipsoid.prime_vertical_radius(sin_p);
            let m_p = self.ellipsoid.meridional_distance(phi);
            (
                self.x_0 + nu * cot_p * sin_e,
                self.y_0 + (m_p - self.m_0) + nu * cot_p * (1.0 - cos_e),
            )
        };
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let dx = (x - self.x_0) / a;
        let dy = ((y - self.y_0) + self.m_0) / a;
        if dy.abs() <= 1.0e-12 {
            let lon = wrap_lon_rad(self.lon_0 + dx);
            return ok_finite_2d(lon, 0.0);
        }
        if self.ellipsoid.is_sphere() {
            let b_val = dx * dx + dy * dy;
            let mut phi = dy;
            for _ in 0..24 {
                let tan_p = phi.tan();
                let cp = phi.cos();
                let sp = phi.sin();
                let num = dy * (phi * tan_p + 1.0) - phi - 0.5 * (phi * phi + b_val) * tan_p;
                let den = (phi - dy) / tan_p - 1.0;
                if den.abs() < 1.0e-14 {
                    return Err(ProjError::NonConvergence("Polyconic spherical inverse"));
                }
                let dphi = -num / den;
                phi += dphi;
                if dphi.abs() <= 1.0e-13 {
                    let phi_v = validate_lat_rad(phi)?;
                    let dlam = if cp.abs() < 1.0e-12 {
                        0.0
                    } else {
                        (dx * phi_v.tan()).clamp(-1.0, 1.0).asin() / sp
                    };
                    return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi_v);
                }
            }
            return Err(ProjError::NonConvergence("Polyconic spherical inverse"));
        }

        let b_val = dx * dx + dy * dy;
        let es = self.ellipsoid.es();
        // Clean Snyder ellipsoid Polyconic Newton-Raphson (Equations 18-18..18-22):
        let mut phi = dy.clamp(
            -core::f64::consts::FRAC_PI_2 + 1.0e-9,
            core::f64::consts::FRAC_PI_2 - 1.0e-9,
        );
        for _ in 0..30 {
            let (sp, cp) = phi.sin_cos();
            if sp.abs() < 1.0e-14 || cp.abs() < 1.0e-14 {
                return Err(ProjError::OutOfDomain(
                    "Polyconic inverse near singular latitude".to_owned(),
                ));
            }
            let tp = sp / cp;
            let ma = self.ellipsoid.meridional_distance(phi) / a;
            let mp = self.ellipsoid.meridional_radius(sp) / a;
            let s2 = 1.0 - es * sp * sp;
            let c_val = s2.sqrt() * tp;
            let q_poly = ma * ma - 2.0 * dy * ma + b_val;
            let g = c_val * q_poly + 2.0 * (ma - dy);
            let dc_dphi = s2.sqrt() / (cp * cp) - es * sp * sp / s2.sqrt();
            let dg_dphi = dc_dphi * q_poly + c_val * (2.0 * (ma - dy) * mp) + 2.0 * mp;
            if dg_dphi.abs() < 1.0e-14 {
                return Err(ProjError::NonConvergence("Polyconic inverse zero slope"));
            }
            let dphi = -g / dg_dphi;
            phi += dphi;
            if dphi.abs() <= 1.0e-13 {
                let phi_v = validate_lat_rad(phi)?;
                let (sp_v, cp_v) = phi_v.sin_cos();
                let s2_v = (1.0 - es * sp_v * sp_v).sqrt();
                let sin_e = (dx * sp_v * s2_v / cp_v).clamp(-1.0, 1.0);
                let dlam = sin_e.asin() / sp_v;
                return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi_v);
            }
        }
        Err(ProjError::NonConvergence("Polyconic inverse"))
    }
}

/// Equidistant Conic projection (`CT_EquidistantConic = 13`, `+proj=eqdc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquidistantConic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    lat_1: f64,
    lat_2: f64,
    x_0: f64,
    y_0: f64,
    n: f64,
    g_a: f64,
    rho_0: f64,
}

impl EquidistantConic {
    /// Construct an Equidistant Conic projection.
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
                "invalid EquidistantConic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let phi_1 = validate_lat_rad(lat_1)?;
        let phi_2 = validate_lat_rad(lat_2)?;
        if (phi_1 + phi_2).abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "EquidistantConic standard parallels cannot sum to 0".to_owned(),
            ));
        }
        let (sin_1, cos_1) = phi_1.sin_cos();
        let (sin_2, cos_2) = phi_2.sin_cos();
        let m_1 = ellipsoid.msfn(sin_1, cos_1);
        let ml_1 = ellipsoid.meridional_distance(phi_1);
        let n = if (phi_1 - phi_2).abs() <= 1.0e-10 {
            sin_1
        } else {
            let m_2 = ellipsoid.msfn(sin_2, cos_2);
            let ml_2 = ellipsoid.meridional_distance(phi_2);
            ellipsoid.a() * (m_1 - m_2) / (ml_2 - ml_1)
        };
        if n.abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "EquidistantConic cone constant is degenerate (0)".to_owned(),
            ));
        }
        let g_a = ellipsoid.a() * m_1 / n + ml_1;
        let ml_0 = ellipsoid.meridional_distance(phi_0);
        let rho_0 = g_a - ml_0;
        if !g_a.is_finite() || !rho_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "EquidistantConic scale constant overflowed".to_owned(),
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
            g_a,
            rho_0,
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

impl Projection for EquidistantConic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let rho = self.g_a - self.ellipsoid.meridional_distance(phi);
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
        let ml = self.g_a - rho;
        let phi = self.ellipsoid.inv_meridional_distance(ml)?;
        let dlam = if rho.abs() <= 1.0e-12 {
            0.0
        } else {
            let theta = if self.n < 0.0 {
                (-dx).atan2(-dy)
            } else {
                dx.atan2(dy)
            };
            theta / self.n
        };
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}

/// Miller Cylindrical projection (`CT_MillerCylindrical = 20`, `+proj=mill`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Miller {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
}

impl Miller {
    /// Construct a Miller Cylindrical projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Miller parameters".to_owned(),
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

impl Projection for Miller {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let a = self.ellipsoid.a();
        let x = self.x_0 + a * dlam;
        let y = self.y_0 + 1.25 * a * (core::f64::consts::FRAC_PI_4 + 0.4 * phi).tan().ln();
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let dlam = (x - self.x_0) / a;
        let y_norm = (y - self.y_0) / (1.25 * a);
        if y_norm.abs() > 2.303_412_543_376_391 + 1.0e-9 {
            return Err(ProjError::OutOfDomain(
                "Miller inverse y exceeds pole extent".to_owned(),
            ));
        }
        let phi = 2.5 * (y_norm.exp().atan() - core::f64::consts::FRAC_PI_4);
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        let lat = validate_lat_rad(phi)?;
        ok_finite_2d(lon, lat)
    }
}
