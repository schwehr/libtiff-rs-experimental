// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Oblique Mercator projections: Hotine Variant A & Variant B, two-point & spherical
//! (`CT_ObliqueMercator = 3`, `CT_ObliqueMercator_Spherical = 6`, `9815`),
//! and Laborde Oblique Mercator (`CT_ObliqueMercator_Laborde = 4`).

use crate::projections::{Complex, Projection, check_positive_scale, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

/// Hotine Oblique Mercator (`CT_ObliqueMercator = 3`, `9815`, `CT_ObliqueMercator_Spherical = 6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObliqueMercator {
    ellipsoid: Ellipsoid,
    lonc: f64,
    lat_0: f64,
    alpha: f64,
    gamma: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    no_uoff: bool,
    no_rot: bool,
    b_const: f64,
    a_const: f64,
    e_const: f64,
    lam_0: f64,
    gamma_0: f64,
    u_c: f64,
    sin_gamma: f64,
    cos_gamma: f64,
}

impl ObliqueMercator {
    /// Construct Oblique Mercator by central point + azimuth (`Variant A` if `no_uoff = true`,
    /// `Variant B` if `no_uoff = false`). If `gamma` is `None`, defaults to `alpha`.
    #[expect(clippy::too_many_arguments)]
    pub fn new_azimuth(
        ellipsoid: Ellipsoid,
        lonc: f64,
        lat_0: f64,
        alpha: f64,
        gamma: Option<f64>,
        k_0: f64,
        x_0: f64,
        y_0: f64,
        no_uoff: bool,
        no_rot: bool,
    ) -> Result<Self, ProjError> {
        if !lonc.is_finite()
            || !alpha.is_finite()
            || !k_0.is_finite()
            || k_0 <= 0.0
            || !x_0.is_finite()
            || !y_0.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "invalid ObliqueMercator parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        if phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "ObliqueMercator lat_0 cannot be at the pole".to_owned(),
            ));
        }
        let gamma_val = gamma.unwrap_or(alpha);
        if !gamma_val.is_finite() {
            return Err(ProjError::InvalidParameter(
                "ObliqueMercator gamma must be finite".to_owned(),
            ));
        }
        if phi_0.abs() < 1.0e-10 && alpha.cos().abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "ObliqueMercator cannot have both lat_0=0 and alpha=+-90 deg".to_owned(),
            ));
        }

        let (sin_p0, cos_p0) = phi_0.sin_cos();
        let es = ellipsoid.es();
        let one_es = ellipsoid.one_es();
        let b_const = (1.0 + es * cos_p0.powi(4) / one_es).sqrt();
        let a_const = check_positive_scale(
            ellipsoid.a() * b_const * k_0 * one_es.sqrt() / (1.0 - es * sin_p0 * sin_p0),
            "ObliqueMercator",
        )?;
        let d_raw = b_const * one_es.sqrt() / (cos_p0 * (1.0 - es * sin_p0 * sin_p0).sqrt());
        let d_const = d_raw.max(1.0);
        let sgn = if phi_0 < 0.0 { -1.0 } else { 1.0 };
        let f_const = d_const + sgn * (d_const * d_const - 1.0).max(0.0).sqrt();
        let t_0 = ellipsoid.tsfn(phi_0, sin_p0);
        let e_const = f_const * t_0.powf(b_const);
        let g_const = 0.5 * (f_const - 1.0 / f_const);
        let gamma_0 = (alpha.sin() / d_const).clamp(-1.0, 1.0).asin();
        let near_right_angle = (alpha.abs() - core::f64::consts::FRAC_PI_2).abs() < 1.0e-10;
        let lam_0 = if near_right_angle {
            lonc - sgn * alpha.signum() * core::f64::consts::FRAC_PI_2 / b_const
        } else {
            let arg = (g_const * gamma_0.tan()).clamp(-1.0, 1.0);
            lonc - arg.asin() / b_const
        };

        let (sin_gamma, cos_gamma) = gamma_val.sin_cos();
        let mut om = Self {
            ellipsoid,
            lonc,
            lat_0: phi_0,
            alpha,
            gamma: gamma_val,
            k_0,
            x_0,
            y_0,
            no_uoff,
            no_rot,
            b_const,
            a_const,
            e_const,
            lam_0,
            gamma_0,
            u_c: 0.0,
            sin_gamma,
            cos_gamma,
        };
        if !no_uoff {
            om.u_c = if near_right_angle {
                sgn * (a_const / b_const)
                    * (d_const * d_const - 1.0)
                        .max(0.0)
                        .sqrt()
                        .atan2(alpha.cos().abs())
            } else {
                om.raw_uv(lonc, phi_0)?.0
            };
        }
        Ok(om)
    }

    /// Construct Oblique Mercator from two points `(lat_1, lon_1)` and `(lat_2, lon_2)`.
    #[expect(clippy::too_many_arguments)]
    pub fn new_two_point(
        ellipsoid: Ellipsoid,
        lat_0: f64,
        lat_1: f64,
        lon_1: f64,
        lat_2: f64,
        lon_2: f64,
        k_0: f64,
        x_0: f64,
        y_0: f64,
        no_uoff: bool,
        no_rot: bool,
    ) -> Result<Self, ProjError> {
        if !lon_1.is_finite()
            || !lon_2.is_finite()
            || !k_0.is_finite()
            || k_0 <= 0.0
            || !x_0.is_finite()
            || !y_0.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "invalid two-point ObliqueMercator parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let phi_1 = validate_lat_rad(lat_1)?;
        let phi_2 = validate_lat_rad(lat_2)?;
        if (phi_1 - phi_2).abs() < 1.0e-10
            || phi_1.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
            || phi_2.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
            || phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10
        {
            return Err(ProjError::InvalidParameter(
                "two-point ObliqueMercator requires distinct non-polar latitudes".to_owned(),
            ));
        }
        let (sin_p0, cos_p0) = phi_0.sin_cos();
        let es = ellipsoid.es();
        let one_es = ellipsoid.one_es();
        let b_const = (1.0 + es * cos_p0.powi(4) / one_es).sqrt();
        let a_const = check_positive_scale(
            ellipsoid.a() * b_const * k_0 * one_es.sqrt() / (1.0 - es * sin_p0 * sin_p0),
            "ObliqueMercator",
        )?;
        let d_raw = b_const * one_es.sqrt() / (cos_p0 * (1.0 - es * sin_p0 * sin_p0).sqrt());
        let d_const = d_raw.max(1.0);
        let sgn = if phi_0 < 0.0 { -1.0 } else { 1.0 };
        let f_const = d_const + sgn * (d_const * d_const - 1.0).max(0.0).sqrt();
        let t_0 = ellipsoid.tsfn(phi_0, sin_p0);
        let e_const = f_const * t_0.powf(b_const);

        let h_val = ellipsoid.tsfn(phi_1, phi_1.sin()).powf(b_const);
        let l_val = ellipsoid.tsfn(phi_2, phi_2.sin()).powf(b_const);
        let p_val = (l_val - h_val) / (l_val + h_val);
        let j_val = (e_const * e_const - h_val * l_val) / (e_const * e_const + h_val * l_val);
        let dl12 = wrap_lon_rad(lon_1 - lon_2);
        let lam_0 = wrap_lon_rad(
            0.5 * (lon_1 + lon_2) - (j_val * (0.5 * b_const * dl12).tan() / p_val).atan() / b_const,
        );
        let dl1 = wrap_lon_rad(lon_1 - lam_0);
        let gamma_0 = (2.0 * (b_const * dl1).sin() / (e_const / h_val - h_val / e_const)).atan();
        let alpha = (d_const * gamma_0.sin()).clamp(-1.0, 1.0).asin();
        let g_const = 0.5 * (f_const - 1.0 / f_const);
        let lonc_center =
            wrap_lon_rad(lam_0 + (g_const * gamma_0.tan()).clamp(-1.0, 1.0).asin() / b_const);
        let u_c = if phi_0.abs() > 1.0e-10 {
            (a_const / b_const) * g_const.atan2(alpha.cos())
        } else {
            0.0
        };
        let (sin_gamma, cos_gamma) = alpha.sin_cos();
        let om = Self {
            ellipsoid,
            lonc: lonc_center,
            lat_0: phi_0,
            alpha,
            gamma: alpha,
            k_0,
            x_0,
            y_0,
            no_uoff,
            no_rot,
            b_const,
            a_const,
            e_const,
            lam_0,
            gamma_0,
            u_c,
            sin_gamma,
            cos_gamma,
        };
        Ok(om)
    }

    fn raw_uv(&self, lon_rad: f64, phi: f64) -> Result<(f64, f64), ProjError> {
        let dlam = normalize_dlam(lon_rad, self.lam_0, false)?;
        let (sin_g0, cos_g0) = self.gamma_0.sin_cos();
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            let u_pole =
                self.a_const * (phi.signum() * core::f64::consts::FRAC_PI_2) / self.b_const;
            let s_val = if phi > 0.0 { 1.0 } else { -1.0 };
            let u_val = s_val * sin_g0;
            if u_val.abs() >= 1.0 - 1.0e-12 {
                return Err(ProjError::OutOfDomain(
                    "ObliqueMercator pole hits cylinder asymptote".to_owned(),
                ));
            }
            let v_pole = 0.5 * self.a_const * ((1.0 - u_val) / (1.0 + u_val)).ln() / self.b_const;
            return Ok((u_pole, v_pole));
        }
        let ts = self.ellipsoid.tsfn(phi, phi.sin());
        let q_val = self.e_const / ts.powf(self.b_const);
        let s_hyp = 0.5 * (q_val - 1.0 / q_val);
        let c_hyp = 0.5 * (q_val + 1.0 / q_val);
        let (sin_bl, cos_bl) = (self.b_const * dlam).sin_cos();
        let u_cap = (-sin_bl * cos_g0 + s_hyp * sin_g0) / c_hyp;
        if u_cap.abs() >= 1.0 - 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "ObliqueMercator coordinate on cylinder infinity".to_owned(),
            ));
        }
        let v_coord = 0.5 * self.a_const * ((1.0 - u_cap) / (1.0 + u_cap)).ln() / self.b_const;
        let u_coord =
            self.a_const * (s_hyp * cos_g0 + sin_bl * sin_g0).atan2(cos_bl) / self.b_const;
        Ok((u_coord, v_coord))
    }

    /// Underlying ellipsoid.
    #[must_use]
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Central longitude in radians.
    #[must_use]
    pub fn lonc(&self) -> f64 {
        self.lonc
    }

    /// Origin latitude in radians.
    #[must_use]
    pub fn lat_0(&self) -> f64 {
        self.lat_0
    }

    /// Azimuth of initial line in radians.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Rectified grid azimuth in radians.
    #[must_use]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Scale factor on the initial line.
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

    /// Whether center offset `u_c` is suppressed (`true` for Hotine Variant A).
    #[must_use]
    pub fn no_uoff(&self) -> bool {
        self.no_uoff
    }

    /// Whether rectified rotation is disabled.
    #[must_use]
    pub fn no_rot(&self) -> bool {
        self.no_rot
    }
}

impl Projection for ObliqueMercator {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let (u, v) = self.raw_uv(lon_rad, phi)?;
        let (x, y) = if self.no_rot {
            (self.x_0 + u, self.y_0 + v)
        } else {
            let u_adj = u - self.u_c;
            (
                self.x_0 + v * self.cos_gamma + u_adj * self.sin_gamma,
                self.y_0 + u_adj * self.cos_gamma - v * self.sin_gamma,
            )
        };
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = y - self.y_0;
        let (u_coord, v_coord) = if self.no_rot {
            (dx, dy)
        } else {
            (
                dx * self.sin_gamma + dy * self.cos_gamma + self.u_c,
                dx * self.cos_gamma - dy * self.sin_gamma,
            )
        };
        let q_p = (-self.b_const * v_coord / self.a_const).exp();
        let s_p = 0.5 * (q_p - 1.0 / q_p);
        let t_p = 0.5 * (q_p + 1.0 / q_p);
        let (sin_bu, cos_bu) = (self.b_const * u_coord / self.a_const).sin_cos();
        let (sin_g0, cos_g0) = self.gamma_0.sin_cos();
        let u_p = (s_p * sin_g0 + sin_bu * cos_g0) / t_p;
        if (u_p.abs() - 1.0).abs() <= 1.0e-12 {
            return ok_finite_2d(self.lam_0, u_p.signum() * core::f64::consts::FRAC_PI_2);
        }
        let ts = (self.e_const / ((1.0 + u_p) / (1.0 - u_p)).sqrt()).powf(1.0 / self.b_const);
        let phi = self.ellipsoid.phi2(ts)?;
        let dlam = (sin_bu * sin_g0 - s_p * cos_g0).atan2(cos_bu) / self.b_const;
        let lon = wrap_lon_rad(self.lam_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}

/// Madagascar Laborde Oblique Mercator projection (`CT_ObliqueMercator_Laborde = 4`, `+proj=labrd`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Laborde {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    azimuth: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    b_const: f64,
    c_const: f64,
    r_sphere: f64,
    sin_phis: f64,
    cos_phis: f64,
    g_coeff: Complex,
}

impl Laborde {
    /// Construct a Laborde Oblique Mercator projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        azimuth: f64,
        k_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite()
            || !azimuth.is_finite()
            || !k_0.is_finite()
            || k_0 <= 0.0
            || !x_0.is_finite()
            || !y_0.is_finite()
        {
            return Err(ProjError::InvalidParameter(
                "invalid Laborde parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        if phi_0.abs() < 1.0e-10 || phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "Laborde lat_0 cannot be 0 or +-90 deg".to_owned(),
            ));
        }
        let (sin_p0, cos_p0) = phi_0.sin_cos();
        let es = ellipsoid.es();
        let one_es = ellipsoid.one_es();
        let b_const = (1.0 + es * cos_p0.powi(4) / one_es).sqrt();
        let phi_s = (sin_p0 / b_const).clamp(-1.0, 1.0).asin();
        let (sin_phis, cos_phis) = phi_s.sin_cos();
        let r_sphere = check_positive_scale(
            ellipsoid.a() * k_0 * one_es.sqrt() / (1.0 - es * sin_p0 * sin_p0),
            "Laborde",
        )?;
        let e = ellipsoid.e();
        let iso_p0 = if ellipsoid.is_sphere() {
            sin_p0.atanh()
        } else {
            sin_p0.atanh() - e * (e * sin_p0).atanh()
        };
        let c_const = (core::f64::consts::FRAC_PI_4 + 0.5 * phi_s).tan().ln() - b_const * iso_p0;
        let g_coeff =
            Complex::new(1.0 - (2.0 * azimuth).cos(), (2.0 * azimuth).sin()).scale(1.0 / 12.0);
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            azimuth,
            k_0,
            x_0,
            y_0,
            b_const,
            c_const,
            r_sphere,
            sin_phis,
            cos_phis,
            g_coeff,
        })
    }

    fn phi_to_conformal_lat(&self, phi: f64) -> f64 {
        let sin_p = phi.sin();
        let q = if self.ellipsoid.is_sphere() {
            self.b_const * sin_p.atanh() + self.c_const
        } else {
            let e = self.ellipsoid.e();
            self.b_const * (sin_p.atanh() - e * (e * sin_p).atanh()) + self.c_const
        };
        2.0 * q.exp().atan() - core::f64::consts::FRAC_PI_2
    }

    fn conformal_lat_to_phi(&self, lat_s: f64) -> Result<f64, ProjError> {
        let q = (core::f64::consts::FRAC_PI_4 + 0.5 * lat_s).tan().ln();
        let iso_target = (q - self.c_const) / self.b_const;
        self.ellipsoid.inv_isometric_lat(iso_target)
    }

    /// Underlying ellipsoid.
    #[must_use]
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Central longitude in radians.
    #[must_use]
    pub fn lon_0(&self) -> f64 {
        self.lon_0
    }

    /// Origin latitude in radians.
    #[must_use]
    pub fn lat_0(&self) -> f64 {
        self.lat_0
    }

    /// Azimuth in radians.
    #[must_use]
    pub fn azimuth(&self) -> f64 {
        self.azimuth
    }

    /// Central scale factor.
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

impl Projection for Laborde {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "Laborde projection singular at the poles".to_owned(),
            ));
        }
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let lat_s = self.phi_to_conformal_lat(phi);
        let dl_s = self.b_const * dlam;
        let (sin_ls, cos_ls) = lat_s.sin_cos();
        let (sin_dl, cos_dl) = dl_s.sin_cos();
        let x_s = cos_ls * sin_dl;
        let y_s = self.cos_phis * sin_ls - self.sin_phis * cos_ls * cos_dl;
        let z_s = self.sin_phis * sin_ls + self.cos_phis * cos_ls * cos_dl;
        if 1.0 + z_s <= 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "Laborde antipodal sphere singularity".to_owned(),
            ));
        }
        let v1 = Complex::new(y_s, x_s).scale(1.0 / (1.0 + z_s));
        let w = v1.atan().scale(2.0);
        let w3 = w.mul(w).mul(w);
        let z = w.add(self.g_coeff.mul(w3));
        let x = self.x_0 + self.r_sphere * z.im;
        let y = self.y_0 + self.r_sphere * z.re;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let z_target = Complex::new(
            (y - self.y_0) / self.r_sphere,
            (x - self.x_0) / self.r_sphere,
        );
        // Newton solve z_target = w + g_coeff * w^3 with derivative 1 + 3 * g_coeff * w^2.
        let mut w = z_target;
        let mut converged = false;
        for _ in 0..20 {
            let w2 = w.mul(w);
            let f_val = w.add(self.g_coeff.mul(w2).mul(w)).sub(z_target);
            if f_val.abs_sq() <= 1.0e-28 {
                converged = true;
                break;
            }
            let df = Complex::new(1.0, 0.0).add(self.g_coeff.mul(w2).scale(3.0));
            if df.abs_sq() <= 1.0e-20 {
                break;
            }
            w = w.sub(f_val.div(df));
        }
        if !converged {
            return Err(ProjError::NonConvergence("Laborde complex cubic inverse"));
        }
        let v1 = w.scale(0.5).tan();
        let v1_sq = v1.abs_sq();
        let denom = 1.0 + v1_sq;
        let y_s = 2.0 * v1.re / denom;
        let x_s = 2.0 * v1.im / denom;
        let z_s = (1.0 - v1_sq) / denom;
        let sin_ls = (self.sin_phis * z_s + self.cos_phis * y_s).clamp(-1.0, 1.0);
        let lat_s = sin_ls.asin();
        let dl_s = x_s.atan2(self.cos_phis * z_s - self.sin_phis * y_s);
        let phi = self.conformal_lat_to_phi(lat_s)?;
        let lon = wrap_lon_rad(self.lon_0 + dl_s / self.b_const);
        ok_finite_2d(lon, phi)
    }
}
