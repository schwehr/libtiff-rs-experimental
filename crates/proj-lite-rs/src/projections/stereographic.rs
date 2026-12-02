// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stereographic (`CT_Stereographic = 14`), Polar Stereographic Variants A/B/C
//! (`CT_PolarStereographic = 15`), and Oblique Stereographic Alternative / Roussilhe
//! (`CT_ObliqueStereographic = 16`, `+proj=sterea`).

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StereMode {
    NorthPole,
    SouthPole,
    Equatorial,
    Oblique,
}

/// General Stereographic projection (`CT_Stereographic = 14`, `+proj=stere`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stereographic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    mode: StereMode,
    sin_chi0: f64,
    cos_chi0: f64,
    akm1: f64,
    two_a_k0: f64,
}

fn e4_polar_factor(ell: &Ellipsoid) -> f64 {
    if ell.is_sphere() {
        1.0
    } else {
        let e = ell.e();
        ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt()
    }
}

impl Stereographic {
    /// Construct a general Stereographic projection (with optional `lat_ts` overriding `k_0` at poles).
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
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
                "invalid Stereographic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let mode = if (phi_0 - core::f64::consts::FRAC_PI_2).abs() < 1.0e-10 {
            StereMode::NorthPole
        } else if (phi_0 + core::f64::consts::FRAC_PI_2).abs() < 1.0e-10 {
            StereMode::SouthPole
        } else if phi_0.abs() < 1.0e-10 {
            StereMode::Equatorial
        } else {
            StereMode::Oblique
        };

        let a = ellipsoid.a();
        let (sin_chi0, cos_chi0, akm1, two_a_k0) = match mode {
            StereMode::NorthPole | StereMode::SouthPole => {
                let sign = if matches!(mode, StereMode::NorthPole) {
                    1.0
                } else {
                    -1.0
                };
                let ak = 2.0 * a * k_0 / e4_polar_factor(&ellipsoid);
                (sign, 0.0, ak, ak)
            }
            StereMode::Equatorial | StereMode::Oblique => {
                let chi_0 = ellipsoid.conformal_chi(phi_0);
                let (sc0, cc0) = chi_0.sin_cos();
                let (sp0, cp0) = phi_0.sin_cos();
                let m_0 = ellipsoid.msfn(sp0, cp0);
                let ak = if ellipsoid.is_sphere() {
                    2.0 * a * k_0
                } else {
                    2.0 * a * k_0 * m_0 / cc0
                };
                (sc0, cc0, ak, 2.0 * a * k_0)
            }
        };
        let _ = check_positive_scale(akm1, "Stereographic")?;
        let _ = check_positive_scale(two_a_k0, "Stereographic")?;

        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            k_0,
            x_0,
            y_0,
            mode,
            sin_chi0,
            cos_chi0,
            akm1,
            two_a_k0,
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

impl Projection for Stereographic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let (sin_lam, cos_lam) = dlam.sin_cos();
        let (x_rel, y_rel) = match self.mode {
            StereMode::NorthPole => {
                if (phi + core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                    return Err(ProjError::OutOfDomain(
                        "North Polar Stereographic singular at south pole".to_owned(),
                    ));
                }
                let rho = self.akm1 * self.ellipsoid.tsfn(phi, phi.sin());
                (rho * sin_lam, -rho * cos_lam)
            }
            StereMode::SouthPole => {
                if (phi - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
                    return Err(ProjError::OutOfDomain(
                        "South Polar Stereographic singular at north pole".to_owned(),
                    ));
                }
                let rho = self.akm1 * self.ellipsoid.tsfn(-phi, -phi.sin());
                (rho * sin_lam, rho * cos_lam)
            }
            StereMode::Equatorial | StereMode::Oblique => {
                let chi = self.ellipsoid.conformal_chi(phi);
                let (sin_chi, cos_chi) = chi.sin_cos();
                let denom = 1.0 + self.sin_chi0 * sin_chi + self.cos_chi0 * cos_chi * cos_lam;
                if denom <= 1.0e-12 {
                    return Err(ProjError::OutOfDomain(
                        "Stereographic antipodal singularity".to_owned(),
                    ));
                }
                let scale = self.akm1 / denom;
                let x = scale * cos_chi * sin_lam;
                let y = scale * (self.cos_chi0 * sin_chi - self.sin_chi0 * cos_chi * cos_lam);
                (x, y)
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
        let rho = dx.hypot(dy);
        if rho <= 1.0e-14 {
            return ok_finite_2d(self.lon_0, self.lat_0);
        }
        let (lon, phi) = match self.mode {
            StereMode::NorthPole => {
                let ts = rho / self.akm1;
                let phi = self.ellipsoid.phi2(ts)?;
                let lon = wrap_lon_rad(self.lon_0 + dx.atan2(-dy));
                (lon, phi)
            }
            StereMode::SouthPole => {
                let ts = rho / self.akm1;
                let phi = -self.ellipsoid.phi2(ts)?;
                let lon = wrap_lon_rad(self.lon_0 + dx.atan2(dy));
                (lon, phi)
            }
            StereMode::Equatorial | StereMode::Oblique => {
                let c = 2.0 * (rho / self.akm1).atan();
                let (sin_c, cos_c) = c.sin_cos();
                let sin_chi =
                    (cos_c * self.sin_chi0 + dy * sin_c * self.cos_chi0 / rho).clamp(-1.0, 1.0);
                let chi = sin_chi.asin();
                let phi = self.ellipsoid.inv_conformal_chi(chi)?;
                let dlam =
                    (dx * sin_c).atan2(rho * self.cos_chi0 * cos_c - dy * self.sin_chi0 * sin_c);
                let _ = self.two_a_k0;
                (wrap_lon_rad(self.lon_0 + dlam), phi)
            }
        };
        ok_finite_2d(lon, phi)
    }
}

/// Polar Stereographic (`CT_PolarStereographic = 15`) supporting EPSG Variants A, B, and C.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarStereographic {
    north: bool,
    lat_ts: Option<f64>,
    inner: Stereographic,
}

impl PolarStereographic {
    /// EPSG Polar Stereographic Variant A (`EPSG:9810`): explicit pole `north` and scale `k_0`.
    pub fn new_variant_a(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        north: bool,
        k_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        let lat_0 = if north {
            core::f64::consts::FRAC_PI_2
        } else {
            -core::f64::consts::FRAC_PI_2
        };
        let inner = Stereographic::new(ellipsoid, lon_0, lat_0, k_0, x_0, y_0)?;
        Ok(Self {
            north,
            lat_ts: None,
            inner,
        })
    }

    /// EPSG Polar Stereographic Variant B (`EPSG:9829`): latitude of true scale `lat_ts` (radians).
    pub fn new_variant_b(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_ts: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        let phi_ts = validate_lat_rad(lat_ts)?;
        if phi_ts.abs() < 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "PolarStereographic lat_ts cannot be 0 (equator)".to_owned(),
            ));
        }
        let north = phi_ts > 0.0;
        let s = if north { 1.0 } else { -1.0 };
        let k_0 = if (phi_ts.abs() - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
            1.0
        } else {
            let (sin_ts, cos_ts) = phi_ts.sin_cos();
            let m_f = ellipsoid.msfn(sin_ts, cos_ts);
            let t_f = ellipsoid.tsfn(s * phi_ts, s * sin_ts);
            0.5 * m_f * e4_polar_factor(&ellipsoid) / t_f
        };
        let lat_0 = s * core::f64::consts::FRAC_PI_2;
        let inner = Stereographic::new(ellipsoid, lon_0, lat_0, k_0, x_0, y_0)?;
        Ok(Self {
            north,
            lat_ts: Some(phi_ts),
            inner,
        })
    }

    /// EPSG Polar Stereographic Variant C (`EPSG:9830`): false origin at `(lon_0, lat_ts)`.
    pub fn new_variant_c(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_ts: f64,
        easting_false_origin: f64,
        northing_false_origin: f64,
    ) -> Result<Self, ProjError> {
        if !easting_false_origin.is_finite() || !northing_false_origin.is_finite() {
            return Err(ProjError::InvalidParameter(
                "PolarStereographic Variant C false origin must be finite".to_owned(),
            ));
        }
        let phi_ts = validate_lat_rad(lat_ts)?;
        let north = phi_ts >= 0.0;
        let s = if north { 1.0 } else { -1.0 };
        let (sin_ts, cos_ts) = phi_ts.sin_cos();
        let rho_f = ellipsoid.a() * ellipsoid.msfn(sin_ts, cos_ts);
        Self::new_variant_b(
            ellipsoid,
            lon_0,
            phi_ts,
            easting_false_origin,
            northing_false_origin + s * rho_f,
        )
    }

    /// `true` for North Polar Stereographic, `false` for South Polar Stereographic.
    #[must_use]
    pub fn is_north(&self) -> bool {
        self.north
    }

    /// Latitude of true scale in radians (if constructed via Variant B or C).
    #[must_use]
    pub fn lat_ts(&self) -> Option<f64> {
        self.lat_ts
    }

    /// Underlying [`Stereographic`] projection.
    #[must_use]
    pub fn inner(&self) -> Stereographic {
        self.inner
    }
}

impl Projection for PolarStereographic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        self.inner.forward(lon_rad, lat_rad)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        self.inner.inverse(x, y)
    }
}

/// Oblique Stereographic Alternative / Roussilhe (`CT_ObliqueStereographic = 16`, `+proj=sterea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObliqueStereographic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    r_sphere: f64,
    c_lon: f64,
    k_gauss: f64,
    sin_chi0: f64,
    cos_chi0: f64,
}

impl ObliqueStereographic {
    /// Construct an Oblique Stereographic (Roussilhe) projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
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
                "invalid ObliqueStereographic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let (sin_p0, cos_p0) = phi_0.sin_cos();
        let es = ellipsoid.es();
        let one_es = ellipsoid.one_es();
        let r_sphere = one_es.sqrt() * ellipsoid.a() / (1.0 - es * sin_p0 * sin_p0);
        let c_lon = (1.0 + es * cos_p0.powi(4) / one_es).sqrt();
        let sin_chi0 = (sin_p0 / c_lon).clamp(-1.0, 1.0);
        let chi_0 = sin_chi0.asin();
        let cos_chi0 = chi_0.cos();
        let k_gauss = if ellipsoid.is_sphere() {
            1.0
        } else {
            let e = ellipsoid.e();
            let e_sin0 = e * sin_p0;
            let tan_ratio = if phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
                1.0
            } else {
                (core::f64::consts::FRAC_PI_4 + 0.5 * chi_0).tan()
                    / (core::f64::consts::FRAC_PI_4 + 0.5 * phi_0)
                        .tan()
                        .powf(c_lon)
            };
            tan_ratio / ((1.0 - e_sin0) / (1.0 + e_sin0)).powf(0.5 * c_lon * e)
        };
        let _ = check_positive_scale(r_sphere, "ObliqueStereographic")?;
        let _ = check_positive_scale(2.0 * r_sphere * k_0, "ObliqueStereographic")?;
        let _ = check_positive_scale(k_gauss, "ObliqueStereographic")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            k_0,
            x_0,
            y_0,
            r_sphere,
            c_lon,
            k_gauss,
            sin_chi0,
            cos_chi0,
        })
    }

    fn phi_to_gauss_chi(&self, phi: f64) -> f64 {
        if self.ellipsoid.is_sphere() {
            return phi;
        }
        let e = self.ellipsoid.e();
        let e_sin = e * phi.sin();
        let val = self.k_gauss
            * (core::f64::consts::FRAC_PI_4 + 0.5 * phi)
                .tan()
                .powf(self.c_lon)
            * ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * self.c_lon * e);
        2.0 * val.atan() - core::f64::consts::FRAC_PI_2
    }

    fn gauss_chi_to_phi(&self, chi: f64) -> Result<f64, ProjError> {
        if self.ellipsoid.is_sphere() {
            return Ok(chi);
        }
        let target = ((core::f64::consts::FRAC_PI_4 + 0.5 * chi).tan() / self.k_gauss)
            .powf(1.0 / self.c_lon);
        let e = self.ellipsoid.e();
        let half_e = 0.5 * e;
        let mut phi = 2.0 * target.atan() - core::f64::consts::FRAC_PI_2;
        for _ in 0..24 {
            let e_sin = e * phi.sin();
            let next = 2.0 * (target * ((1.0 + e_sin) / (1.0 - e_sin)).powf(half_e)).atan()
                - core::f64::consts::FRAC_PI_2;
            if (next - phi).abs() <= 1.0e-14 {
                return Ok(next);
            }
            phi = next;
        }
        Err(ProjError::NonConvergence("ObliqueStereographic inverse"))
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

impl Projection for ObliqueStereographic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        if (phi.abs() - core::f64::consts::FRAC_PI_2).abs() < 1.0e-12 {
            let sin_chi = phi.signum();
            let denom = 1.0 + self.sin_chi0 * sin_chi;
            if denom <= 1.0e-12 {
                return Err(ProjError::OutOfDomain(
                    "ObliqueStereographic antipodal pole singularity".to_owned(),
                ));
            }
            let scale = 2.0 * self.r_sphere * self.k_0 / denom;
            let x = self.x_0;
            let y = self.y_0 + scale * self.cos_chi0 * sin_chi;
            return ok_finite_2d(x, y);
        }
        let chi = self.phi_to_gauss_chi(phi);
        let (sin_chi, cos_chi) = chi.sin_cos();
        let lam_s = self.c_lon * dlam;
        let (sin_ls, cos_ls) = lam_s.sin_cos();
        let denom = 1.0 + self.sin_chi0 * sin_chi + self.cos_chi0 * cos_chi * cos_ls;
        if denom <= 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "ObliqueStereographic antipodal singularity".to_owned(),
            ));
        }
        let scale = 2.0 * self.r_sphere * self.k_0 / denom;
        let x = self.x_0 + scale * cos_chi * sin_ls;
        let y = self.y_0 + scale * (self.cos_chi0 * sin_chi - self.sin_chi0 * cos_chi * cos_ls);
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = y - self.y_0;
        let rho = dx.hypot(dy);
        if rho <= 1.0e-14 {
            return ok_finite_2d(self.lon_0, self.lat_0);
        }
        let c = 2.0 * (rho / (2.0 * self.r_sphere * self.k_0)).atan();
        let (sin_c, cos_c) = c.sin_cos();
        let sin_chi = (cos_c * self.sin_chi0 + dy * sin_c * self.cos_chi0 / rho).clamp(-1.0, 1.0);
        let chi = sin_chi.asin();
        let lam_s = (dx * sin_c).atan2(rho * self.cos_chi0 * cos_c - dy * self.sin_chi0 * sin_c);
        let dlam = lam_s / self.c_lon;
        let phi = self.gauss_chi_to_phi(chi)?;
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}
