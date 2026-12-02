// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Miscellaneous `GeoTIFF` `CT_*` projections:
//! - New Zealand Map Grid (`CT_NewZealandMapGrid = 26`, `+proj=nzmg`)
//! - Van der Grinten I (`CT_VanDerGrinten = 25`, `+proj=vandg`)
//! - Swiss Oblique Cylindrical (`CT_ObliqueMercator_Rosenmund = 5`, `+proj=somerc`)
//! - Modified Transverse Mercator / Alaska Conformal (`CT_TransvMercator_Modified_Alaska = 2`, `+proj=alsk`)

use crate::projections::{Complex, Projection, check_positive_scale, ok_finite_2d};
use crate::{
    DEG_TO_RAD, Ellipsoid, ProjError, RAD_TO_DEG, check_finite_2d, normalize_dlam,
    validate_lat_rad, wrap_lon_rad,
};

const NZMG_A: [f64; 10] = [
    0.639_917_507_3,
    -0.135_879_761_3,
    0.063_294_409,
    -0.025_268_53,
    0.011_787_9,
    -0.005_516_1,
    0.002_690_6,
    -0.001_333,
    0.000_67,
    -0.000_34,
];

const NZMG_TPHI: [f64; 9] = [
    1.562_701_424_3,
    0.518_540_639_8,
    -0.033_330_98,
    -0.105_290_6,
    -0.036_859_4,
    0.007_317,
    0.012_20,
    0.003_94,
    -0.001_3,
];

const NZMG_B: [Complex; 6] = [
    Complex::new(0.755_785_322_8, 0.0),
    Complex::new(0.249_204_646, 0.003_371_507),
    Complex::new(-0.001_541_739, 0.041_058_560),
    Complex::new(-0.101_629_07, 0.017_276_09),
    Complex::new(-0.266_234_89, -0.362_492_18),
    Complex::new(-0.687_098_3, -1.165_196_7),
];

/// New Zealand Map Grid (`CT_NewZealandMapGrid = 26`, `+proj=nzmg`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewZealandMapGrid {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
}

impl NewZealandMapGrid {
    /// Construct a New Zealand Map Grid projection.
    ///
    /// Canonical NZGD49 defaults: `lon_0 = 173 deg`, `lat_0 = -41 deg`,
    /// `x_0 = 2510000.0`, `y_0 = 6023150.0`, International 1924 ellipsoid.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid NewZealandMapGrid parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
        })
    }

    /// Canonical NZGD49 New Zealand Map Grid (`EPSG:27200` projection parameters).
    pub fn nzgd49() -> Result<Self, ProjError> {
        Self::new(
            Ellipsoid::from_name("intl")?,
            173.0 * DEG_TO_RAD,
            -41.0 * DEG_TO_RAD,
            2_510_000.0,
            6_023_150.0,
        )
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

impl Projection for NewZealandMapGrid {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let dphi = (phi - self.lat_0) * RAD_TO_DEG * 0.036;
        let mut psi = 0.0;
        for &a_k in NZMG_A.iter().rev() {
            psi = (psi + a_k) * dphi;
        }
        let zeta = Complex::new(psi, dlam);
        let mut z = Complex::new(0.0, 0.0);
        for &b_k in NZMG_B.iter().rev() {
            z = z.add(b_k).mul(zeta);
        }
        let a = self.ellipsoid.a();
        let x = self.x_0 + a * z.im;
        let y = self.y_0 + a * z.re;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let z_target = Complex::new((y - self.y_0) / a, (x - self.x_0) / a);
        let mut zeta = z_target;
        let mut converged = false;
        for _ in 0..24 {
            let mut z = Complex::new(0.0, 0.0);
            let mut dz = Complex::new(0.0, 0.0);
            for (idx, (&b_k, deg)) in NZMG_B
                .iter()
                .zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                .enumerate()
                .rev()
            {
                z = z.add(b_k).mul(zeta);
                dz = dz.add(b_k.scale(deg));
                if idx > 0 {
                    dz = dz.mul(zeta);
                }
            }
            let err = z.sub(z_target);
            if err.abs_sq() <= 1.0e-26 {
                converged = true;
                break;
            }
            if dz.abs_sq() <= 1.0e-20 {
                break;
            }
            zeta = zeta.sub(err.div(dz));
        }
        if !converged {
            return Err(ProjError::NonConvergence(
                "NewZealandMapGrid complex inverse",
            ));
        }
        let psi = zeta.re;
        let mut dphi = 0.0;
        for &t_k in NZMG_TPHI.iter().rev() {
            dphi = (dphi + t_k) * psi;
        }
        let phi = self.lat_0 + dphi / (RAD_TO_DEG * 0.036);
        let phi_v = validate_lat_rad(phi)?;
        let lon = wrap_lon_rad(self.lon_0 + zeta.im);
        ok_finite_2d(lon, phi_v)
    }
}

/// Van der Grinten I projection (`CT_VanDerGrinten = 25`, `+proj=vandg`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanDerGrinten {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
}

impl VanDerGrinten {
    /// Construct a Van der Grinten I projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid VanDerGrinten parameters".to_owned(),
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

impl Projection for VanDerGrinten {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let pi = core::f64::consts::PI;
        let pi_a = pi * self.ellipsoid.a();
        let p_2 = (2.0 * phi / pi).abs().clamp(0.0, 1.0);
        if phi.abs() <= 1.0e-12 {
            return ok_finite_2d(self.x_0 + self.ellipsoid.a() * dlam, self.y_0);
        }
        let theta = p_2.asin();
        if dlam.abs() <= 1.0e-12 || p_2 >= 1.0 - 1.0e-12 {
            let y = self.y_0 + phi.signum() * pi_a * (0.5 * theta).tan();
            return ok_finite_2d(self.x_0, y);
        }
        let (sin_t, cos_t) = theta.sin_cos();
        let al = 0.5 * (pi / dlam.abs() - dlam.abs() / pi);
        let al2 = al * al;
        let g_val = cos_t / (sin_t + cos_t - 1.0);
        let p_val = g_val * (2.0 / sin_t - 1.0);
        let p2 = p_val * p_val;
        let p2_al2 = p2 + al2;
        let g2 = g_val * g_val;
        let q_val = al2 + g_val;
        let gp2 = g_val - p2;
        let disc_x = (al2 * gp2 * gp2 - p2_al2 * (g2 - p2)).max(0.0);
        let disc_y = ((al2 + 1.0) * p2_al2 - q_val * q_val).max(0.0);
        let x_out = self.x_0 + dlam.signum() * pi_a * (al * gp2 + disc_x.sqrt()) / p2_al2;
        let y_out = self.y_0 + phi.signum() * pi_a * (p_val * q_val - al * disc_y.sqrt()) / p2_al2;
        ok_finite_2d(x_out, y_out)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let pi = core::f64::consts::PI;
        let pi_a = pi * self.ellipsoid.a();
        let xx = (x - self.x_0) / pi_a;
        let yy = (y - self.y_0) / pi_a;
        let r2 = xx * xx + yy * yy;
        if r2 > 1.0 + 1.0e-10 {
            return Err(ProjError::OutOfDomain(
                "VanDerGrinten inverse lies outside projection disk".to_owned(),
            ));
        }
        if yy.abs() <= 1.0e-12 {
            let lon = wrap_lon_rad(self.lon_0 + xx * pi);
            return ok_finite_2d(lon, 0.0);
        }
        if xx.abs() <= 1.0e-12 {
            let theta = 2.0 * yy.abs().atan();
            let phi = yy.signum() * core::f64::consts::FRAC_PI_2 * theta.sin();
            return ok_finite_2d(self.lon_0, validate_lat_rad(phi)?);
        }
        let x2 = xx * xx;
        let y2 = yy * yy;
        let c1 = -yy.abs() * (1.0 + r2);
        let c2 = c1 - 2.0 * y2 + x2;
        let c3 = -2.0 * c1 + 1.0 + 2.0 * y2 + r2 * r2;
        let d = y2 / c3 + (2.0 * c2.powi(3) / c3.powi(3) - 9.0 * c1 * c2 / (c3 * c3)) / 27.0;
        let a1 = (c1 - c2 * c2 / (3.0 * c3)) / c3;
        let m1 = 2.0 * (-a1 / 3.0).max(0.0).sqrt();
        let cos_arg = (3.0 * d / (a1 * m1)).clamp(-1.0, 1.0);
        let th1 = cos_arg.acos() / 3.0;
        let phi = yy.signum() * pi * (-m1 * (th1 + pi / 3.0).cos() - c2 / (3.0 * c3));
        let disc = (1.0 + 2.0 * (x2 - y2) + r2 * r2).max(0.0);
        let dlam = xx.signum() * pi * (r2 - 1.0 + disc.sqrt()) / (2.0 * xx.abs());
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        let lat = validate_lat_rad(phi)?;
        ok_finite_2d(lon, lat)
    }
}

/// Swiss Oblique Cylindrical / Rosenmund (`CT_ObliqueMercator_Rosenmund = 5`, `+proj=somerc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwissObliqueCylindrical {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    c_lon: f64,
    k_gauss: f64,
    r_k0: f64,
    sin_b0: f64,
    cos_b0: f64,
}

impl SwissObliqueCylindrical {
    /// Construct a Swiss Oblique Cylindrical projection.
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
                "invalid SwissObliqueCylindrical parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        if phi_0.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-10 {
            return Err(ProjError::InvalidParameter(
                "SwissObliqueCylindrical lat_0 cannot be at the pole".to_owned(),
            ));
        }
        let (sin_p0, cos_p0) = phi_0.sin_cos();
        let es = ellipsoid.es();
        let one_es = ellipsoid.one_es();
        let c_lon = (1.0 + es * cos_p0.powi(4) / one_es).sqrt();
        let sin_b0 = (sin_p0 / c_lon).clamp(-1.0, 1.0);
        let b_0 = sin_b0.asin();
        let cos_b0 = b_0.cos();
        let r_k0 = check_positive_scale(
            ellipsoid.a() * k_0 * one_es.sqrt() / (1.0 - es * sin_p0 * sin_p0),
            "SwissObliqueCylindrical",
        )?;
        let iso_p0 = if ellipsoid.is_sphere() {
            sin_p0.atanh()
        } else {
            let e = ellipsoid.e();
            sin_p0.atanh() - e * (e * sin_p0).atanh()
        };
        let k_gauss = (core::f64::consts::FRAC_PI_4 + 0.5 * b_0).tan().ln() - c_lon * iso_p0;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            k_0,
            x_0,
            y_0,
            c_lon,
            k_gauss,
            r_k0,
            sin_b0,
            cos_b0,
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

impl Projection for SwissObliqueCylindrical {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "SwissObliqueCylindrical singular at the poles".to_owned(),
            ));
        }
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let sin_p = phi.sin();
        let iso = if self.ellipsoid.is_sphere() {
            sin_p.atanh()
        } else {
            let e = self.ellipsoid.e();
            sin_p.atanh() - e * (e * sin_p).atanh()
        };
        let s_val = self.c_lon * iso + self.k_gauss;
        let b_lat = 2.0 * s_val.exp().atan() - core::f64::consts::FRAC_PI_2;
        let (sin_b, cos_b) = b_lat.sin_cos();
        let i_lon = self.c_lon * dlam;
        let (sin_i, cos_i) = i_lon.sin_cos();
        let rot_l = sin_i.atan2(self.sin_b0 * (sin_b / cos_b) + self.cos_b0 * cos_i);
        let rot_b = (self.cos_b0 * sin_b - self.sin_b0 * cos_b * cos_i)
            .clamp(-1.0, 1.0)
            .asin();
        if rot_b.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "SwissObliqueCylindrical pseudo-pole singularity".to_owned(),
            ));
        }
        let x = self.x_0 + self.r_k0 * rot_l;
        let y = self.y_0 + self.r_k0 * (core::f64::consts::FRAC_PI_4 + 0.5 * rot_b).tan().ln();
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let rot_l = (x - self.x_0) / self.r_k0;
        let rot_b = 2.0 * ((y - self.y_0) / self.r_k0).exp().atan() - core::f64::consts::FRAC_PI_2;
        let (sin_rb, cos_rb) = rot_b.sin_cos();
        let (sin_rl, cos_rl) = rot_l.sin_cos();
        let sin_b = (self.cos_b0 * sin_rb + self.sin_b0 * cos_rb * cos_rl).clamp(-1.0, 1.0);
        let b_lat = sin_b.asin();
        let cos_b = b_lat.cos();
        let i_lon = (cos_rb * sin_rl).atan2(self.cos_b0 * cos_rb * cos_rl - self.sin_b0 * sin_rb);
        let s_val = (core::f64::consts::FRAC_PI_4 + 0.5 * b_lat).tan().ln();
        let iso = (s_val - self.k_gauss) / self.c_lon;
        let phi = self.ellipsoid.inv_isometric_lat(iso)?;
        let _ = cos_b;
        let lon = wrap_lon_rad(self.lon_0 + i_lon / self.c_lon);
        ok_finite_2d(lon, phi)
    }
}

const ALSK_SPHERE_COEFFS: [Complex; 6] = [
    Complex::new(0.997_252_3, 0.0),
    Complex::new(0.004_117_5, -0.005_251_3),
    Complex::new(-0.007_460_6, 0.004_812_5),
    Complex::new(-0.196_825_3, -0.015_378_3),
    Complex::new(0.063_687_1, 0.140_802_7),
    Complex::new(0.293_738_4, -0.366_097_6),
];

const ALSK_COEFFS: [Complex; 6] = [
    Complex::new(0.994_530_3, 0.0),
    Complex::new(0.002_740_4, -0.005_208_3),
    Complex::new(-0.007_272_1, 0.004_818_1),
    Complex::new(-0.193_252_6, -0.015_108_9),
    Complex::new(0.064_267_5, 0.138_122_6),
    Complex::new(0.288_458_6, -0.358_280_2),
];

/// Modified Transverse Mercator / Alaska Conformal (`CT_TransvMercator_Modified_Alaska = 2`, `+proj=alsk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlaskaConformal {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    sin_chi0: f64,
    cos_chi0: f64,
}

impl AlaskaConformal {
    /// Construct Modified Stereographic of Alaska (`lat_0 = 64 N`, `lon_0 = -152 W`).
    pub fn new(ellipsoid: Ellipsoid, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid AlaskaConformal false origin".to_owned(),
            ));
        }
        let lon_0 = -152.0 * DEG_TO_RAD;
        let lat_0 = 64.0 * DEG_TO_RAD;
        let chi_0 = ellipsoid.conformal_chi(lat_0);
        let (sin_chi0, cos_chi0) = chi_0.sin_cos();
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0,
            x_0,
            y_0,
            sin_chi0,
            cos_chi0,
        })
    }

    /// Underlying ellipsoid.
    #[must_use]
    pub fn ellipsoid(&self) -> Ellipsoid {
        self.ellipsoid
    }

    /// Central meridian (`-152 deg` in radians).
    #[must_use]
    pub fn lon_0(&self) -> f64 {
        self.lon_0
    }

    /// Origin latitude (`64 deg` in radians).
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

impl Projection for AlaskaConformal {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let chi = self.ellipsoid.conformal_chi(phi);
        let (sin_c, cos_c) = chi.sin_cos();
        let (sin_l, cos_l) = dlam.sin_cos();
        let g = self.sin_chi0 * sin_c + self.cos_chi0 * cos_c * cos_l;
        if 1.0 + g <= 1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "AlaskaConformal antipodal singularity".to_owned(),
            ));
        }
        let sf = 2.0 / (1.0 + g);
        let xp = sf * cos_c * sin_l;
        let yp = sf * (self.cos_chi0 * sin_c - self.sin_chi0 * cos_c * cos_l);
        let coeffs = if self.ellipsoid.is_sphere() {
            &ALSK_SPHERE_COEFFS
        } else {
            &ALSK_COEFFS
        };
        let zeta = Complex::new(yp, xp);
        let mut poly = Complex::new(0.0, 0.0);
        for &a_k in coeffs.iter().rev() {
            poly = poly.add(a_k).mul(zeta);
        }
        let semi_major = self.ellipsoid.a();
        let east = self.x_0 + semi_major * poly.im;
        let north = self.y_0 + semi_major * poly.re;
        ok_finite_2d(east, north)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let coeffs = if self.ellipsoid.is_sphere() {
            &ALSK_SPHERE_COEFFS
        } else {
            &ALSK_COEFFS
        };
        let a = self.ellipsoid.a();
        let w_target = Complex::new((y - self.y_0) / a, (x - self.x_0) / a);
        let mut zeta = w_target;
        let mut converged = false;
        for _ in 0..24 {
            let mut w = Complex::new(0.0, 0.0);
            let mut dw = Complex::new(0.0, 0.0);
            for (idx, (&a_k, deg)) in coeffs
                .iter()
                .zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                .enumerate()
                .rev()
            {
                w = w.add(a_k).mul(zeta);
                dw = dw.add(a_k.scale(deg));
                if idx > 0 {
                    dw = dw.mul(zeta);
                }
            }
            let err = w.sub(w_target);
            if err.abs_sq() <= 1.0e-26 {
                converged = true;
                break;
            }
            if dw.abs_sq() <= 1.0e-20 {
                break;
            }
            zeta = zeta.sub(err.div(dw));
        }
        if !converged {
            return Err(ProjError::NonConvergence("AlaskaConformal complex inverse"));
        }
        let yp = zeta.re;
        let xp = zeta.im;
        let rho = xp.hypot(yp);
        if rho <= 1.0e-14 {
            return ok_finite_2d(self.lon_0, self.lat_0);
        }
        let c = 2.0 * (0.5 * rho).atan();
        let (sin_c, cos_c) = c.sin_cos();
        let chi = (cos_c * self.sin_chi0 + yp * sin_c * self.cos_chi0 / rho)
            .clamp(-1.0, 1.0)
            .asin();
        let dlam = (xp * sin_c).atan2(rho * self.cos_chi0 * cos_c - yp * self.sin_chi0 * sin_c);
        let phi = self.ellipsoid.inv_conformal_chi(chi)?;
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi)
    }
}
