// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Transverse Mercator (`etmerc` Karney 6th-order `KrÃ¼ger` series), UTM (`1..=60` N/S),
//! and Transverse Mercator South Orientated (`CT_TransvMercator_SouthOrientated = 27`).

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    DEG_TO_RAD, Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad,
    wrap_lon_rad,
};

/// High-accuracy Karney / Engsager-Poder 6th-order Transverse Mercator (`CT_TransverseMercator = 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseMercator {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    rectifying_b: f64,
    m_0: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
    delta: [f64; 6],
}

impl TransverseMercator {
    /// Construct a Transverse Mercator projection.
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
                "invalid TransverseMercator parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let n = ellipsoid.n();
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n2 * n2;
        let n5 = n4 * n;
        let n6 = n3 * n3;

        let rectifying_b = check_positive_scale(
            (ellipsoid.a() / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0),
            "TransverseMercator",
        )?;
        let _ = check_positive_scale(k_0 * rectifying_b, "TransverseMercator")?;
        let alpha = [
            0.5 * n - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4
                - (127.0 / 288.0) * n5
                + (7891.0 / 37800.0) * n6,
            (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4 + (281.0 / 630.0) * n5
                - (1_983_433.0 / 1_935_360.0) * n6,
            (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4
                + (15061.0 / 26880.0) * n5
                + (167_603.0 / 181_440.0) * n6,
            (49561.0 / 161_280.0) * n4 - (179.0 / 168.0) * n5 + (6_601_661.0 / 7_257_600.0) * n6,
            (34729.0 / 80640.0) * n5 - (3_418_889.0 / 1_995_840.0) * n6,
            (212_378_941.0 / 319_334_400.0) * n6,
        ];
        let beta = [
            0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3
                - (1.0 / 360.0) * n4
                - (81.0 / 512.0) * n5
                + (96199.0 / 604_800.0) * n6,
            (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4 + (46.0 / 105.0) * n5
                - (1_118_711.0 / 3_870_720.0) * n6,
            (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4 - (209.0 / 4480.0) * n5
                + (5569.0 / 90720.0) * n6,
            (4397.0 / 161_280.0) * n4 - (11.0 / 504.0) * n5 - (830_251.0 / 7_257_600.0) * n6,
            (4583.0 / 161_280.0) * n5 - (108_847.0 / 3_991_680.0) * n6,
            (20_648_693.0 / 638_668_800.0) * n6,
        ];
        let delta = [
            2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4 + (26.0 / 45.0) * n5
                - (2854.0 / 675.0) * n6,
            (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4
                + (2704.0 / 315.0) * n5
                + (2323.0 / 945.0) * n6,
            (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4 - (1262.0 / 105.0) * n5
                + (73814.0 / 2835.0) * n6,
            (4279.0 / 630.0) * n4 - (332.0 / 35.0) * n5 - (399_572.0 / 14175.0) * n6,
            (4174.0 / 315.0) * n5 - (144_838.0 / 6237.0) * n6,
            (601_676.0 / 22275.0) * n6,
        ];

        let mut tm = Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            k_0,
            x_0,
            y_0,
            rectifying_b,
            m_0: 0.0,
            alpha,
            beta,
            delta,
        };
        tm.m_0 = tm.northing_from_equator(phi_0);
        if !tm.m_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "TransverseMercator origin arc overflowed".to_owned(),
            ));
        }
        Ok(tm)
    }

    #[cold]
    #[inline(never)]
    fn err_tm_domain(msg: &'static str) -> ProjError {
        ProjError::OutOfDomain(msg.to_owned())
    }

    #[inline]
    fn clenshaw_trig_eval(
        coeffs: &[f64; 6],
        sin_2u: f64,
        cos_2u: f64,
        sh_2v: f64,
        ch_2v: f64,
    ) -> (f64, f64) {
        let sr = sin_2u * ch_2v;
        let si = cos_2u * sh_2v;
        let xr = 2.0 * cos_2u * ch_2v;
        let xi = -2.0 * sin_2u * sh_2v;
        let mut hr = 0.0;
        let mut hi = 0.0;
        let mut hr1 = 0.0;
        let mut hi1 = 0.0;
        for &c in coeffs.iter().rev() {
            let hr2 = hr1;
            let hi2 = hi1;
            hr1 = hr;
            hi1 = hi;
            hr = c + (xr * hr1 - xi * hi1) - hr2;
            hi = (xr * hi1 + xi * hr1) - hi2;
        }
        (hr * sr - hi * si, hr * si + hi * sr)
    }

    #[inline]
    fn clenshaw_trig_sum(coeffs: &[f64; 6], u: f64, v: f64) -> (f64, f64) {
        let (sin_2u, cos_2u) = (2.0 * u).sin_cos();
        let e2v = (2.0 * v).exp();
        let inv_e2v = 1.0 / e2v;
        let sh_2v = 0.5 * (e2v - inv_e2v);
        let ch_2v = 0.5 * (e2v + inv_e2v);
        Self::clenshaw_trig_eval(coeffs, sin_2u, cos_2u, sh_2v, ch_2v)
    }

    fn northing_from_equator(&self, phi: f64) -> f64 {
        if phi == 0.0 {
            return 0.0;
        }
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-13 {
            return phi.signum() * self.rectifying_b * core::f64::consts::FRAC_PI_2;
        }
        let (_, xi) = self.raw_forward_angles(0.0, phi);
        self.rectifying_b * xi
    }

    #[inline]
    fn raw_forward_angles(&self, dlam: f64, phi: f64) -> (f64, f64) {
        let (sin_p, cos_p) = phi.sin_cos();
        let tau = sin_p / cos_p;
        let tau_prime = if self.ellipsoid.is_sphere() {
            tau
        } else {
            let e = self.ellipsoid.e();
            let sigma = (e * (e * sin_p).atanh()).sinh();
            tau * (1.0 + sigma * sigma).sqrt() - sigma / cos_p
        };
        let (sin_c, cos_c) = dlam.sin_cos();
        let xi_prime = tau_prime.atan2(cos_c);
        let denom_sq = tau_prime * tau_prime + cos_c * cos_c;
        let denom = denom_sq.sqrt();
        let sh_eta = sin_c / denom;
        let eta_prime = sh_eta.asinh();
        let inv_denom_sq = 1.0 / denom_sq;
        let sin_2u = 2.0 * tau_prime * cos_c * inv_denom_sq;
        let cos_2u = (cos_c * cos_c - tau_prime * tau_prime) * inv_denom_sq;
        let sh_2v = 2.0 * sh_eta * (1.0 + sh_eta * sh_eta).sqrt();
        let ch_2v = 1.0 + 2.0 * sh_eta * sh_eta;
        let (d_xi, d_eta) = Self::clenshaw_trig_eval(&self.alpha, sin_2u, cos_2u, sh_2v, ch_2v);
        (eta_prime + d_eta, xi_prime + d_xi)
    }

    #[inline]
    pub(crate) fn forward_validated(
        &self,
        lon_rad: f64,
        phi: f64,
    ) -> Result<(f64, f64), ProjError> {
        let dlam = wrap_lon_rad(lon_rad - self.lon_0);
        // Handle exact poles cleanly without tan(pi/2) overflow.
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            let pole_arc = phi.signum() * self.rectifying_b * core::f64::consts::FRAC_PI_2;
            let x = self.x_0;
            let y = self.y_0 + self.k_0 * (pole_arc - self.m_0);
            return ok_finite_2d(x, y);
        }
        // Guard equatorial singularity at dlam = +-pi/2.
        if phi.abs() < 1.0e-14 && dlam.cos().abs() < 1.0e-14 {
            return Err(Self::err_tm_domain(
                "TransverseMercator is singular at equator and |dlam| = 90 deg",
            ));
        }
        let (eta, xi) = self.raw_forward_angles(dlam, phi);
        if !eta.is_finite() || !xi.is_finite() {
            return Err(Self::err_tm_domain("TransverseMercator forward overflow"));
        }
        let x = self.x_0 + self.k_0 * self.rectifying_b * eta;
        let y = self.y_0 + self.k_0 * (self.rectifying_b * xi - self.m_0);
        ok_finite_2d(x, y)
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

impl Projection for TransverseMercator {
    #[inline]
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let _ = dlam;
        self.forward_validated(lon_rad, phi)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let eta = (x - self.x_0) / (self.k_0 * self.rectifying_b);
        let xi = ((y - self.y_0) / self.k_0 + self.m_0) / self.rectifying_b;

        let (xi_prime, eta_prime) = if self.ellipsoid.is_sphere() {
            (xi, eta)
        } else {
            let (d_xi, d_eta) = Self::clenshaw_trig_sum(&self.beta, xi, eta);
            (xi - d_xi, eta - d_eta)
        };
        let sh_eta_p = eta_prime.sinh();
        let sh_sq = sh_eta_p * sh_eta_p;
        let ch_sq = 1.0 + sh_sq;
        if !xi_prime.is_finite() || !ch_sq.is_finite() {
            return Err(ProjError::OutOfDomain(
                "TransverseMercator inverse coordinates out of domain".to_owned(),
            ));
        }
        let (sin_xi_p, cos_xi_p) = xi_prime.sin_cos();
        let r_sq = sh_sq + cos_xi_p * cos_xi_p;
        let r = r_sq.sqrt();
        let chi = sin_xi_p.atan2(r);
        let dlam = sh_eta_p.atan2(cos_xi_p);

        let phi = if self.ellipsoid.is_sphere() {
            chi
        } else if self.ellipsoid.es() < 0.05 {
            let inv_ch_sq = 1.0 / ch_sq;
            let sin_2chi = 2.0 * sin_xi_p * r * inv_ch_sq;
            let cos_2chi = (r_sq - sin_xi_p * sin_xi_p) * inv_ch_sq;
            let x2 = 2.0 * cos_2chi;
            let mut b0 = 0.0;
            let mut b1 = 0.0;
            for &c in self.delta.iter().rev() {
                let b2 = b1;
                b1 = b0;
                b0 = c + x2 * b1 - b2;
            }
            chi + b0 * sin_2chi
        } else {
            let tau_prime = sin_xi_p / r;
            let e = self.ellipsoid.e();
            let one_es = self.ellipsoid.one_es();
            let mut tau = tau_prime;
            let tol = 1.0e-14 * tau.abs().max(1.0);
            let mut converged = false;
            for _ in 0..16 {
                let t_hyp = (1.0 + tau * tau).sqrt();
                let sigma = (e * (e * tau / t_hyp).atanh()).sinh();
                let s_hyp = (1.0 + sigma * sigma).sqrt();
                let tau_i = tau * s_hyp - sigma * t_hyp;
                let num = (tau_prime - tau_i) * (1.0 + one_es * tau * tau);
                let den = one_es * (1.0 + tau_i * tau_i).sqrt() * t_hyp;
                let dtau = num / den;
                tau += dtau;
                if dtau.abs() <= tol {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(ProjError::NonConvergence("TransverseMercator inverse"));
            }
            tau.atan()
        };
        let lon = wrap_lon_rad(self.lon_0 + dlam);
        ok_finite_2d(lon, phi)
    }
}

/// Universal Transverse Mercator (`zones 1..=60`, North or South).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Utm {
    zone: u8,
    north: bool,
    inner: TransverseMercator,
}

impl Utm {
    /// Construct a UTM zone projection (`zone` in `1..=60`).
    pub fn new(ellipsoid: Ellipsoid, zone: u8, north: bool) -> Result<Self, ProjError> {
        if !(1..=60).contains(&zone) {
            return Err(ProjError::InvalidParameter(format!(
                "UTM zone must be in 1..=60, got {zone}"
            )));
        }
        let lon_0 = (-183.0 + 6.0 * f64::from(zone)) * DEG_TO_RAD;
        let y_0 = if north { 0.0 } else { 10_000_000.0 };
        let inner = TransverseMercator::new(ellipsoid, lon_0, 0.0, 0.9996, 500_000.0, y_0)?;
        Ok(Self { zone, north, inner })
    }

    #[inline]
    pub(crate) fn forward_validated(
        &self,
        lon_rad: f64,
        phi: f64,
    ) -> Result<(f64, f64), ProjError> {
        self.inner.forward_validated(lon_rad, phi)
    }

    /// Zone number (`1..=60`).
    #[must_use]
    pub fn zone(&self) -> u8 {
        self.zone
    }

    /// `true` for northern hemisphere, `false` for southern hemisphere.
    #[must_use]
    pub fn is_north(&self) -> bool {
        self.north
    }

    /// Underlying [`TransverseMercator`] instance.
    #[must_use]
    pub fn transverse_mercator(&self) -> TransverseMercator {
        self.inner
    }
}

impl Projection for Utm {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        self.inner.forward(lon_rad, lat_rad)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        self.inner.inverse(x, y)
    }
}

/// Transverse Mercator South Orientated (`CT_TransvMercator_SouthOrientated = 27`, `EPSG:9808`).
///
/// Axes increase West and South (`W = x_0 - E_rel`, `S = y_0 - N_rel`) per IOGP GN 7-2 §1.3.5.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseMercatorSouthOrientated {
    x_0: f64,
    y_0: f64,
    inner: TransverseMercator,
}

impl TransverseMercatorSouthOrientated {
    /// Construct a South-Orientated Transverse Mercator projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        k_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        let inner = TransverseMercator::new(ellipsoid, lon_0, lat_0, k_0, 0.0, 0.0)?;
        if !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "false westing/southing must be finite".to_owned(),
            ));
        }
        Ok(Self { x_0, y_0, inner })
    }

    /// Underlying [`TransverseMercator`] (zero-centered origin).
    #[must_use]
    pub fn inner(&self) -> TransverseMercator {
        self.inner
    }

    /// False westing `x_0` in meters.
    #[must_use]
    pub fn x_0(&self) -> f64 {
        self.x_0
    }

    /// False southing `y_0` in meters.
    #[must_use]
    pub fn y_0(&self) -> f64 {
        self.y_0
    }
}

impl Projection for TransverseMercatorSouthOrientated {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let (e_rel, n_rel) = self.inner.forward(lon_rad, lat_rad)?;
        let x = self.x_0 - e_rel;
        let y = self.y_0 - n_rel;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let e_rel = self.x_0 - x;
        let n_rel = self.y_0 - y;
        self.inner.inverse(e_rel, n_rel)
    }
}
