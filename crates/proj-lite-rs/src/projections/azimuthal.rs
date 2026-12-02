// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Azimuthal projections: Azimuthal Equidistant (`CT_AzimuthalEquidistant = 12`),
//! Orthographic (`CT_Orthographic = 21`), and Gnomonic (`CT_Gnomonic = 19`).

use crate::projections::{Projection, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, check_finite_2d, normalize_dlam, validate_lat_rad, wrap_lon_rad,
};

fn sum_sin_series(x: f64, coeffs: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (mult, &c) in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0].into_iter().zip(coeffs) {
        acc += c * (mult * x).sin();
    }
    acc
}

fn c1_coeffs(eps: f64) -> [f64; 6] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    let e6 = e3 * e3;
    [
        -0.5 * eps + (3.0 / 16.0) * e3 - e5 / 32.0,
        -e2 / 16.0 + e4 / 32.0 - (9.0 / 2048.0) * e6,
        -e3 / 48.0 + (3.0 / 256.0) * e5,
        -(5.0 / 512.0) * e4 + (3.0 / 512.0) * e6,
        -(7.0 / 1280.0) * e5,
        -(7.0 / 2048.0) * e6,
    ]
}

fn c1p_coeffs(eps: f64) -> [f64; 6] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    let e6 = e3 * e3;
    [
        0.5 * eps - (9.0 / 32.0) * e3 + (205.0 / 1536.0) * e5,
        (5.0 / 16.0) * e2 - (37.0 / 96.0) * e4 + (1335.0 / 4096.0) * e6,
        (29.0 / 96.0) * e3 - (75.0 / 128.0) * e5,
        (539.0 / 1536.0) * e4 - (2391.0 / 2560.0) * e6,
        (3467.0 / 7680.0) * e5,
        (38081.0 / 61440.0) * e6,
    ]
}

fn a1_factor(eps: f64) -> f64 {
    let e2 = eps * eps;
    let t = e2 * (0.25 + e2 * (1.0 / 64.0 + e2 / 256.0));
    1.0 + (t + eps) / (1.0 - eps)
}

fn a3_factor(n: f64, eps: f64) -> f64 {
    let a1 = (n - 1.0) * 0.5;
    let a2 = (n * (3.0 * n - 1.0) - 2.0) / 8.0;
    let a3 = ((-n - 3.0) * n - 1.0) / 16.0;
    let a4 = (-2.0 * n - 3.0) / 64.0;
    let a5 = -3.0 / 128.0;
    1.0 + eps * (a1 + eps * (a2 + eps * (a3 + eps * (a4 + eps * a5))))
}

fn c3_coeffs(n: f64, eps: f64) -> [f64; 5] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    [
        eps * ((1.0 - n) * 0.25
            + eps
                * (n * (1.0 - n) * 0.25
                    + eps
                        * ((3.0 + n * (-1.0 - 5.0 * n)) / 64.0
                            + eps * ((2.0 + n * (-2.0 - 2.0 * n)) / 128.0 + eps / 512.0)))),
        e2 * ((2.0 - 3.0 * n + n * n) / 32.0
            + eps
                * ((1.0 + n * (1.0 - 6.0 * n)) / 32.0
                    + eps
                        * ((3.0 + n * (-1.0 - 8.0 * n)) / 256.0 + eps * (1.0 - 2.0 * n) / 256.0))),
        e3 * ((5.0 + n * (-9.0 - 2.0 * n)) / 192.0
            + eps * ((5.0 + n * (-3.0 - 10.0 * n)) / 384.0 + eps * (1.0 - 5.0 * n) / 512.0)),
        e4 * ((7.0 + n * (-14.0 - 5.0 * n)) / 512.0 + eps * (7.0 - 10.0 * n) / 1024.0),
        e5 * (21.0 - 24.0 * n) / 2560.0,
    ]
}

fn c2_coeffs(eps: f64) -> [f64; 6] {
    let e2 = eps * eps;
    let e3 = e2 * eps;
    let e4 = e2 * e2;
    let e5 = e4 * eps;
    let e6 = e3 * e3;
    [
        0.5 * eps + (1.0 / 16.0) * e3 + e5 / 32.0,
        (3.0 / 16.0) * e2 + (1.0 / 32.0) * e4 + (9.0 / 2048.0) * e6,
        (5.0 / 48.0) * e3 + (5.0 / 256.0) * e5,
        (35.0 / 512.0) * e4 + (7.0 / 512.0) * e6,
        (63.0 / 1280.0) * e5,
        (77.0 / 2048.0) * e6,
    ]
}

fn a2_factor(eps: f64) -> f64 {
    let e2 = eps * eps;
    (1.0 - eps) * (1.0 + e2 * (0.25 + e2 * (9.0 / 64.0 + (25.0 / 256.0) * e2)))
}

fn geodesic_direct_full(
    ell: &Ellipsoid,
    lon1: f64,
    lat1: f64,
    azi1: f64,
    s12: f64,
) -> (f64, f64, f64, f64) {
    let (sa1, ca1) = azi1.sin_cos();
    geodesic_direct_full_sc(ell, lon1, lat1, sa1, ca1, s12)
}

fn geodesic_direct_full_sc(
    ell: &Ellipsoid,
    lon1: f64,
    lat1: f64,
    sa1: f64,
    ca1: f64,
    s12: f64,
) -> (f64, f64, f64, f64) {
    let flat = ell.f();
    let f1 = 1.0 - flat;
    let third_flat = ell.n();
    let ep2 = ell.ep2();
    let semi_minor = ell.b();

    let (sin_p1, cos_p1) = lat1.sin_cos();
    let norm_r = (f1 * sin_p1).hypot(cos_p1);
    let sb1 = f1 * sin_p1 / norm_r;
    let cb1 = cos_p1 / norm_r;
    let sa0 = cb1 * sa1;
    let ca0 = (cb1 * ca1).hypot(sb1);
    let sig1 = sb1.atan2(cb1 * ca1);
    let omg1 = (sa0 * sig1.sin()).atan2(sig1.cos());
    let k2 = ep2 * ca0 * ca0;
    let eps = k2 / (2.0 * (1.0 + (1.0 + k2).sqrt()) + k2);
    let a1 = a1_factor(eps);
    let a2 = a2_factor(eps);
    let c1 = c1_coeffs(eps);
    let c1p = c1p_coeffs(eps);
    let c2 = c2_coeffs(eps);
    let b11 = sum_sin_series(sig1, &c1);
    let tau12 = s12 / (semi_minor * a1);
    let s_t = sig1 + b11;
    let sig12 = tau12 + sum_sin_series(s_t + tau12, &c1p) - sum_sin_series(s_t, &c1p);
    let sig2 = sig1 + sig12;
    let (sin_s2, cos_s2) = sig2.sin_cos();
    let sb2 = ca0 * sin_s2;
    let cb2 = sa0.hypot(ca0 * cos_s2);
    let lat2 = sb2.atan2(f1 * cb2);
    let omg2 = (sa0 * sin_s2).atan2(cos_s2);
    let domg = (omg2 - omg1).sin().atan2((omg2 - omg1).cos());
    let c3 = c3_coeffs(third_flat, eps);
    let a3 = a3_factor(third_flat, eps);
    let lam12 =
        domg - flat * sa0 * (a3 * sig12 + sum_sin_series(sig2, &c3) - sum_sin_series(sig1, &c3));
    let lon2 = wrap_lon_rad(lon1 + lam12);

    let (ss1, cs1) = sig1.sin_cos();
    let (ssig12, csig12) = sig12.sin_cos();
    let dn1 = (1.0 + k2 * ss1 * ss1).sqrt();
    let dn2 = (1.0 + k2 * sin_s2 * sin_s2).sqrt();
    let b12 = sum_sin_series(sig2, &c1);
    let b21 = sum_sin_series(sig1, &c2);
    let b22 = sum_sin_series(sig2, &c2);
    let j12 = (a1 - a2) * sig12 + (a1 * (b12 - b11) - a2 * (b22 - b21));
    let m12 = semi_minor * (dn2 * cs1 * sin_s2 - dn1 * ss1 * cos_s2 - cs1 * cos_s2 * j12);
    let term_t = k2 * (sin_s2 - ss1) * (sin_s2 + ss1) / (dn1 + dn2);
    let big_m12 = csig12 + (term_t * sin_s2 - cos_s2 * j12) * ss1 / dn1;
    let _ = ssig12;
    (lon2, lat2, m12, big_m12)
}

fn eval_geodesic_lambda12(
    ell: &Ellipsoid,
    sb1: f64,
    cb1: f64,
    sb2: f64,
    cb2: f64,
    salp1: f64,
    calp1: f64,
) -> (f64, f64, f64, f64) {
    let flat = ell.f();
    let f1 = 1.0 - flat;
    let third_flat = ell.n();
    let ep2 = ell.ep2();
    let semi_minor = ell.b();

    let salp0 = cb1 * salp1;
    let calp0 = (cb1 * calp1).hypot(sb1);
    let cbet_diff_sq = if sb1 < -0.5 {
        (cb2 - cb1) * (cb2 + cb1)
    } else {
        (sb1 - sb2) * (sb1 + sb2)
    };
    let calp2_sq = (cb1 * calp1).powi(2) + cbet_diff_sq;
    let calp2_exact = calp2_sq.max(0.0).sqrt() / cb2;

    let ssig1 = sb1 / calp0;
    let csig1 = (cb1 * calp1) / calp0;
    let ssig2 = sb2 / calp0;
    let csig2 = (cb2 * calp2_exact) / calp0;
    let sig1 = ssig1.atan2(csig1);
    let sig2 = ssig2.atan2(csig2);

    let term_a = ssig2 * csig1;
    let term_b = csig2 * ssig1;
    let ssig12 = if (sb2 <= 0.0 && calp1 >= 0.0) || (sb2 > 0.0 && calp1 < 0.0) {
        let denom = (-(term_a + term_b)).max(1.0e-300);
        let ratio_sq = if sb1 < -0.5 {
            ((cb2 - cb1) / calp0) * ((cb2 + cb1) / calp0)
        } else {
            ((sb1 - sb2) / calp0) * ((sb1 + sb2) / calp0)
        };
        (ratio_sq / denom).max(0.0)
    } else {
        (term_a - term_b).max(0.0)
    };
    let csig12 = (csig2 * csig1 + ssig2 * ssig1).clamp(-1.0, 1.0);
    let sig12 = ssig12.atan2(csig12);

    let somg12 = salp0 * ssig12;
    let comg12 = csig2 * csig1 + salp0 * salp0 * ssig2 * ssig1;
    let domg = somg12.atan2(comg12);

    let k2 = ep2 * calp0 * calp0;
    let eps = k2 / (2.0 * (1.0 + (1.0 + k2).sqrt()) + k2);
    let a1 = a1_factor(eps);
    let a2 = a2_factor(eps);
    let c1 = c1_coeffs(eps);
    let c2 = c2_coeffs(eps);
    let c3 = c3_coeffs(third_flat, eps);
    let a3 = a3_factor(third_flat, eps);
    let lam12 =
        domg - flat * salp0 * (a3 * sig12 + sum_sin_series(sig2, &c3) - sum_sin_series(sig1, &c3));

    let b11 = sum_sin_series(sig1, &c1);
    let b12 = sum_sin_series(sig2, &c1);
    let b21 = sum_sin_series(sig1, &c2);
    let b22 = sum_sin_series(sig2, &c2);
    let s12 = semi_minor * (a1 * (sig12 + b12 - b11));
    let j12 = (a1 - a2) * sig12 + (a1 * (b12 - b11) - a2 * (b22 - b21));
    let dn1 = (1.0 + k2 * ssig1 * ssig1).sqrt();
    let dn2 = (1.0 + k2 * ssig2 * ssig2).sqrt();
    let m12_over_b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * j12;
    let dlam12_dalp = if cb2 * calp2_exact > 1.0e-15 * calp0 {
        f1 * m12_over_b / (cb2 * calp2_exact)
    } else {
        -2.0 * f1 * dn1 / sb1
    };
    (lam12, s12, dlam12_dalp, calp2_exact)
}

#[inline]
fn normalize_sc(s: f64, c: f64) -> (f64, f64) {
    let n = s.hypot(c);
    if n > 0.0 { (s / n, c / n) } else { (1.0, 0.0) }
}

#[inline]
fn angle_gt(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 * b.1 - a.1 * b.0 > 0.0
}

fn geodesic_inverse_sc(
    ell: &Ellipsoid,
    lon1: f64,
    lat1: f64,
    lon2: f64,
    lat2: f64,
) -> Result<(f64, f64, f64), ProjError> {
    let dlam = wrap_lon_rad(lon2 - lon1);
    if dlam.abs() <= 1.0e-15 && (lat2 - lat1).abs() <= 1.0e-15 {
        return Ok((0.0, 0.0, 1.0));
    }
    let flat = ell.f();
    let f1 = 1.0 - flat;
    let semi_minor = ell.b();
    let semi_major = ell.a();

    let (sin_p1, cos_p1) = lat1.sin_cos();
    let (sin_p2, cos_p2) = lat2.sin_cos();
    let r1 = (f1 * sin_p1).hypot(cos_p1);
    let r2 = (f1 * sin_p2).hypot(cos_p2);
    let sb1 = f1 * sin_p1 / r1;
    let cb1 = cos_p1 / r1;
    let sb2 = f1 * sin_p2 / r2;
    let cb2 = cos_p2 / r2;

    // Meridian / polar special cases.
    if dlam.abs() <= 1.0e-14 || cb1 <= 1.0e-14 || cb2 <= 1.0e-14 {
        if cb1 <= 1.0e-14 {
            let dist = (ell.meridional_distance(lat1) - ell.meridional_distance(lat2)).abs();
            let azi1 = if lat1 >= 0.0 {
                core::f64::consts::PI - dlam
            } else {
                dlam
            };
            let (sa, ca) = azi1.sin_cos();
            return Ok((dist, sa, ca));
        }
        if cb2 <= 1.0e-14 {
            let dist = (ell.meridional_distance(lat2) - ell.meridional_distance(lat1)).abs();
            let (sa, ca) = if lat2 >= 0.0 { (0.0, 1.0) } else { (0.0, -1.0) };
            return Ok((dist, sa, ca));
        }
    }

    let lon_sign = if dlam < 0.0 { -1.0 } else { 1.0 };
    let abs_dlam = dlam.abs();

    // Equatorial special case: lat1 == lat2 == 0 causes sig1 = sig2 = 0 in the oblique loop.
    if lat1 == 0.0 && lat2 == 0.0 {
        if abs_dlam <= core::f64::consts::PI * f1 {
            return Ok((semi_major * abs_dlam, lon_sign, 0.0));
        }
        if (abs_dlam - core::f64::consts::PI).abs() <= 1.0e-14 {
            return Ok((
                2.0 * ell.meridional_distance(core::f64::consts::FRAC_PI_2),
                0.0,
                1.0,
            ));
        }
        let ep2 = ell.ep2();
        let third_flat = ell.n();
        let mut lo_c = 0.0_f64;
        let mut hi_c = 1.0_f64;
        for _ in 0..80 {
            let mid_c = 0.5 * (lo_c + hi_c);
            #[expect(clippy::float_cmp)]
            if mid_c == lo_c || mid_c == hi_c {
                break;
            }
            let sa1 = (1.0 - mid_c * mid_c).max(0.0).sqrt();
            let k2 = ep2 * mid_c * mid_c;
            let eps = k2 / (2.0 * (1.0 + (1.0 + k2).sqrt()) + k2);
            let lam12 = core::f64::consts::PI * (1.0 - flat * sa1 * a3_factor(third_flat, eps));
            if lam12 < abs_dlam {
                lo_c = mid_c;
            } else {
                hi_c = mid_c;
            }
        }
        let ca1 = 0.5 * (lo_c + hi_c);
        let sa1 = (1.0 - ca1 * ca1).max(0.0).sqrt();
        let k2 = ep2 * ca1 * ca1;
        let eps = k2 / (2.0 * (1.0 + (1.0 + k2).sqrt()) + k2);
        let s12 = semi_minor * core::f64::consts::PI * a1_factor(eps);
        return Ok((s12, lon_sign * sa1, ca1));
    }

    let swapp = lat1.abs() < lat2.abs();
    let (p1, _p2, mut sb_a, cb_a, mut sb_b, cb_b) = if swapp {
        (lat2, lat1, sb2, cb2, sb1, cb1)
    } else {
        (lat1, lat2, sb1, cb1, sb2, cb2)
    };
    let latsign = if p1 > 0.0 { -1.0 } else { 1.0 };
    if latsign < 0.0 {
        sb_a = -sb_a;
        sb_b = -sb_b;
    }

    let (s_dl, c_dl) = abs_dlam.sin_cos();
    let half_dl = 0.5 * abs_dlam;
    let salp1_raw = cb_b * s_dl;
    let calp1_raw = if c_dl >= 0.0 {
        let s_half = half_dl.sin();
        (cb_a * sb_b - sb_a * cb_b) + 2.0 * sb_a * cb_b * s_half * s_half
    } else {
        let c_half = half_dl.cos();
        let sum_sb = if sb_b <= 0.0 {
            cb_a * sb_b + sb_a * cb_b
        } else {
            (sb_b - sb_a) * (sb_b + sb_a) / (cb_a * sb_b - sb_a * cb_b)
        };
        sum_sb - 2.0 * sb_a * cb_b * c_half * c_half
    };
    let (mut salp1, mut calp1) = normalize_sc(salp1_raw, calp1_raw);

    // Hybrid safeguarded Newton-bisection on the upper semicircle (salp1 >= 0):
    // lo has err >= 0 (larger alp1), hi has err <= 0 (smaller alp1).
    let mut lo = (0.0_f64, -1.0_f64);
    let mut hi = (0.0_f64, 1.0_f64);
    let mut converged = false;
    let mut final_s12 = 0.0;
    let mut final_calp2 = 0.0;

    for iter in 0..120 {
        let cur = (salp1, calp1);
        let (lam12, s12, d_lam_d_alp, calp2_e) =
            eval_geodesic_lambda12(ell, sb_a, cb_a, sb_b, cb_b, salp1, calp1);
        let err = lam12 - abs_dlam;
        final_s12 = s12;
        final_calp2 = calp2_e;
        if err.abs() <= 1.0e-13 {
            converged = true;
            break;
        }
        if err > 0.0 {
            lo = cur;
        } else {
            hi = cur;
        }
        let newton_cand = if iter < 10 && d_lam_d_alp.abs() >= 1.0e-14 {
            let dalp = (err / d_lam_d_alp).clamp(-0.5, 0.5);
            let (sd, cd) = (-dalp).sin_cos();
            let cand = normalize_sc(salp1 * cd + calp1 * sd, calp1 * cd - salp1 * sd);
            (cand.0 >= 0.0 && angle_gt(lo, cand) && angle_gt(cand, hi)).then_some(cand)
        } else {
            None
        };
        let next = if let Some(cand) = newton_cand {
            cand
        } else if lo.1 < -1.0e-12 && hi.1 > 1.0e-12 {
            (1.0, 0.0)
        } else {
            let mid = normalize_sc(lo.0 + hi.0, lo.1 + hi.1);
            if mid == lo || mid == hi {
                converged = true;
                break;
            }
            mid
        };
        salp1 = next.0;
        calp1 = next.1;
    }
    if !converged {
        return Err(ProjError::NonConvergence(
            "AzimuthalEquidistant geodesic inverse",
        ));
    }

    let (mut out_sa, mut out_ca) = if swapp {
        normalize_sc(cb_a * salp1 / cb_b, -final_calp2)
    } else {
        (salp1, calp1)
    };
    if latsign < 0.0 {
        out_ca = -out_ca;
    }
    out_sa *= lon_sign;
    Ok((final_s12, out_sa, out_ca))
}

/// Azimuthal Equidistant projection (`CT_AzimuthalEquidistant = 12`, `+proj=aeqd`).
///
/// Uses exact spherical trigonometry for spheres, meridional arc for polar origins,
/// and Karney's ellipsoidal geodesic formulation for oblique/equatorial ellipsoids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AzimuthalEquidistant {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    sin_phi0: f64,
    cos_phi0: f64,
    pole_arc: f64,
    is_north_pole: bool,
    is_south_pole: bool,
}

impl AzimuthalEquidistant {
    /// Construct an Azimuthal Equidistant projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid AzimuthalEquidistant parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let (sin_phi0, cos_phi0) = phi_0.sin_cos();
        let is_north_pole = (phi_0 - core::f64::consts::FRAC_PI_2).abs() < 1.0e-11;
        let is_south_pole = (phi_0 + core::f64::consts::FRAC_PI_2).abs() < 1.0e-11;
        let pole_arc = ellipsoid.meridional_distance(core::f64::consts::FRAC_PI_2);
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            sin_phi0,
            cos_phi0,
            pole_arc,
            is_north_pole,
            is_south_pole,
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

impl Projection for AzimuthalEquidistant {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        if self.is_north_pole || self.is_south_pole {
            let rho = if self.is_north_pole {
                self.pole_arc - self.ellipsoid.meridional_distance(phi)
            } else {
                self.pole_arc + self.ellipsoid.meridional_distance(phi)
            };
            let (sin_l, cos_l) = dlam.sin_cos();
            let sign_y = if self.is_north_pole { -1.0 } else { 1.0 };
            let x = self.x_0 + rho * sin_l;
            let y = self.y_0 + sign_y * rho * cos_l;
            return ok_finite_2d(x, y);
        }
        if self.ellipsoid.is_sphere() {
            let (sin_p, cos_p) = phi.sin_cos();
            let (sin_l, cos_l) = dlam.sin_cos();
            let y_num = self.cos_phi0 * sin_p - self.sin_phi0 * cos_p * cos_l;
            let x_num = cos_p * sin_l;
            let sin_c = x_num.hypot(y_num);
            let cos_c = self.sin_phi0 * sin_p + self.cos_phi0 * cos_p * cos_l;
            let c = sin_c.atan2(cos_c);
            if c <= 1.0e-15 {
                return ok_finite_2d(self.x_0, self.y_0);
            }
            if (c - core::f64::consts::PI).abs() <= 1.0e-12 {
                return Err(ProjError::OutOfDomain(
                    "AzimuthalEquidistant antipodal point has non-unique azimuth".to_owned(),
                ));
            }
            let k = self.ellipsoid.a() * c / sin_c;
            let x = self.x_0 + k * x_num;
            let y = self.y_0 + k * y_num;
            return ok_finite_2d(x, y);
        }

        let (s12, sa, ca) =
            geodesic_inverse_sc(&self.ellipsoid, self.lon_0, self.lat_0, lon_rad, phi)?;
        let x = self.x_0 + s12 * sa;
        let y = self.y_0 + s12 * ca;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = y - self.y_0;
        let rho = dx.hypot(dy);
        if rho <= 1.0e-12 {
            return ok_finite_2d(self.lon_0, self.lat_0);
        }
        if self.is_north_pole || self.is_south_pole {
            if rho > 2.0 * self.pole_arc + 1.0e-6 {
                return Err(ProjError::OutOfDomain(
                    "AzimuthalEquidistant polar inverse exceeds antipode".to_owned(),
                ));
            }
            let m = if self.is_north_pole {
                self.pole_arc - rho
            } else {
                rho - self.pole_arc
            };
            let phi = self.ellipsoid.inv_meridional_distance(m)?;
            let dlam = if self.is_north_pole {
                dx.atan2(-dy)
            } else {
                dx.atan2(dy)
            };
            return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi);
        }
        if self.ellipsoid.is_sphere() {
            let a = self.ellipsoid.a();
            let c = rho / a;
            if c > core::f64::consts::PI + 1.0e-9 {
                return Err(ProjError::OutOfDomain(
                    "AzimuthalEquidistant inverse radius exceeds pi * R".to_owned(),
                ));
            }
            let (sin_c, cos_c) = c.sin_cos();
            let phi = (cos_c * self.sin_phi0 + dy * sin_c * self.cos_phi0 / rho)
                .clamp(-1.0, 1.0)
                .asin();
            let dlam = (dx * sin_c).atan2(rho * self.cos_phi0 * cos_c - dy * self.sin_phi0 * sin_c);
            return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi);
        }

        if rho > 2.0 * self.pole_arc + 1.0e-6 {
            return Err(ProjError::OutOfDomain(
                "AzimuthalEquidistant inverse exceeds maximum geodesic distance".to_owned(),
            ));
        }
        let azi1 = dx.atan2(dy);
        let (lon, lat, _, _) =
            geodesic_direct_full(&self.ellipsoid, self.lon_0, self.lat_0, azi1, rho);
        ok_finite_2d(lon, lat)
    }
}

/// Orthographic projection (`CT_Orthographic = 21`, `+proj=ortho`).
///
/// Supports both spherical and full ellipsoidal (`EPSG:9840`) formulations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orthographic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    sin_phi0: f64,
    cos_phi0: f64,
    nu_0: f64,
    x0_ecef: f64,
    z0_ecef: f64,
}

impl Orthographic {
    /// Construct an Orthographic projection.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Orthographic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let (sin_phi0, cos_phi0) = phi_0.sin_cos();
        let nu_0 = ellipsoid.prime_vertical_radius(sin_phi0);
        let x0_ecef = nu_0 * cos_phi0;
        let z0_ecef = nu_0 * ellipsoid.one_es() * sin_phi0;
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            sin_phi0,
            cos_phi0,
            nu_0,
            x0_ecef,
            z0_ecef,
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

impl Projection for Orthographic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let (sin_p, cos_p) = phi.sin_cos();
        let (sin_l, cos_l) = dlam.sin_cos();
        let cos_c = self.sin_phi0 * sin_p + self.cos_phi0 * cos_p * cos_l;
        if cos_c < -1.0e-12 {
            return Err(ProjError::OutOfDomain(
                "Orthographic point lies on hidden hemisphere".to_owned(),
            ));
        }
        let nu = self.ellipsoid.prime_vertical_radius(sin_p);
        let x = self.x_0 + nu * cos_p * sin_l;
        let y = self.y_0
            + nu * (self.cos_phi0 * sin_p - self.sin_phi0 * cos_p * cos_l)
            + self.ellipsoid.es() * (self.nu_0 * self.sin_phi0 - nu * sin_p) * self.cos_phi0;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let dx = x - self.x_0;
        let dy = y - self.y_0;
        let a = self.ellipsoid.a();
        if self.ellipsoid.is_sphere() {
            let rho = dx.hypot(dy);
            if rho > a * (1.0 + 1.0e-11) {
                return Err(ProjError::OutOfDomain(
                    "Orthographic inverse outside sphere disk".to_owned(),
                ));
            }
            if rho <= 1.0e-14 {
                return ok_finite_2d(self.lon_0, self.lat_0);
            }
            let sin_c = (rho / a).clamp(0.0, 1.0);
            let cos_c = (1.0 - sin_c * sin_c).max(0.0).sqrt();
            let phi = (cos_c * self.sin_phi0 + dy * sin_c * self.cos_phi0 / rho)
                .clamp(-1.0, 1.0)
                .asin();
            let dlam = (dx * sin_c).atan2(rho * self.cos_phi0 * cos_c - dy * self.sin_phi0 * sin_c);
            return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi);
        }

        if dx.hypot(dy) > a * (1.0 + 1.0e-6) {
            return Err(ProjError::OutOfDomain(
                "Orthographic inverse point outside ellipsoid disk".to_owned(),
            ));
        }

        // Exact 3D ray-ellipsoid intersection along view normal n0 = (cos_phi0, 0, sin_phi0).
        let inv_one_es = 1.0 / self.ellipsoid.one_es();
        let px0 = self.x0_ecef - dy * self.sin_phi0;
        let py0 = dx;
        let pz0 = self.z0_ecef + dy * self.cos_phi0;

        let qa = self.cos_phi0 * self.cos_phi0 + self.sin_phi0 * self.sin_phi0 * inv_one_es;
        let qb = 2.0 * (px0 * self.cos_phi0 + pz0 * self.sin_phi0 * inv_one_es);
        let qc = px0 * px0 + py0 * py0 + pz0 * pz0 * inv_one_es - a * a;
        let disc = qb * qb - 4.0 * qa * qc;
        if !disc.is_finite() || disc < -1.0e-4 * a * a {
            return Err(ProjError::OutOfDomain(
                "Orthographic inverse point outside ellipsoid disk".to_owned(),
            ));
        }
        let t = (-qb + disc.max(0.0).sqrt()) / (2.0 * qa);
        let gx = px0 + t * self.cos_phi0;
        let gy = py0;
        let gz = pz0 + t * self.sin_phi0;
        let lon = wrap_lon_rad(self.lon_0 + gy.atan2(gx));
        let lat = gz.atan2(self.ellipsoid.one_es() * gx.hypot(gy));
        ok_finite_2d(lon, lat)
    }
}

/// Gnomonic projection (`CT_Gnomonic = 19`, `+proj=gnom`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gnomonic {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    sin_phi0: f64,
    cos_phi0: f64,
}

impl Gnomonic {
    /// Construct a Gnomonic projection using `ellipsoid.a()` as the sphere radius.
    pub fn new(
        ellipsoid: Ellipsoid,
        lon_0: f64,
        lat_0: f64,
        x_0: f64,
        y_0: f64,
    ) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Gnomonic parameters".to_owned(),
            ));
        }
        let phi_0 = validate_lat_rad(lat_0)?;
        let (sin_phi0, cos_phi0) = phi_0.sin_cos();
        Ok(Self {
            ellipsoid,
            lon_0,
            lat_0: phi_0,
            x_0,
            y_0,
            sin_phi0,
            cos_phi0,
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

impl Projection for Gnomonic {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        if self.ellipsoid.is_sphere() {
            let (sin_p, cos_p) = phi.sin_cos();
            let (sin_l, cos_l) = dlam.sin_cos();
            let cos_c = self.sin_phi0 * sin_p + self.cos_phi0 * cos_p * cos_l;
            if cos_c <= 1.0e-10 {
                return Err(ProjError::OutOfDomain(
                    "Gnomonic coordinate is at or beyond the 90 deg horizon".to_owned(),
                ));
            }
            let k = self.ellipsoid.a() / cos_c;
            let x = self.x_0 + k * cos_p * sin_l;
            let y = self.y_0 + k * (self.cos_phi0 * sin_p - self.sin_phi0 * cos_p * cos_l);
            return ok_finite_2d(x, y);
        }
        if (phi - self.lat_0).abs() <= 1.0e-14 && dlam.abs() <= 1.0e-14 {
            return ok_finite_2d(self.x_0, self.y_0);
        }
        let (s12, sa, ca) =
            geodesic_inverse_sc(&self.ellipsoid, self.lon_0, self.lat_0, lon_rad, phi)?;
        let (_, _, m12, big_m12) =
            geodesic_direct_full_sc(&self.ellipsoid, self.lon_0, self.lat_0, sa, ca, s12);
        if big_m12 <= 1.0e-10 {
            return Err(ProjError::OutOfDomain(
                "Gnomonic coordinate is at or beyond the horizon".to_owned(),
            ));
        }
        let rho = m12 / big_m12;
        let x = self.x_0 + rho * sa;
        let y = self.y_0 + rho * ca;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, px: f64, py: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(px, py)?;
        let dx = px - self.x_0;
        let dy = py - self.y_0;
        let rho = dx.hypot(dy);
        if rho <= 1.0e-14 {
            return ok_finite_2d(self.lon_0, self.lat_0);
        }
        if self.ellipsoid.is_sphere() {
            let arc_c = (rho / self.ellipsoid.a()).atan();
            let (sin_c, cos_c) = arc_c.sin_cos();
            let phi = (cos_c * self.sin_phi0 + dy * sin_c * self.cos_phi0 / rho)
                .clamp(-1.0, 1.0)
                .asin();
            let dlam = (dx * sin_c).atan2(rho * self.cos_phi0 * cos_c - dy * self.sin_phi0 * sin_c);
            return ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi);
        }
        let semi_major = self.ellipsoid.a();
        let semi_minor = self.ellipsoid.b();
        let azi1 = dx.atan2(dy);
        let inv_rho = if rho.is_finite() { 1.0 / rho } else { 0.0 };
        let mut s_lo = 0.0_f64;
        let mut s_hi = 0.55 * core::f64::consts::PI * semi_major;
        let mut arc_s = if rho.is_finite() {
            semi_minor * (rho / semi_major).atan()
        } else {
            0.5 * core::f64::consts::PI * semi_minor
        };
        let mut out_lon = self.lon_0;
        let mut out_lat = self.lat_0;
        for _ in 0..48 {
            let (lon2, lat2, m12, big_m12) =
                geodesic_direct_full(&self.ellipsoid, self.lon_0, self.lat_0, azi1, arc_s);
            out_lon = lon2;
            out_lat = lat2;
            let err = m12 * inv_rho - big_m12;
            if err.abs() <= 1.0e-13 || (s_hi - s_lo) <= 1.0e-11 * semi_minor {
                break;
            }
            if err < 0.0 {
                s_lo = arc_s;
            } else {
                s_hi = arc_s;
            }
            if big_m12 > 1.0e-9 && rho.is_finite() && rho < 1.0e8 * semi_major {
                let cand = arc_s - (m12 - rho * big_m12) * big_m12;
                if cand > s_lo && cand < s_hi {
                    arc_s = cand;
                    continue;
                }
            }
            arc_s = 0.5 * (s_lo + s_hi);
        }
        if (self.lat_0 - core::f64::consts::FRAC_PI_2).abs() <= 1.0e-11 {
            let pole_arc = self
                .ellipsoid
                .meridional_distance(core::f64::consts::FRAC_PI_2);
            out_lat = self.ellipsoid.inv_meridional_distance(pole_arc - arc_s)?;
            out_lon = wrap_lon_rad(self.lon_0 + dx.atan2(-dy));
        } else if (self.lat_0 + core::f64::consts::FRAC_PI_2).abs() <= 1.0e-11 {
            let pole_arc = self
                .ellipsoid
                .meridional_distance(core::f64::consts::FRAC_PI_2);
            out_lat = self.ellipsoid.inv_meridional_distance(arc_s - pole_arc)?;
            out_lon = wrap_lon_rad(self.lon_0 + dx.atan2(dy));
        }
        ok_finite_2d(out_lon, out_lat)
    }
}
