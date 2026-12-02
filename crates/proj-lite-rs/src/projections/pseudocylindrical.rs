// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pseudocylindrical projections: Sinusoidal (`CT_Sinusoidal = 24`),
//! Robinson (`CT_Robinson = 23`), Mollweide (`+proj=moll`),
//! Eckert IV (`+proj=eck4`), and Eckert VI (`+proj=eck6`).

use crate::projections::{Projection, check_positive_scale, ok_finite_2d};
use crate::{
    Ellipsoid, ProjError, RAD_TO_DEG, check_finite_2d, normalize_dlam, validate_lat_rad,
    wrap_lon_rad,
};

/// Sinusoidal (Sanson-Flamsteed) projection (`CT_Sinusoidal = 24`, `+proj=sinu`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sinusoidal {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
}

impl Sinusoidal {
    /// Construct a Sinusoidal projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Sinusoidal parameters".to_owned(),
            ));
        }
        Ok(Self {
            ellipsoid,
            lon_0,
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

impl Projection for Sinusoidal {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let (sin_p, cos_p) = phi.sin_cos();
        let x = self.x_0 + self.ellipsoid.a() * dlam * self.ellipsoid.msfn(sin_p, cos_p);
        let y = self.y_0 + self.ellipsoid.meridional_distance(phi);
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let phi = self.ellipsoid.inv_meridional_distance(y - self.y_0)?;
        let dx = x - self.x_0;
        if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            if dx.abs() > 1.0e-6 {
                return Err(ProjError::OutOfDomain(
                    "Sinusoidal inverse x non-zero at pole".to_owned(),
                ));
            }
            return ok_finite_2d(self.lon_0, phi);
        }
        let (sin_p, cos_p) = phi.sin_cos();
        let dlam = dx / (self.ellipsoid.a() * self.ellipsoid.msfn(sin_p, cos_p));
        if dlam.abs() > core::f64::consts::PI + 1.0e-9 {
            return Err(ProjError::OutOfDomain(
                "Sinusoidal inverse coordinate outside globe boundary".to_owned(),
            ));
        }
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi)
    }
}

const ROBIN_X: [f64; 19] = [
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679, 0.8350,
    0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];

const ROBIN_Y: [f64; 19] = [
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176, 0.6769,
    0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
];

const ROBIN_FXC: f64 = 0.8487;
const ROBIN_FYC: f64 = 1.3523;

type CubicSeg = [f64; 4];

fn build_not_a_knot_spline(vals: &[f64; 19], even_sym_at_zero: bool) -> [CubicSeg; 18] {
    const N: usize = 18;
    let mut mat = [[0.0_f64; N + 1]; N + 1];
    let mut rhs = [0.0_f64; N + 1];
    if even_sym_at_zero {
        mat[0][0] = 2.0;
        mat[0][1] = 1.0;
        rhs[0] = 6.0 * (vals[1] - vals[0]);
    } else {
        mat[0][0] = 1.0;
        rhs[0] = 0.0;
    }
    for i in 1..N {
        mat[i][i - 1] = 1.0;
        mat[i][i] = 4.0;
        mat[i][i + 1] = 1.0;
        rhs[i] = 6.0 * (vals[i + 1] - 2.0 * vals[i] + vals[i - 1]);
    }
    // Not-a-knot end condition at 90 degrees.
    mat[N][N - 2] = 1.0;
    mat[N][N - 1] = -2.0;
    mat[N][N] = 1.0;
    rhs[N] = 0.0;

    for k in 0..N {
        let diag = mat[k][k];
        let (top, bottom) = mat.split_at_mut(k + 1);
        let pivot_row = &top[k];
        let rhs_k = rhs[k];
        for (row, rhs_r) in bottom.iter_mut().zip(&mut rhs[(k + 1)..=N]) {
            let factor = row[k] / diag;
            for (dst, &src) in row[k..=N].iter_mut().zip(&pivot_row[k..=N]) {
                *dst -= factor * src;
            }
            *rhs_r -= factor * rhs_k;
        }
    }
    let mut m = [0.0_f64; N + 1];
    for k in (0..=N).rev() {
        let mut sum = rhs[k];
        for (&coeff, &m_c) in mat[k][(k + 1)..=N].iter().zip(&m[(k + 1)..=N]) {
            sum -= coeff * m_c;
        }
        m[k] = sum / mat[k][k];
    }

    let mut segs = [[0.0_f64; 4]; N];
    for i in 0..N {
        let c0 = vals[i];
        let c2 = 0.5 * m[i];
        let c3 = (m[i + 1] - m[i]) / 6.0;
        let c1 = (vals[i + 1] - vals[i]) - c2 - c3;
        segs[i] = [c0, c1, c2, c3];
    }
    segs
}

static ROBIN_SPLINES: std::sync::LazyLock<([CubicSeg; 18], [CubicSeg; 18])> =
    std::sync::LazyLock::new(|| {
        (
            build_not_a_knot_spline(&ROBIN_X, true),
            build_not_a_knot_spline(&ROBIN_Y, false),
        )
    });

fn eval_spline(segs: &[CubicSeg; 18], abs_deg: f64) -> (f64, f64) {
    let clamped = abs_deg.clamp(0.0, 90.0);
    let seg_pos = (clamped / 5.0).floor().min(17.0);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = seg_pos as usize;
    let p = (clamped - 5.0 * seg_pos) / 5.0;
    let c = segs[idx];
    let val = c[0] + p * (c[1] + p * (c[2] + p * c[3]));
    let deriv = (c[1] + p * (2.0 * c[2] + p * 3.0 * c[3])) / 5.0;
    (val, deriv)
}

/// Robinson projection (`CT_Robinson = 23`, `+proj=robin`).
///
/// Uses the canonical Robinson (1974) 19-node table with double-precision
/// not-a-knot cubic spline interpolation. Note that upstream C `libproj`'s
/// `PJ_robin.c` stores `float32`-truncated spline coefficients (differing by up
/// to ~2.25 m on Earth radius at intermediate latitudes and 0.36 m at the poles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Robinson {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
}

impl Robinson {
    /// Construct a Robinson projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Robinson parameters".to_owned(),
            ));
        }
        let a = ellipsoid.a();
        let _ = check_positive_scale(a * ROBIN_FXC * ROBIN_X[18], "Robinson")?;
        let _ = check_positive_scale(a * ROBIN_FYC, "Robinson")?;
        let _ = &*ROBIN_SPLINES;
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

impl Projection for Robinson {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let abs_deg = (phi * RAD_TO_DEG).abs();
        let (x_ratio, _) = eval_spline(&ROBIN_SPLINES.0, abs_deg);
        let (y_ratio, _) = eval_spline(&ROBIN_SPLINES.1, abs_deg);
        let a = self.ellipsoid.a();
        let x = self.x_0 + a * ROBIN_FXC * dlam * x_ratio;
        let y = self.y_0 + a * ROBIN_FYC * phi.signum() * y_ratio;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let a = self.ellipsoid.a();
        let y_scale = a * ROBIN_FYC;
        let y_target = (y - self.y_0).abs() / y_scale;
        if y_target > 1.0 + 1.0e-11 {
            return Err(ProjError::OutOfDomain(
                "Robinson inverse y exceeds pole extent".to_owned(),
            ));
        }
        let y_clamped = y_target.clamp(0.0, 1.0);
        // Binary locate + Newton-Raphson over monotonic Y spline.
        let mut lo = 0.0_f64;
        let mut hi = 90.0_f64;
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            let (ym, _) = eval_spline(&ROBIN_SPLINES.1, mid);
            if ym < y_clamped {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut deg = 0.5 * (lo + hi);
        let mut converged = false;
        for _ in 0..16 {
            let (y_val, dy_ddeg) = eval_spline(&ROBIN_SPLINES.1, deg);
            let err = y_val - y_clamped;
            if err.abs() <= 1.0e-14 {
                converged = true;
                break;
            }
            if dy_ddeg.abs() <= 1.0e-12 {
                break;
            }
            deg = (deg - err / dy_ddeg).clamp(0.0, 90.0);
        }
        if !converged {
            return Err(ProjError::NonConvergence("Robinson inverse"));
        }
        let (x_ratio, _) = eval_spline(&ROBIN_SPLINES.0, deg);
        let raw_dlam = (x - self.x_0) / (a * ROBIN_FXC * x_ratio);
        if raw_dlam.abs() > core::f64::consts::PI + 1.0e-5 {
            return Err(ProjError::OutOfDomain(
                "Robinson inverse longitude exceeds globe boundary".to_owned(),
            ));
        }
        let dlam = raw_dlam.clamp(-core::f64::consts::PI, core::f64::consts::PI);
        let sign = if y - self.y_0 < 0.0 { -1.0 } else { 1.0 };
        let phi = sign * deg.to_radians();
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), phi)
    }
}

/// Mollweide projection (`+proj=moll`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mollweide {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    c_x: f64,
    c_y: f64,
}

impl Mollweide {
    /// Construct a Mollweide projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid Mollweide parameters".to_owned(),
            ));
        }
        let a = ellipsoid.a();
        let c_x = check_positive_scale(8.0_f64.sqrt() * a / core::f64::consts::PI, "Mollweide")?;
        let c_y = check_positive_scale(core::f64::consts::SQRT_2 * a, "Mollweide")?;
        Ok(Self {
            ellipsoid,
            lon_0,
            x_0,
            y_0,
            c_x,
            c_y,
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

impl Projection for Mollweide {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let theta = if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            phi.signum() * core::f64::consts::FRAC_PI_2
        } else {
            let target = core::f64::consts::PI * phi.sin();
            let mut th = phi;
            let mut ok = false;
            for _ in 0..24 {
                let two_th = 2.0 * th;
                let denom = 2.0 + 2.0 * two_th.cos();
                if denom.abs() < 1.0e-14 {
                    break;
                }
                let dth = -(two_th + two_th.sin() - target) / denom;
                th += dth;
                if dth.abs() <= 1.0e-14 {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Err(ProjError::NonConvergence("Mollweide forward theta"));
            }
            th
        };
        let (sin_t, cos_t) = theta.sin_cos();
        let x = self.x_0 + self.c_x * dlam * cos_t;
        let y = self.y_0 + self.c_y * sin_t;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let s = (y - self.y_0) / self.c_y;
        if s.abs() > 1.0 + 1.0e-11 {
            return Err(ProjError::OutOfDomain(
                "Mollweide inverse y exceeds pole extent".to_owned(),
            ));
        }
        let theta = s.clamp(-1.0, 1.0).asin();
        let (sin_2t, _) = (2.0 * theta).sin_cos();
        let cos_t = theta.cos();
        if cos_t.abs() <= 1.0e-12 {
            if (x - self.x_0).abs() > 1.0e-6 {
                return Err(ProjError::OutOfDomain(
                    "Mollweide inverse x non-zero at pole".to_owned(),
                ));
            }
            return ok_finite_2d(self.lon_0, theta);
        }
        let dlam = (x - self.x_0) / (self.c_x * cos_t);
        if dlam.abs() > core::f64::consts::PI + 1.0e-9 {
            return Err(ProjError::OutOfDomain(
                "Mollweide inverse longitude outside ellipse".to_owned(),
            ));
        }
        let sin_phi = ((2.0 * theta + sin_2t) / core::f64::consts::PI).clamp(-1.0, 1.0);
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), sin_phi.asin())
    }
}

/// Eckert IV projection (`+proj=eck4`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EckertIV {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    c_x_a: f64,
    c_y_a: f64,
}

const ECK4_CP: f64 = 2.0 + core::f64::consts::FRAC_PI_2;

impl EckertIV {
    /// Construct an Eckert IV projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid EckertIV parameters".to_owned(),
            ));
        }
        let a = ellipsoid.a();
        let c_x_a = check_positive_scale(
            a * 2.0 / (4.0 * core::f64::consts::PI + core::f64::consts::PI.powi(2)).sqrt(),
            "EckertIV",
        )?;
        let c_y_a = check_positive_scale(
            a * 2.0 * (core::f64::consts::PI / (4.0 + core::f64::consts::PI)).sqrt(),
            "EckertIV",
        )?;
        Ok(Self {
            ellipsoid,
            lon_0,
            x_0,
            y_0,
            c_x_a,
            c_y_a,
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

impl Projection for EckertIV {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let theta = if phi.abs() >= core::f64::consts::FRAC_PI_2 - 1.0e-12 {
            phi.signum() * core::f64::consts::FRAC_PI_2
        } else {
            let target = ECK4_CP * phi.sin();
            let mut th = 0.5 * phi;
            let mut ok = false;
            for _ in 0..24 {
                let (s, c) = th.sin_cos();
                let denom = 2.0 * c * (1.0 + c);
                if denom.abs() < 1.0e-14 {
                    break;
                }
                let dth = -(th + s * c + 2.0 * s - target) / denom;
                th += dth;
                if dth.abs() <= 1.0e-14 {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return Err(ProjError::NonConvergence("EckertIV forward theta"));
            }
            th
        };
        let (sin_t, cos_t) = theta.sin_cos();
        let x = self.x_0 + self.c_x_a * dlam * (1.0 + cos_t);
        let y = self.y_0 + self.c_y_a * sin_t;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let s = (y - self.y_0) / self.c_y_a;
        if s.abs() > 1.0 + 1.0e-11 {
            return Err(ProjError::OutOfDomain(
                "EckertIV inverse y exceeds pole extent".to_owned(),
            ));
        }
        let theta = s.clamp(-1.0, 1.0).asin();
        let (sin_t, cos_t) = theta.sin_cos();
        let dlam = (x - self.x_0) / (self.c_x_a * (1.0 + cos_t));
        if dlam.abs() > core::f64::consts::PI + 1.0e-9 {
            return Err(ProjError::OutOfDomain(
                "EckertIV inverse longitude outside domain".to_owned(),
            ));
        }
        let sin_phi = ((theta + sin_t * cos_t + 2.0 * sin_t) / ECK4_CP).clamp(-1.0, 1.0);
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), sin_phi.asin())
    }
}

/// Eckert VI projection (`+proj=eck6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EckertVI {
    ellipsoid: Ellipsoid,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    k_a: f64,
}

const ECK6_CP: f64 = 1.0 + core::f64::consts::FRAC_PI_2;

impl EckertVI {
    /// Construct an Eckert VI projection.
    pub fn new(ellipsoid: Ellipsoid, lon_0: f64, x_0: f64, y_0: f64) -> Result<Self, ProjError> {
        if !lon_0.is_finite() || !x_0.is_finite() || !y_0.is_finite() {
            return Err(ProjError::InvalidParameter(
                "invalid EckertVI parameters".to_owned(),
            ));
        }
        let k_a = check_positive_scale(
            ellipsoid.a() / (2.0 + core::f64::consts::PI).sqrt(),
            "EckertVI",
        )?;
        Ok(Self {
            ellipsoid,
            lon_0,
            x_0,
            y_0,
            k_a,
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

impl Projection for EckertVI {
    fn forward(&self, lon_rad: f64, lat_rad: f64) -> Result<(f64, f64), ProjError> {
        let phi = validate_lat_rad(lat_rad)?;
        let dlam = normalize_dlam(lon_rad, self.lon_0, false)?;
        let target = ECK6_CP * phi.sin();
        let mut th = phi;
        let mut ok = false;
        for _ in 0..24 {
            let (s, c) = th.sin_cos();
            let denom = 1.0 + c;
            if denom.abs() < 1.0e-14 {
                break;
            }
            let dth = -(th + s - target) / denom;
            th += dth;
            if dth.abs() <= 1.0e-14 {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(ProjError::NonConvergence("EckertVI forward theta"));
        }
        let x = self.x_0 + self.k_a * dlam * (1.0 + th.cos());
        let y = self.y_0 + 2.0 * self.k_a * th;
        ok_finite_2d(x, y)
    }

    fn inverse(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        check_finite_2d(x, y)?;
        let theta = (y - self.y_0) / (2.0 * self.k_a);
        if theta.abs() > core::f64::consts::FRAC_PI_2 + 1.0e-11 {
            return Err(ProjError::OutOfDomain(
                "EckertVI inverse y exceeds pole extent".to_owned(),
            ));
        }
        let theta_c = theta.clamp(-core::f64::consts::FRAC_PI_2, core::f64::consts::FRAC_PI_2);
        let dlam = (x - self.x_0) / (self.k_a * (1.0 + theta_c.cos()));
        if dlam.abs() > core::f64::consts::PI + 1.0e-9 {
            return Err(ProjError::OutOfDomain(
                "EckertVI inverse longitude outside domain".to_owned(),
            ));
        }
        let sin_phi = ((theta_c + theta_c.sin()) / ECK6_CP).clamp(-1.0, 1.0);
        ok_finite_2d(wrap_lon_rad(self.lon_0 + dlam), sin_phi.asin())
    }
}
