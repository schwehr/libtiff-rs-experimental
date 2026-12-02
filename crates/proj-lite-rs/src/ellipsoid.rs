// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Reference ellipsoid models and shared geodetic auxiliary-latitude / arc math.

use crate::{ProjError, validate_lat_rad};

/// Reference ellipsoid defined by semi-major axis `a` and semi-minor axis `b` (meters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    a: f64,
    b: f64,
    f: f64,
    rf: f64,
    es: f64,
    e: f64,
    ep2: f64,
    n: f64,
    one_es: f64,
    is_sphere: bool,
    qp: f64,
    meridional_c: [f64; 7],
}

#[derive(Debug, Clone, Copy)]
enum EllpsParam {
    Rf(f64),
    B(f64),
}

struct BuiltinEllps {
    name: &'static str,
    a: f64,
    param: EllpsParam,
}

const BUILTIN_ELLIPSOIDS: &[BuiltinEllps] = &[
    BuiltinEllps {
        name: "WGS84",
        a: 6_378_137.0,
        param: EllpsParam::Rf(298.257_223_563),
    },
    BuiltinEllps {
        name: "GRS80",
        a: 6_378_137.0,
        param: EllpsParam::Rf(298.257_222_101),
    },
    BuiltinEllps {
        name: "intl",
        a: 6_378_388.0,
        param: EllpsParam::Rf(297.0),
    },
    BuiltinEllps {
        name: "bessel",
        a: 6_377_397.155,
        param: EllpsParam::Rf(299.152_812_8),
    },
    BuiltinEllps {
        name: "clrk66",
        a: 6_378_206.4,
        param: EllpsParam::B(6_356_583.8),
    },
    BuiltinEllps {
        name: "airy",
        a: 6_377_563.396,
        param: EllpsParam::Rf(299.324_964_6),
    },
    BuiltinEllps {
        name: "evrstSS",
        a: 6_377_298.556,
        param: EllpsParam::Rf(300.801_7),
    },
    BuiltinEllps {
        name: "sphere",
        a: 6_370_997.0,
        param: EllpsParam::B(6_370_997.0),
    },
    BuiltinEllps {
        name: "MERIT",
        a: 6_378_137.0,
        param: EllpsParam::Rf(298.257),
    },
    BuiltinEllps {
        name: "SGS85",
        a: 6_378_136.0,
        param: EllpsParam::Rf(298.257),
    },
    BuiltinEllps {
        name: "IAU76",
        a: 6_378_140.0,
        param: EllpsParam::Rf(298.257),
    },
    BuiltinEllps {
        name: "APL4.9",
        a: 6_378_137.0,
        param: EllpsParam::Rf(298.25),
    },
    BuiltinEllps {
        name: "NWL9D",
        a: 6_378_145.0,
        param: EllpsParam::Rf(298.25),
    },
    BuiltinEllps {
        name: "mod_airy",
        a: 6_377_340.189,
        param: EllpsParam::B(6_356_034.446),
    },
    BuiltinEllps {
        name: "andrae",
        a: 6_377_104.43,
        param: EllpsParam::Rf(300.0),
    },
    BuiltinEllps {
        name: "danish",
        a: 6_377_019.256_3,
        param: EllpsParam::Rf(300.0),
    },
    BuiltinEllps {
        name: "aust_SA",
        a: 6_378_160.0,
        param: EllpsParam::Rf(298.25),
    },
    BuiltinEllps {
        name: "GRS67",
        a: 6_378_160.0,
        param: EllpsParam::Rf(298.247_167_427),
    },
    BuiltinEllps {
        name: "GSK2011",
        a: 6_378_136.5,
        param: EllpsParam::Rf(298.256_415_1),
    },
    BuiltinEllps {
        name: "bess_nam",
        a: 6_377_483.865,
        param: EllpsParam::Rf(299.152_812_8),
    },
    BuiltinEllps {
        name: "clrk80",
        a: 6_378_249.145,
        param: EllpsParam::Rf(293.466_3),
    },
    BuiltinEllps {
        name: "clrk80ign",
        a: 6_378_249.2,
        param: EllpsParam::Rf(293.466_021_293_626_9),
    },
    BuiltinEllps {
        name: "CPM",
        a: 6_375_738.7,
        param: EllpsParam::Rf(334.29),
    },
    BuiltinEllps {
        name: "delmbr",
        a: 6_376_428.0,
        param: EllpsParam::Rf(311.5),
    },
    BuiltinEllps {
        name: "engelis",
        a: 6_378_136.05,
        param: EllpsParam::Rf(298.256_6),
    },
    BuiltinEllps {
        name: "evrst30",
        a: 6_377_276.345,
        param: EllpsParam::Rf(300.801_7),
    },
    BuiltinEllps {
        name: "evrst48",
        a: 6_377_304.063,
        param: EllpsParam::Rf(300.801_7),
    },
    BuiltinEllps {
        name: "evrst56",
        a: 6_377_301.243,
        param: EllpsParam::Rf(300.801_7),
    },
    BuiltinEllps {
        name: "evrst69",
        a: 6_377_295.664,
        param: EllpsParam::Rf(300.801_7),
    },
    BuiltinEllps {
        name: "fschr60",
        a: 6_378_166.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "fschr60m",
        a: 6_378_155.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "fschr68",
        a: 6_378_150.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "helmert",
        a: 6_378_200.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "hough",
        a: 6_378_270.0,
        param: EllpsParam::Rf(297.0),
    },
    BuiltinEllps {
        name: "krass",
        a: 6_378_245.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "kaula",
        a: 6_378_163.0,
        param: EllpsParam::Rf(298.24),
    },
    BuiltinEllps {
        name: "lerch",
        a: 6_378_139.0,
        param: EllpsParam::Rf(298.257),
    },
    BuiltinEllps {
        name: "mprts",
        a: 6_397_300.0,
        param: EllpsParam::Rf(191.0),
    },
    BuiltinEllps {
        name: "new_intl",
        a: 6_378_157.5,
        param: EllpsParam::B(6_356_772.2),
    },
    BuiltinEllps {
        name: "plessis",
        a: 6_376_523.0,
        param: EllpsParam::B(6_355_863.0),
    },
    BuiltinEllps {
        name: "PZ90",
        a: 6_378_136.0,
        param: EllpsParam::Rf(298.257_84),
    },
    BuiltinEllps {
        name: "SEasia",
        a: 6_378_155.0,
        param: EllpsParam::B(6_356_773.320_5),
    },
    BuiltinEllps {
        name: "walbeck",
        a: 6_376_896.0,
        param: EllpsParam::B(6_355_834.846_7),
    },
    BuiltinEllps {
        name: "WGS60",
        a: 6_378_165.0,
        param: EllpsParam::Rf(298.3),
    },
    BuiltinEllps {
        name: "WGS66",
        a: 6_378_145.0,
        param: EllpsParam::Rf(298.25),
    },
    BuiltinEllps {
        name: "WGS72",
        a: 6_378_135.0,
        param: EllpsParam::Rf(298.26),
    },
];

fn compute_qsfn(es: f64, e: f64, one_es: f64, sin_phi: f64) -> f64 {
    if e < 1.0e-10 {
        return 2.0 * sin_phi;
    }
    let con = e * sin_phi;
    let abs_con = con.abs();
    let series_or_atanh = if abs_con < 1.0e-4 {
        let es_s2 = con * con;
        sin_phi
            * (1.0 + es_s2 * (1.0 / 3.0 + es_s2 * (1.0 / 5.0 + es_s2 * (1.0 / 7.0 + es_s2 / 9.0))))
    } else {
        con.atanh() / e
    };
    one_es * (sin_phi / (1.0 - es * sin_phi * sin_phi) + series_or_atanh)
}

fn build_meridional_coeffs(a: f64, n: f64) -> [f64; 7] {
    let scale = a / (1.0 + n);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;
    [
        scale * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0),
        scale * (-1.5 * n + (3.0 / 16.0) * n3 + (3.0 / 128.0) * n5),
        scale * ((15.0 / 16.0) * n2 - (15.0 / 64.0) * n4 - (75.0 / 2048.0) * n6),
        scale * (-(35.0 / 48.0) * n3 + (175.0 / 768.0) * n5),
        scale * ((315.0 / 512.0) * n4 - (441.0 / 2048.0) * n6),
        scale * (-(693.0 / 1280.0) * n5),
        scale * ((1001.0 / 2048.0) * n6),
    ]
}

impl Ellipsoid {
    /// Construct an ellipsoid from semi-major axis `a` and semi-minor axis `b` (meters).
    pub fn from_a_b(a: f64, b: f64) -> Result<Self, ProjError> {
        if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
            return Err(ProjError::InvalidParameter(format!(
                "ellipsoid axes must be finite and positive: a={a}, b={b}"
            )));
        }
        if (b - a) / a > 1.0e-12 {
            return Err(ProjError::InvalidParameter(format!(
                "prolate ellipsoid (b > a) is unsupported: a={a}, b={b}"
            )));
        }
        let b_clamped = b.min(a);
        let diff = a - b_clamped;
        if diff.abs() <= a * 1.0e-14 {
            return Self::sphere(a);
        }
        let flat = diff / a;
        let rf = 1.0 / flat;
        let es = flat * (2.0 - flat);
        let ratio = b_clamped / a;
        let one_es = ratio * ratio;
        let ecc = es.sqrt();
        let ep2 = es / one_es;
        let third_flat = flat / (2.0 - flat);
        let qp = compute_qsfn(es, ecc, one_es, 1.0);
        let meridional_c = build_meridional_coeffs(a, third_flat);
        if !es.is_finite()
            || one_es <= 0.0
            || !ep2.is_finite()
            || !third_flat.is_finite()
            || !qp.is_finite()
            || !rf.is_finite()
            || !meridional_c[0].is_finite()
        {
            return Err(ProjError::InvalidParameter(format!(
                "degenerate or overflowing ellipsoid axes: a={a}, b={b}"
            )));
        }
        Ok(Self {
            a,
            b: b_clamped,
            f: flat,
            rf,
            es,
            e: ecc,
            ep2,
            n: third_flat,
            one_es,
            is_sphere: false,
            qp,
            meridional_c,
        })
    }

    /// Construct an ellipsoid from semi-major axis `a` and inverse flattening `rf`.
    ///
    /// Following PROJ and EPSG conventions, `rf == 0.0` or infinite `rf` constructs
    /// a sphere of radius `a`.
    pub fn from_a_rf(a: f64, rf: f64) -> Result<Self, ProjError> {
        if !a.is_finite() || a <= 0.0 {
            return Err(ProjError::InvalidParameter(format!(
                "semi-major axis must be finite and positive: a={a}"
            )));
        }
        if rf.is_nan() {
            return Err(ProjError::InvalidParameter(
                "inverse flattening cannot be NaN".to_owned(),
            ));
        }
        if rf == 0.0 || rf.is_infinite() {
            return Self::sphere(a);
        }
        if rf <= 1.0 {
            return Err(ProjError::InvalidParameter(format!(
                "inverse flattening must be > 1.0 (or 0/inf for sphere): rf={rf}"
            )));
        }
        let f = 1.0 / rf;
        let b = a * (1.0 - f);
        Self::from_a_b(a, b)
    }

    /// Construct an ellipsoid from semi-major axis `a` and flattening `f`.
    pub fn from_a_f(a: f64, f: f64) -> Result<Self, ProjError> {
        if !a.is_finite() || a <= 0.0 || !f.is_finite() || !(0.0..1.0).contains(&f) {
            return Err(ProjError::InvalidParameter(format!(
                "invalid semi-major axis or flattening: a={a}, f={f}"
            )));
        }
        if f == 0.0 {
            return Self::sphere(a);
        }
        Self::from_a_b(a, a * (1.0 - f))
    }

    /// Construct an ellipsoid from semi-major axis `a` and squared first eccentricity `es`.
    pub fn from_a_es(a: f64, es: f64) -> Result<Self, ProjError> {
        if !a.is_finite() || a <= 0.0 || !es.is_finite() || !(0.0..1.0).contains(&es) {
            return Err(ProjError::InvalidParameter(format!(
                "invalid semi-major axis or eccentricity squared: a={a}, es={es}"
            )));
        }
        if es == 0.0 {
            return Self::sphere(a);
        }
        Self::from_a_b(a, a * (1.0 - es).sqrt())
    }

    /// Construct an ellipsoid from semi-major axis `a` and first eccentricity `e`.
    pub fn from_a_e(a: f64, e: f64) -> Result<Self, ProjError> {
        if !e.is_finite() || !(0.0..1.0).contains(&e) {
            return Err(ProjError::InvalidParameter(format!(
                "invalid eccentricity: e={e}"
            )));
        }
        Self::from_a_es(a, e * e)
    }

    /// Construct a sphere of radius `r` (meters).
    pub fn sphere(r: f64) -> Result<Self, ProjError> {
        if !r.is_finite() || r <= 0.0 {
            return Err(ProjError::InvalidParameter(format!(
                "sphere radius must be finite and positive: r={r}"
            )));
        }
        Ok(Self {
            a: r,
            b: r,
            f: 0.0,
            rf: f64::INFINITY,
            es: 0.0,
            e: 0.0,
            ep2: 0.0,
            n: 0.0,
            one_es: 1.0,
            is_sphere: true,
            qp: 2.0,
            meridional_c: [r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        })
    }

    /// The `WGS84` reference ellipsoid (`a = 6378137.0`, `rf = 298.257223563`).
    #[must_use]
    pub fn wgs84() -> Self {
        Self::from_a_rf(6_378_137.0, 298.257_223_563).expect("valid WGS84 constants")
    }

    /// The `GRS80` reference ellipsoid (`a = 6378137.0`, `rf = 298.257222101`).
    #[must_use]
    pub fn grs80() -> Self {
        Self::from_a_rf(6_378_137.0, 298.257_222_101).expect("valid GRS80 constants")
    }

    /// Look up a built-in PROJ or EPSG/WKT ellipsoid by name (case-insensitive).
    pub fn from_name(name: &str) -> Result<Self, ProjError> {
        let trimmed = name.trim();
        let canonical = match trimmed.to_ascii_lowercase().as_str() {
            "wgs 84" | "wgs_1984" | "wgs84" => "WGS84",
            "grs 1980" | "grs 80" | "grs80" => "GRS80",
            "international 1924" | "international_1924" | "hayford" | "intl" => "intl",
            "bessel 1841" | "bessel_1841" | "bessel" => "bessel",
            "clarke 1866" | "clarke_1866" | "clrk66" => "clrk66",
            "airy 1830" | "airy_1830" | "airy" => "airy",
            "everest (sabah & sarawak)" | "evrstss" => "evrstSS",
            "normal sphere" | "sphere" => "sphere",
            _ => trimmed,
        };
        for entry in BUILTIN_ELLIPSOIDS {
            if entry.name.eq_ignore_ascii_case(canonical) {
                return match entry.param {
                    EllpsParam::Rf(rf) => Self::from_a_rf(entry.a, rf),
                    EllpsParam::B(b) => Self::from_a_b(entry.a, b),
                };
            }
        }
        Err(ProjError::UnknownIdentifier(format!(
            "unknown ellipsoid name: {name}"
        )))
    }

    /// Return the canonical PROJ `+ellps=` identifier if this ellipsoid matches a built-in entry.
    #[must_use]
    pub fn to_proj4_name(&self) -> Option<&'static str> {
        for entry in BUILTIN_ELLIPSOIDS {
            if (self.a - entry.a).abs() <= 1.0e-7 {
                let matches_second = match entry.param {
                    EllpsParam::Rf(rf) => (self.rf - rf).abs() <= 1.0e-7,
                    EllpsParam::B(b) => (self.b - b).abs() <= 1.0e-7,
                };
                if matches_second {
                    return Some(entry.name);
                }
            }
        }
        None
    }

    /// List all built-in PROJ ellipsoid identifiers.
    #[must_use]
    pub fn builtin_names() -> Vec<&'static str> {
        BUILTIN_ELLIPSOIDS.iter().map(|e| e.name).collect()
    }

    /// Semi-major axis `a` in meters.
    #[must_use]
    #[inline]
    pub fn a(&self) -> f64 {
        self.a
    }

    /// Semi-minor axis `b` in meters.
    #[must_use]
    #[inline]
    pub fn b(&self) -> f64 {
        self.b
    }

    /// Flattening `f = (a - b) / a`.
    #[must_use]
    #[inline]
    pub fn f(&self) -> f64 {
        self.f
    }

    /// Inverse flattening `1 / f` (`f64::INFINITY` for a sphere).
    #[must_use]
    #[inline]
    pub fn rf(&self) -> f64 {
        self.rf
    }

    /// Squared first eccentricity `e^2`.
    #[must_use]
    #[inline]
    pub fn es(&self) -> f64 {
        self.es
    }

    /// First eccentricity `e`.
    #[must_use]
    #[inline]
    pub fn e(&self) -> f64 {
        self.e
    }

    /// Squared second eccentricity `e'^2 = e^2 / (1 - e^2)`.
    #[must_use]
    #[inline]
    pub fn ep2(&self) -> f64 {
        self.ep2
    }

    /// Third flattening `n = (a - b) / (a + b)`.
    #[must_use]
    #[inline]
    pub fn n(&self) -> f64 {
        self.n
    }

    /// `1 - e^2 = (b / a)^2`.
    #[must_use]
    #[inline]
    pub fn one_es(&self) -> f64 {
        self.one_es
    }

    /// Whether this model is a sphere (`e == 0`).
    #[must_use]
    #[inline]
    pub fn is_sphere(&self) -> bool {
        self.is_sphere
    }

    /// Authalic factor `q` at the pole (`sin_phi = 1.0`).
    #[must_use]
    #[inline]
    pub fn qp(&self) -> f64 {
        self.qp
    }

    /// Parallel scale helper `m = cos(phi) / sqrt(1 - e^2 * sin^2(phi))`.
    #[must_use]
    #[inline]
    pub fn msfn(&self, sin_phi: f64, cos_phi: f64) -> f64 {
        if self.is_sphere {
            cos_phi
        } else {
            cos_phi / (1.0 - self.es * sin_phi * sin_phi).sqrt()
        }
    }

    /// Conformal latitude helper `t = tan(pi/4 - phi/2) / ((1 - e sin phi)/(1 + e sin phi))^(e/2)`.
    #[must_use]
    pub fn tsfn(&self, phi: f64, sin_phi: f64) -> f64 {
        let half_diff = 0.5 * (core::f64::consts::FRAC_PI_2 - phi);
        if self.is_sphere {
            return half_diff.tan();
        }
        let con = self.e * sin_phi;
        let factor = ((1.0 - con) / (1.0 + con)).powf(0.5 * self.e);
        half_diff.tan() / factor
    }

    /// Invert `tsfn` (`t`) to geodetic latitude `phi` in radians.
    pub fn phi2(&self, ts: f64) -> Result<f64, ProjError> {
        if !ts.is_finite() || ts < 0.0 {
            return Err(ProjError::OutOfDomain(format!(
                "invalid conformal factor ts={ts}"
            )));
        }
        if ts == 0.0 {
            return Ok(core::f64::consts::FRAC_PI_2);
        }
        if self.is_sphere {
            return Ok(core::f64::consts::FRAC_PI_2 - 2.0 * ts.atan());
        }
        let half_e = 0.5 * self.e;
        let mut phi = core::f64::consts::FRAC_PI_2 - 2.0 * ts.atan();
        for _ in 0..24 {
            let con = self.e * phi.sin();
            let dphi = core::f64::consts::FRAC_PI_2
                - 2.0 * (ts * ((1.0 - con) / (1.0 + con)).powf(half_e)).atan()
                - phi;
            phi += dphi;
            if dphi.abs() <= 1.0e-14 {
                return Ok(phi);
            }
        }
        Err(ProjError::NonConvergence("phi2 conformal latitude inverse"))
    }

    /// Authalic factor `q(sin_phi)`.
    #[must_use]
    #[inline]
    pub fn qsfn(&self, sin_phi: f64) -> f64 {
        if self.is_sphere {
            2.0 * sin_phi
        } else {
            compute_qsfn(self.es, self.e, self.one_es, sin_phi)
        }
    }

    /// Authalic latitude `beta` in radians for geodetic latitude `phi` (radians).
    #[must_use]
    pub fn authalic_beta(&self, phi: f64) -> f64 {
        if self.is_sphere {
            return phi;
        }
        let ratio = (self.qsfn(phi.sin()) / self.qp).clamp(-1.0, 1.0);
        ratio.asin()
    }

    /// Invert authalic latitude `beta` (radians) to geodetic latitude `phi` (radians).
    pub fn inv_authalic_beta(&self, beta: f64) -> Result<f64, ProjError> {
        let beta_clamped = validate_lat_rad(beta)?;
        if self.is_sphere {
            return Ok(beta_clamped);
        }
        let q_target = self.qp * beta_clamped.sin();
        self.inv_authalic_q(q_target)
    }

    /// Invert authalic factor `q` directly to geodetic latitude `phi` (radians).
    pub fn inv_authalic_q(&self, q_target: f64) -> Result<f64, ProjError> {
        if !q_target.is_finite() {
            return Err(ProjError::OutOfDomain(
                "authalic q is not finite".to_owned(),
            ));
        }
        if self.is_sphere {
            let s = q_target * 0.5;
            if s.abs() > 1.0 + 1.0e-12 {
                return Err(ProjError::OutOfDomain("authalic |q| > 2".to_owned()));
            }
            return Ok(s.clamp(-1.0, 1.0).asin());
        }
        if q_target.abs() >= self.qp {
            if q_target.abs() > self.qp * (1.0 + 1.0e-11) {
                return Err(ProjError::OutOfDomain("authalic |q| > qp".to_owned()));
            }
            return Ok(q_target.signum() * core::f64::consts::FRAC_PI_2);
        }
        let mut phi = (q_target / 2.0).clamp(-1.0, 1.0).asin();
        for _ in 0..25 {
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();
            if cos_phi.abs() < 1.0e-14 {
                return Ok(phi.signum() * core::f64::consts::FRAC_PI_2);
            }
            let res = q_target - self.qsfn(sin_phi);
            if res.abs() <= 1.0e-14 * self.qp {
                return Ok(phi);
            }
            let one_minus_es_s2 = 1.0 - self.es * sin_phi * sin_phi;
            let dq_dphi = 2.0 * self.one_es * cos_phi / (one_minus_es_s2 * one_minus_es_s2);
            let dphi = res / dq_dphi;
            phi = (phi + dphi).clamp(-core::f64::consts::FRAC_PI_2, core::f64::consts::FRAC_PI_2);
            if dphi.abs() <= 1.0e-14 {
                return Ok(phi);
            }
        }
        Err(ProjError::NonConvergence("inv_authalic_q"))
    }

    /// Authalic sphere radius `R_q = a * sqrt(qp / 2)`.
    #[must_use]
    pub fn authalic_radius(&self) -> f64 {
        if self.is_sphere {
            self.a
        } else {
            self.a * (0.5 * self.qp).sqrt()
        }
    }

    /// Meridional arc distance `M(phi)` from the equator to latitude `phi` (meters).
    #[must_use]
    pub fn meridional_distance(&self, phi: f64) -> f64 {
        if self.is_sphere {
            return self.a * phi;
        }
        let c = &self.meridional_c;
        c[0] * phi
            + c[1] * (2.0 * phi).sin()
            + c[2] * (4.0 * phi).sin()
            + c[3] * (6.0 * phi).sin()
            + c[4] * (8.0 * phi).sin()
            + c[5] * (10.0 * phi).sin()
            + c[6] * (12.0 * phi).sin()
    }

    /// Invert meridional arc distance `M` (meters) to geodetic latitude `phi` (radians).
    pub fn inv_meridional_distance(&self, m: f64) -> Result<f64, ProjError> {
        if !m.is_finite() {
            return Err(ProjError::OutOfDomain(
                "meridional distance is not finite".to_owned(),
            ));
        }
        if self.is_sphere {
            return validate_lat_rad(m / self.a);
        }
        let mut phi = m / self.meridional_c[0];
        let max_phi = core::f64::consts::FRAC_PI_2;
        if phi.abs() > max_phi + 0.1 {
            return Err(ProjError::OutOfDomain(
                "meridional distance exceeds pole arc".to_owned(),
            ));
        }
        phi = phi.clamp(-max_phi, max_phi);
        for _ in 0..20 {
            let sin_phi = phi.sin();
            let dm_dphi = self.meridional_radius(sin_phi);
            let dphi = (m - self.meridional_distance(phi)) / dm_dphi;
            phi += dphi;
            if dphi.abs() <= 1.0e-14 {
                return validate_lat_rad(phi);
            }
        }
        Err(ProjError::NonConvergence("inv_meridional_distance"))
    }

    /// Isometric latitude `psi = asinh(tan(phi)) - e * atanh(e * sin(phi))`.
    #[must_use]
    pub fn isometric_lat(&self, phi: f64) -> f64 {
        let base = phi.tan().asinh();
        if self.is_sphere {
            base
        } else {
            base - self.e * (self.e * phi.sin()).atanh()
        }
    }

    /// Invert isometric latitude `psi` to geodetic latitude `phi` (radians) using
    /// Karney's `tau`-space Newton solver.
    pub fn inv_isometric_lat(&self, psi: f64) -> Result<f64, ProjError> {
        if !psi.is_finite() {
            return Err(ProjError::OutOfDomain(
                "isometric latitude is not finite".to_owned(),
            ));
        }
        if self.is_sphere {
            return Ok(psi.sinh().atan());
        }
        let tau_prime = psi.sinh();
        let mut tau = tau_prime;
        let eps = 1.0e-14 * tau.abs().max(1.0);
        for _ in 0..16 {
            let t_hypot = (1.0 + tau * tau).sqrt();
            let sigma = (self.e * (self.e * tau / t_hypot).atanh()).sinh();
            let s_hypot = (1.0 + sigma * sigma).sqrt();
            let tau_i = tau * s_hypot - sigma * t_hypot;
            let num = (tau_prime - tau_i) * (1.0 + self.one_es * tau * tau);
            let den = self.one_es * (tau_i * tau_i + 1.0).sqrt() * t_hypot;
            let dtau = num / den;
            tau += dtau;
            if dtau.abs() <= eps {
                return Ok(tau.atan());
            }
        }
        Err(ProjError::NonConvergence("inv_isometric_lat"))
    }

    /// Prime vertical radius of curvature `nu = a / sqrt(1 - e^2 * sin^2(phi))`.
    #[must_use]
    #[inline]
    pub fn prime_vertical_radius(&self, sin_phi: f64) -> f64 {
        if self.is_sphere {
            self.a
        } else {
            self.a / (1.0 - self.es * sin_phi * sin_phi).sqrt()
        }
    }

    /// Meridional radius of curvature `rho = a * (1 - e^2) / (1 - e^2 * sin^2(phi))^(3/2)`.
    #[must_use]
    #[inline]
    pub fn meridional_radius(&self, sin_phi: f64) -> f64 {
        if self.is_sphere {
            self.a
        } else {
            let denom = 1.0 - self.es * sin_phi * sin_phi;
            self.a * self.one_es / (denom * denom.sqrt())
        }
    }

    /// Conformal latitude `chi` (radians) from geodetic latitude `phi` (radians).
    #[must_use]
    pub fn conformal_chi(&self, phi: f64) -> f64 {
        if self.is_sphere {
            return phi;
        }
        let e_sin = self.e * phi.sin();
        let t = (core::f64::consts::FRAC_PI_4 + 0.5 * phi).tan()
            * ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * self.e);
        2.0 * t.atan() - core::f64::consts::FRAC_PI_2
    }

    /// Invert conformal latitude `chi` (radians) to geodetic latitude `phi` (radians).
    pub fn inv_conformal_chi(&self, chi: f64) -> Result<f64, ProjError> {
        if !chi.is_finite() {
            return Err(ProjError::OutOfDomain(
                "conformal latitude is not finite".to_owned(),
            ));
        }
        if self.is_sphere {
            return Ok(chi);
        }
        let half_e = 0.5 * self.e;
        let mut phi = chi;
        for _ in 0..24 {
            let e_sin = self.e * phi.sin();
            let next = 2.0
                * ((core::f64::consts::FRAC_PI_4 + 0.5 * chi).tan()
                    * ((1.0 + e_sin) / (1.0 - e_sin)).powf(half_e))
                .atan()
                - core::f64::consts::FRAC_PI_2;
            if (next - phi).abs() <= 1.0e-14 {
                return Ok(next);
            }
            phi = next;
        }
        Err(ProjError::NonConvergence("inv_conformal_chi"))
    }
}
