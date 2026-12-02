// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Geocentric conversions, 3/7-parameter Helmert datum shifts (`TOWGS84`),
//! prime meridian shifts, linear/angular units of measure, and axis orders.

use crate::{
    ARCSEC_TO_RAD, DEG_TO_RAD, Ellipsoid, ProjError, RAD_TO_DEG, check_finite_3d, validate_lat_rad,
    wrap_lon_rad,
};

/// Convention defining rotation sign in a 7-parameter Helmert transformation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelmertConvention {
    /// EPSG:9606 Position Vector transformation (standard PROJ `+towgs84` convention).
    PositionVector,
    /// EPSG:9607 Coordinate Frame rotation (opposite rotation signs to Position Vector).
    CoordinateFrame,
}

/// 3-parameter or 7-parameter geocentric Helmert datum shift (`+towgs84`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HelmertParams {
    /// Identity transform (no shift).
    Identity,
    /// 3-parameter geocentric translation `(dx, dy, dz)` in meters.
    Shift3 {
        /// X translation in meters.
        dx: f64,
        /// Y translation in meters.
        dy: f64,
        /// Z translation in meters.
        dz: f64,
    },
    /// 7-parameter Helmert transform (translations in meters, rotations in arc-seconds, scale in ppm).
    Transform7 {
        /// X translation in meters.
        dx: f64,
        /// Y translation in meters.
        dy: f64,
        /// Z translation in meters.
        dz: f64,
        /// X-axis rotation in arc-seconds.
        rx_arcsec: f64,
        /// Y-axis rotation in arc-seconds.
        ry_arcsec: f64,
        /// Z-axis rotation in arc-seconds.
        rz_arcsec: f64,
        /// Scale difference in parts per million (ppm).
        ds_ppm: f64,
        /// Rotation sign convention (`PositionVector` or `CoordinateFrame`).
        convention: HelmertConvention,
    },
}

impl HelmertParams {
    /// Parse a PROJ `+towgs84` slice containing 0, 3, or 7 finite parameters
    /// using the `PositionVector` convention.
    pub fn from_towgs84(vals: &[f64]) -> Result<Self, ProjError> {
        for &v in vals {
            if !v.is_finite() {
                return Err(ProjError::InvalidParameter(
                    "towgs84 parameter is NaN or infinite".to_owned(),
                ));
            }
        }
        match vals {
            [] => Ok(Self::Identity),
            [dx, dy, dz] => {
                if *dx == 0.0 && *dy == 0.0 && *dz == 0.0 {
                    Ok(Self::Identity)
                } else {
                    Ok(Self::Shift3 {
                        dx: *dx,
                        dy: *dy,
                        dz: *dz,
                    })
                }
            }
            [dx, dy, dz, rx, ry, rz, ds] => {
                if *dx == 0.0
                    && *dy == 0.0
                    && *dz == 0.0
                    && *rx == 0.0
                    && *ry == 0.0
                    && *rz == 0.0
                    && *ds == 0.0
                {
                    Ok(Self::Identity)
                } else if *ds <= -1_000_000.0 {
                    Err(ProjError::InvalidParameter(format!(
                        "degenerate Helmert scale factor ds_ppm={ds}"
                    )))
                } else if *rx == 0.0 && *ry == 0.0 && *rz == 0.0 && *ds == 0.0 {
                    Ok(Self::Shift3 {
                        dx: *dx,
                        dy: *dy,
                        dz: *dz,
                    })
                } else {
                    Ok(Self::Transform7 {
                        dx: *dx,
                        dy: *dy,
                        dz: *dz,
                        rx_arcsec: *rx,
                        ry_arcsec: *ry,
                        rz_arcsec: *rz,
                        ds_ppm: *ds,
                        convention: HelmertConvention::PositionVector,
                    })
                }
            }
            _ => Err(ProjError::InvalidParameter(format!(
                "towgs84 expects 0, 3, or 7 values, got {}",
                vals.len()
            ))),
        }
    }

    /// Format parameters as a 0, 3, or 7-element `+towgs84` vector.
    #[must_use]
    pub fn to_towgs84(&self) -> Vec<f64> {
        match *self {
            Self::Identity => Vec::new(),
            Self::Shift3 { dx, dy, dz } => vec![dx, dy, dz],
            Self::Transform7 {
                dx,
                dy,
                dz,
                rx_arcsec,
                ry_arcsec,
                rz_arcsec,
                ds_ppm,
                convention,
            } => {
                let sign = match convention {
                    HelmertConvention::PositionVector => 1.0,
                    HelmertConvention::CoordinateFrame => -1.0,
                };
                vec![
                    dx,
                    dy,
                    dz,
                    sign * rx_arcsec,
                    sign * ry_arcsec,
                    sign * rz_arcsec,
                    ds_ppm,
                ]
            }
        }
    }

    /// Return `true` if this transform is the identity.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Apply forward geocentric Helmert transform (from local datum XYZ to WGS84 XYZ).
    pub fn forward(&self, x: f64, y: f64, z: f64) -> Result<(f64, f64, f64), ProjError> {
        check_finite_3d(x, y, z)?;
        let out = match *self {
            Self::Identity => (x, y, z),
            Self::Shift3 { dx, dy, dz } => (x + dx, y + dy, z + dz),
            Self::Transform7 {
                dx,
                dy,
                dz,
                rx_arcsec,
                ry_arcsec,
                rz_arcsec,
                ds_ppm,
                convention,
            } => {
                let sign = match convention {
                    HelmertConvention::PositionVector => 1.0,
                    HelmertConvention::CoordinateFrame => -1.0,
                };
                let rx = sign * rx_arcsec * ARCSEC_TO_RAD;
                let ry = sign * ry_arcsec * ARCSEC_TO_RAD;
                let rz = sign * rz_arcsec * ARCSEC_TO_RAD;
                let scale = 1.0 + ds_ppm * 1.0e-6;
                let ox = dx + scale * (x - rz * y + ry * z);
                let oy = dy + scale * (rz * x + y - rx * z);
                let oz = dz + scale * (-ry * x + rx * y + z);
                (ox, oy, oz)
            }
        };
        check_finite_3d(out.0, out.1, out.2)?;
        Ok(out)
    }

    /// Apply inverse geocentric Helmert transform (from WGS84 XYZ to local datum XYZ).
    pub fn inverse(&self, x: f64, y: f64, z: f64) -> Result<(f64, f64, f64), ProjError> {
        check_finite_3d(x, y, z)?;
        let out = match *self {
            Self::Identity => (x, y, z),
            Self::Shift3 { dx, dy, dz } => (x - dx, y - dy, z - dz),
            Self::Transform7 {
                dx,
                dy,
                dz,
                rx_arcsec,
                ry_arcsec,
                rz_arcsec,
                ds_ppm,
                convention,
            } => {
                let scale = 1.0 + ds_ppm * 1.0e-6;
                if scale == 0.0 {
                    return Err(ProjError::InvalidParameter(
                        "degenerate Helmert scale factor".to_owned(),
                    ));
                }
                let sign = match convention {
                    HelmertConvention::PositionVector => 1.0,
                    HelmertConvention::CoordinateFrame => -1.0,
                };
                let rx = sign * rx_arcsec * ARCSEC_TO_RAD;
                let ry = sign * ry_arcsec * ARCSEC_TO_RAD;
                let rz = sign * rz_arcsec * ARCSEC_TO_RAD;
                let ux = (x - dx) / scale;
                let uy = (y - dy) / scale;
                let uz = (z - dz) / scale;
                // Exact inverse of (I + skew(r)) is (I - skew(r) + r * r^T) / (1 + |r|^2).
                let norm_sq = rx * rx + ry * ry + rz * rz;
                let dot = rx * ux + ry * uy + rz * uz;
                let denom = 1.0 + norm_sq;
                let ix = (ux + rz * uy - ry * uz + rx * dot) / denom;
                let iy = (-rz * ux + uy + rx * uz + ry * dot) / denom;
                let iz = (ry * ux - rx * uy + uz + rz * dot) / denom;
                (ix, iy, iz)
            }
        };
        check_finite_3d(out.0, out.1, out.2)?;
        Ok(out)
    }
}

/// Convert geodetic `(lon_rad, lat_rad, h_m)` to geocentric Cartesian `(X, Y, Z)` meters.
pub fn geodetic_to_geocentric(
    ell: &Ellipsoid,
    lon_rad: f64,
    lat_rad: f64,
    h: f64,
) -> Result<(f64, f64, f64), ProjError> {
    if !lon_rad.is_finite() || !h.is_finite() {
        return Err(ProjError::OutOfDomain(
            "geodetic coordinate contains NaN or infinity".to_owned(),
        ));
    }
    let phi = validate_lat_rad(lat_rad)?;
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    let nu = ell.prime_vertical_radius(sin_phi);
    let r_xy = (nu + h) * cos_phi;
    let x = r_xy * cos_lon;
    let y = r_xy * sin_lon;
    let z = (nu * ell.one_es() + h) * sin_phi;
    check_finite_3d(x, y, z)?;
    Ok((x, y, z))
}

/// Convert geocentric Cartesian `(X, Y, Z)` meters to geodetic `(lon_rad, lat_rad, h_m)`.
pub fn geocentric_to_geodetic(
    ell: &Ellipsoid,
    x: f64,
    y: f64,
    z: f64,
) -> Result<(f64, f64, f64), ProjError> {
    check_finite_3d(x, y, z)?;
    let rho_xy = x.hypot(y);
    let lon = y.atan2(x);
    let (out_lon, out_lat, out_h) = if rho_xy == 0.0 && z == 0.0 {
        (0.0, core::f64::consts::FRAC_PI_2, -ell.b())
    } else if ell.is_sphere() {
        let radius = rho_xy.hypot(z);
        let lat = z.atan2(rho_xy);
        (lon, lat, radius - ell.a())
    } else if rho_xy == 0.0 {
        let lat = z.signum() * core::f64::consts::FRAC_PI_2;
        (0.0, lat, z.abs() - ell.b())
    } else {
        let semi_major = ell.a();
        let semi_minor = ell.b();
        let es = ell.es();
        let ep2 = ell.ep2();
        let one_minus_f = 1.0 - ell.f();
        // Initial parametric latitude (Bowring) followed by exact fixed-point polish.
        let mut theta = (z * semi_major).atan2(rho_xy * semi_minor);
        let mut phi = 0.0;
        let mut converged = false;
        for _ in 0..16 {
            let (sin_t, cos_t) = theta.sin_cos();
            let next_phi = (z + ep2 * semi_minor * sin_t * sin_t * sin_t)
                .atan2(rho_xy - es * semi_major * cos_t * cos_t * cos_t);
            if (next_phi - phi).abs() <= 1.0e-15 {
                phi = next_phi;
                converged = true;
                break;
            }
            phi = next_phi;
            theta = (one_minus_f * phi.sin()).atan2(phi.cos());
        }
        if !converged {
            return Err(ProjError::NonConvergence("geocentric_to_geodetic"));
        }
        let (sin_phi, cos_phi) = phi.sin_cos();
        let height =
            rho_xy * cos_phi + z * sin_phi - semi_major * (1.0 - es * sin_phi * sin_phi).sqrt();
        (lon, phi, height)
    };
    check_finite_3d(out_lon, out_lat, out_h)?;
    Ok((out_lon, out_lat, out_h))
}

/// Shift geographic coordinates `(lon_rad, lat_rad, h_m)` between two ellipsoids/datums
/// using their `TOWGS84` Helmert transforms through the WGS84 geocentric hub.
pub fn datum_shift_geographic(
    src_ell: &Ellipsoid,
    src_helmert: &HelmertParams,
    dst_ell: &Ellipsoid,
    dst_helmert: &HelmertParams,
    lon_rad: f64,
    lat_rad: f64,
    h: f64,
) -> Result<(f64, f64, f64), ProjError> {
    if !lon_rad.is_finite() || !h.is_finite() {
        return Err(ProjError::OutOfDomain(
            "geographic coordinate contains NaN or infinity".to_owned(),
        ));
    }
    let phi = validate_lat_rad(lat_rad)?;
    if src_ell == dst_ell && src_helmert == dst_helmert {
        return Ok((wrap_lon_rad(lon_rad), phi, h));
    }
    let (x, y, z) = geodetic_to_geocentric(src_ell, lon_rad, phi, h)?;
    let (wx, wy, wz) = src_helmert.forward(x, y, z)?;
    let (dx, dy, dz) = dst_helmert.inverse(wx, wy, wz)?;
    geocentric_to_geodetic(dst_ell, dx, dy, dz)
}

/// Prime meridian definition relative to Greenwich (positive East).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrimeMeridian {
    name: Option<&'static str>,
    lon_deg: f64,
}

struct BuiltinPm {
    name: &'static str,
    lon_deg: f64,
}

const BUILTIN_PMS: &[BuiltinPm] = &[
    BuiltinPm {
        name: "greenwich",
        lon_deg: 0.0,
    },
    BuiltinPm {
        name: "lisbon",
        lon_deg: -(9.0 + 7.0 / 60.0 + 54.862 / 3600.0),
    },
    BuiltinPm {
        name: "paris",
        lon_deg: 2.0 + 20.0 / 60.0 + 14.025 / 3600.0,
    },
    BuiltinPm {
        name: "bogota",
        lon_deg: -(74.0 + 4.0 / 60.0 + 51.3 / 3600.0),
    },
    BuiltinPm {
        name: "madrid",
        lon_deg: -(3.0 + 41.0 / 60.0 + 16.58 / 3600.0),
    },
    BuiltinPm {
        name: "rome",
        lon_deg: 12.0 + 27.0 / 60.0 + 8.4 / 3600.0,
    },
    BuiltinPm {
        name: "bern",
        lon_deg: 7.0 + 26.0 / 60.0 + 22.5 / 3600.0,
    },
    BuiltinPm {
        name: "jakarta",
        lon_deg: 106.0 + 48.0 / 60.0 + 27.79 / 3600.0,
    },
    BuiltinPm {
        name: "ferro",
        lon_deg: -(17.0 + 40.0 / 60.0),
    },
    BuiltinPm {
        name: "brussels",
        lon_deg: 4.0 + 22.0 / 60.0 + 4.71 / 3600.0,
    },
    BuiltinPm {
        name: "stockholm",
        lon_deg: 18.0 + 3.0 / 60.0 + 29.8 / 3600.0,
    },
    BuiltinPm {
        name: "athens",
        lon_deg: 23.0 + 42.0 / 60.0 + 58.815 / 3600.0,
    },
    BuiltinPm {
        name: "oslo",
        lon_deg: 10.0 + 43.0 / 60.0 + 22.5 / 3600.0,
    },
    BuiltinPm {
        name: "copenhagen",
        lon_deg: 12.0 + 34.0 / 60.0 + 40.35 / 3600.0,
    },
];

impl PrimeMeridian {
    /// Greenwich prime meridian (`0.0` degrees).
    #[must_use]
    pub const fn greenwich() -> Self {
        Self {
            name: Some("greenwich"),
            lon_deg: 0.0,
        }
    }

    /// Construct a custom prime meridian at `lon_deg` degrees East of Greenwich.
    pub fn from_deg(lon_deg: f64) -> Result<Self, ProjError> {
        if !lon_deg.is_finite() || lon_deg.abs() > 360.0 {
            return Err(ProjError::InvalidParameter(format!(
                "invalid prime meridian longitude: {lon_deg}"
            )));
        }
        for entry in BUILTIN_PMS {
            if (entry.lon_deg - lon_deg).abs() <= 1.0e-11 {
                return Ok(Self {
                    name: Some(entry.name),
                    lon_deg: entry.lon_deg,
                });
            }
        }
        Ok(Self {
            name: None,
            lon_deg,
        })
    }

    /// Look up a built-in prime meridian by name or EPSG code (`8901..=8911`).
    pub fn from_name(name: &str) -> Result<Self, ProjError> {
        let trimmed = name.trim();
        for entry in BUILTIN_PMS {
            if entry.name.eq_ignore_ascii_case(trimmed) {
                return Ok(Self {
                    name: Some(entry.name),
                    lon_deg: entry.lon_deg,
                });
            }
        }
        Err(ProjError::UnknownIdentifier(format!(
            "unknown prime meridian: {name}"
        )))
    }

    /// Look up a built-in prime meridian by EPSG code (`8901..=8911`).
    pub fn from_epsg(code: u16) -> Result<Self, ProjError> {
        let idx = match code {
            8901 => 0,
            8902 => 1,
            8903 => 2,
            8904 => 3,
            8905 => 4,
            8906 => 5,
            8907 => 6,
            8908 => 7,
            8909 => 8,
            8910 => 9,
            8911 => 10,
            _ => {
                return Err(ProjError::UnknownIdentifier(format!(
                    "unknown EPSG prime meridian code: {code}"
                )));
            }
        };
        Ok(Self {
            name: Some(BUILTIN_PMS[idx].name),
            lon_deg: BUILTIN_PMS[idx].lon_deg,
        })
    }

    /// Longitude offset from Greenwich in degrees (East positive).
    #[must_use]
    #[inline]
    pub fn lon_deg(&self) -> f64 {
        self.lon_deg
    }

    /// Longitude offset from Greenwich in radians (East positive).
    #[must_use]
    #[inline]
    pub fn lon_rad(&self) -> f64 {
        self.lon_deg * DEG_TO_RAD
    }

    /// Canonical PROJ name if matching a built-in prime meridian.
    #[must_use]
    #[inline]
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }

    /// Convert a longitude relative to this prime meridian (radians) into Greenwich longitude (radians).
    #[must_use]
    #[inline]
    pub fn to_greenwich_rad(&self, lon_rad: f64) -> f64 {
        if self.lon_deg == 0.0 {
            wrap_lon_rad(lon_rad)
        } else {
            wrap_lon_rad(lon_rad + self.lon_rad())
        }
    }

    /// Convert a Greenwich longitude (radians) into longitude relative to this prime meridian (radians).
    #[must_use]
    #[inline]
    pub fn from_greenwich_rad(&self, lon_rad: f64) -> f64 {
        if self.lon_deg == 0.0 {
            wrap_lon_rad(lon_rad)
        } else {
            wrap_lon_rad(lon_rad - self.lon_rad())
        }
    }
}

/// Linear unit of measure conversion factor to meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearUnit {
    name: Option<&'static str>,
    to_meter: f64,
}

struct BuiltinLinearUnit {
    name: &'static str,
    to_meter: f64,
}

const US_SURVEY_FOOT: f64 = 1200.0 / 3937.0;

const BUILTIN_LINEAR_UNITS: &[BuiltinLinearUnit] = &[
    BuiltinLinearUnit {
        name: "m",
        to_meter: 1.0,
    },
    BuiltinLinearUnit {
        name: "km",
        to_meter: 1000.0,
    },
    BuiltinLinearUnit {
        name: "dm",
        to_meter: 0.1,
    },
    BuiltinLinearUnit {
        name: "cm",
        to_meter: 0.01,
    },
    BuiltinLinearUnit {
        name: "mm",
        to_meter: 0.001,
    },
    BuiltinLinearUnit {
        name: "ft",
        to_meter: 0.3048,
    },
    BuiltinLinearUnit {
        name: "us-ft",
        to_meter: US_SURVEY_FOOT,
    },
    BuiltinLinearUnit {
        name: "yd",
        to_meter: 0.9144,
    },
    BuiltinLinearUnit {
        name: "us-yd",
        to_meter: 3.0 * US_SURVEY_FOOT,
    },
    BuiltinLinearUnit {
        name: "in",
        to_meter: 0.0254,
    },
    BuiltinLinearUnit {
        name: "us-in",
        to_meter: US_SURVEY_FOOT / 12.0,
    },
    BuiltinLinearUnit {
        name: "mi",
        to_meter: 1609.344,
    },
    BuiltinLinearUnit {
        name: "us-mi",
        to_meter: 5280.0 * US_SURVEY_FOOT,
    },
    BuiltinLinearUnit {
        name: "kmi",
        to_meter: 1852.0,
    },
    BuiltinLinearUnit {
        name: "fath",
        to_meter: 1.8288,
    },
    BuiltinLinearUnit {
        name: "ch",
        to_meter: 20.1168,
    },
    BuiltinLinearUnit {
        name: "us-ch",
        to_meter: 66.0 * US_SURVEY_FOOT,
    },
    BuiltinLinearUnit {
        name: "link",
        to_meter: 0.201_168,
    },
    BuiltinLinearUnit {
        name: "ind-ft",
        to_meter: 0.304_798_41,
    },
    BuiltinLinearUnit {
        name: "ind-yd",
        to_meter: 0.914_395_23,
    },
    BuiltinLinearUnit {
        name: "ind-ch",
        to_meter: 20.116_695_06,
    },
];

impl LinearUnit {
    /// International metre (`to_meter = 1.0`).
    #[must_use]
    pub const fn meter() -> Self {
        Self {
            name: Some("m"),
            to_meter: 1.0,
        }
    }

    /// Construct from an explicit `to_meter` multiplier.
    pub fn from_to_meter(to_meter: f64) -> Result<Self, ProjError> {
        if !to_meter.is_finite() || to_meter <= 0.0 {
            return Err(ProjError::InvalidParameter(format!(
                "linear unit to_meter must be finite and positive: {to_meter}"
            )));
        }
        for entry in BUILTIN_LINEAR_UNITS {
            if (entry.to_meter - to_meter).abs() <= entry.to_meter * 1.0e-12 {
                return Ok(Self {
                    name: Some(entry.name),
                    to_meter: entry.to_meter,
                });
            }
        }
        Ok(Self {
            name: None,
            to_meter,
        })
    }

    /// Look up by PROJ short name or WKT unit name.
    pub fn from_name(name: &str) -> Result<Self, ProjError> {
        let lower = name.trim().to_ascii_lowercase();
        let canonical = match lower.as_str() {
            "metre" | "meter" | "meters" | "metres" | "m" => "m",
            "kilometre" | "kilometer" | "km" => "km",
            "decimeter" | "decimetre" | "dm" => "dm",
            "centimetre" | "centimeter" | "cm" => "cm",
            "millimetre" | "millimeter" | "mm" => "mm",
            "foot" | "international foot" | "ft" => "ft",
            "us survey foot" | "foot_us" | "us_survey_foot" | "us-ft" => "us-ft",
            "yard" | "yd" => "yd",
            "us survey yard" | "yard_us" | "us-yd" => "us-yd",
            "inch" | "international inch" | "in" => "in",
            "us survey inch" | "inch_us" | "us-in" => "us-in",
            "statute mile" | "mile" | "mi" => "mi",
            "us survey mile" | "us-mi" => "us-mi",
            "nautical mile" | "kmi" => "kmi",
            "fathom" | "fath" => "fath",
            "chain" | "ch" => "ch",
            "us survey chain" | "us-ch" => "us-ch",
            "link" => "link",
            "indian foot (1937)" | "ind-ft" => "ind-ft",
            "indian yard (1937)" | "ind-yd" => "ind-yd",
            "indian chain" | "ind-ch" => "ind-ch",
            _ => {
                return Err(ProjError::UnknownIdentifier(format!(
                    "unknown linear unit: {name}"
                )));
            }
        };
        for entry in BUILTIN_LINEAR_UNITS {
            if entry.name == canonical {
                return Ok(Self {
                    name: Some(entry.name),
                    to_meter: entry.to_meter,
                });
            }
        }
        unreachable!("canonical unit must exist in BUILTIN_LINEAR_UNITS")
    }

    /// Look up by EPSG / `GeoTIFF` unit code (`9001..=9015`).
    pub fn from_epsg(code: u16) -> Result<Self, ProjError> {
        match code {
            9001 => Self::from_name("m"),
            9002 => Self::from_name("ft"),
            9003 => Self::from_name("us-ft"),
            9004 => Self::from_to_meter(0.304_812_253), // Clarke / Modified American foot
            9005 => Self::from_to_meter(0.304_797_265_4), // Clarke's foot
            9006 => Self::from_name("ind-ft"),
            9007 => Self::from_name("link"),
            9008 => Self::from_to_meter(0.201_167_824_943_758_72),
            9009 => Self::from_to_meter(0.201_167_651_215_526_32),
            9010 => Self::from_to_meter(20.116_782_494_375_872),
            9011 => Self::from_to_meter(20.116_765_121_552_63),
            9012 => Self::from_to_meter(0.914_398_414_616_028_7),
            9013 => Self::from_name("ind-yd"),
            9014 => Self::from_name("fath"),
            9015 | 9030 => Self::from_name("kmi"),
            9036 => Self::from_name("km"),
            _ => Err(ProjError::UnknownIdentifier(format!(
                "unknown EPSG linear unit code: {code}"
            ))),
        }
    }

    /// Multiplier converting values in this unit to meters.
    #[must_use]
    pub fn to_meter(&self) -> f64 {
        self.to_meter
    }

    /// Canonical PROJ short name if known.
    #[must_use]
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }

    /// Convert a quantity from meters into this unit.
    #[must_use]
    pub fn from_meters(&self, meters: f64) -> f64 {
        meters / self.to_meter
    }

    /// Convert a quantity in this unit into meters.
    #[must_use]
    pub fn to_meters(&self, value: f64) -> f64 {
        value * self.to_meter
    }
}

/// Angular unit of measure conversion factor to radians and degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngularUnit {
    name: Option<&'static str>,
    to_rad: f64,
}

impl AngularUnit {
    /// Decimal degree (`to_rad = pi / 180`).
    #[must_use]
    pub const fn degree() -> Self {
        Self {
            name: Some("degree"),
            to_rad: DEG_TO_RAD,
        }
    }

    /// Radian (`to_rad = 1.0`).
    #[must_use]
    pub const fn radian() -> Self {
        Self {
            name: Some("radian"),
            to_rad: 1.0,
        }
    }

    /// Construct from an explicit `to_rad` multiplier.
    pub fn from_to_rad(to_rad: f64) -> Result<Self, ProjError> {
        if !to_rad.is_finite() || to_rad <= 0.0 {
            return Err(ProjError::InvalidParameter(format!(
                "angular unit factor must be finite and positive: {to_rad}"
            )));
        }
        let name = if (to_rad - 1.0).abs() <= 1.0e-12 {
            Some("radian")
        } else if (to_rad - DEG_TO_RAD).abs() <= 1.0e-14 {
            Some("degree")
        } else if (to_rad - DEG_TO_RAD / 60.0).abs() <= 1.0e-16 {
            Some("arc-minute")
        } else if (to_rad - ARCSEC_TO_RAD).abs() <= 1.0e-17 {
            Some("arc-second")
        } else if (to_rad - core::f64::consts::PI / 200.0).abs() <= 1.0e-14 {
            Some("grad")
        } else {
            None
        };
        Ok(Self { name, to_rad })
    }

    /// Look up an angular unit by name.
    pub fn from_name(name: &str) -> Result<Self, ProjError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rad" | "radian" | "radians" => Ok(Self::radian()),
            "deg" | "degree" | "degrees" => Ok(Self::degree()),
            "arc-minute" | "arcminute" | "arcmin" => Self::from_to_rad(DEG_TO_RAD / 60.0),
            "arc-second" | "arcsecond" | "arcsec" => Self::from_to_rad(ARCSEC_TO_RAD),
            "grad" | "gon" | "grads" | "gons" => Self::from_to_rad(core::f64::consts::PI / 200.0),
            _ => Err(ProjError::UnknownIdentifier(format!(
                "unknown angular unit: {name}"
            ))),
        }
    }

    /// Look up by EPSG / `GeoTIFF` angular unit code (`9101..=9106`, `9122`).
    pub fn from_epsg(code: u16) -> Result<Self, ProjError> {
        match code {
            9101 => Ok(Self::radian()),
            9102 | 9122 => Ok(Self::degree()),
            9103 => Self::from_to_rad(DEG_TO_RAD / 60.0),
            9104 => Self::from_to_rad(ARCSEC_TO_RAD),
            9105 | 9106 => Self::from_to_rad(core::f64::consts::PI / 200.0),
            _ => Err(ProjError::UnknownIdentifier(format!(
                "unknown EPSG angular unit code: {code}"
            ))),
        }
    }

    /// Multiplier converting values in this unit to radians.
    #[must_use]
    pub fn to_rad_factor(&self) -> f64 {
        self.to_rad
    }

    /// Multiplier converting values in this unit to degrees.
    #[must_use]
    pub fn to_deg_factor(&self) -> f64 {
        self.to_rad * RAD_TO_DEG
    }

    /// Canonical name if known.
    #[must_use]
    pub fn name(&self) -> Option<&'static str> {
        self.name
    }

    /// Convert an angle in this unit into radians.
    #[must_use]
    pub fn to_rad(&self, value: f64) -> f64 {
        value * self.to_rad
    }

    /// Convert an angle in radians into this unit.
    #[must_use]
    pub fn from_rad(&self, rad: f64) -> f64 {
        rad / self.to_rad
    }
}

/// Cardinal direction of a 3D coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisDirection {
    /// Positive East (internal axis 0, sign +1).
    East,
    /// Positive West (internal axis 0, sign -1).
    West,
    /// Positive North (internal axis 1, sign +1).
    North,
    /// Positive South (internal axis 1, sign -1).
    South,
    /// Positive Up (internal axis 2, sign +1).
    Up,
    /// Positive Down (internal axis 2, sign -1).
    Down,
}

impl AxisDirection {
    fn from_char(ch: char) -> Result<Self, ProjError> {
        match ch.to_ascii_lowercase() {
            'e' => Ok(Self::East),
            'w' => Ok(Self::West),
            'n' => Ok(Self::North),
            's' => Ok(Self::South),
            'u' => Ok(Self::Up),
            'd' => Ok(Self::Down),
            _ => Err(ProjError::ParseError(format!(
                "invalid axis direction char '{ch}'"
            ))),
        }
    }

    fn to_char(self) -> char {
        match self {
            Self::East => 'e',
            Self::West => 'w',
            Self::North => 'n',
            Self::South => 's',
            Self::Up => 'u',
            Self::Down => 'd',
        }
    }

    #[inline]
    const fn slot_and_sign(self) -> (usize, f64) {
        match self {
            Self::East => (0, 1.0),
            Self::West => (0, -1.0),
            Self::North => (1, 1.0),
            Self::South => (1, -1.0),
            Self::Up => (2, 1.0),
            Self::Down => (2, -1.0),
        }
    }
}

/// 3D axis orientation specifier compatible with PROJ `+axis=...` (e.g. `enu`, `neu`, `wsu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisOrder {
    axes: [AxisDirection; 3],
}

impl AxisOrder {
    /// Standard East-North-Up (`enu`) axis order.
    #[must_use]
    pub const fn enu() -> Self {
        Self {
            axes: [AxisDirection::East, AxisDirection::North, AxisDirection::Up],
        }
    }

    /// Standard North-East-Up (`neu`) axis order.
    #[must_use]
    pub const fn neu() -> Self {
        Self {
            axes: [AxisDirection::North, AxisDirection::East, AxisDirection::Up],
        }
    }

    /// South-Orientated West-South-Up (`wsu`) axis order.
    #[must_use]
    pub const fn wsu() -> Self {
        Self {
            axes: [AxisDirection::West, AxisDirection::South, AxisDirection::Up],
        }
    }

    /// Parse a 3-character PROJ `+axis=` string (such as `"enu"`, `"neu"`, `"wsu"`, `"ned"`).
    pub fn from_proj4(spec: &str) -> Result<Self, ProjError> {
        let chars: Vec<char> = spec.trim().chars().collect();
        if chars.len() != 3 {
            return Err(ProjError::ParseError(format!(
                "axis specification must have 3 characters, got '{spec}'"
            )));
        }
        let axes = [
            AxisDirection::from_char(chars[0])?,
            AxisDirection::from_char(chars[1])?,
            AxisDirection::from_char(chars[2])?,
        ];
        let mut seen = [false; 3];
        for dir in axes {
            let (slot, _) = dir.slot_and_sign();
            if seen[slot] {
                return Err(ProjError::InvalidParameter(format!(
                    "duplicate axis orientation in '{spec}'"
                )));
            }
            seen[slot] = true;
        }
        Ok(Self { axes })
    }

    /// Format as a 3-character PROJ `+axis=` string.
    #[must_use]
    pub fn to_proj4(&self) -> String {
        self.axes.iter().map(|a| a.to_char()).collect()
    }

    /// Return the 3 axis directions.
    #[must_use]
    pub const fn axes(&self) -> [AxisDirection; 3] {
        self.axes
    }

    /// Convert internal `(east, north, up)` coordinates into external ordered coordinates.
    #[must_use]
    #[inline]
    pub fn from_internal_3d(&self, east: f64, north: f64, up: f64) -> (f64, f64, f64) {
        if *self == Self::enu() {
            return (east, north, up);
        }
        let internal = [east, north, up];
        let pick = |dir: AxisDirection| {
            let (slot, sign) = dir.slot_and_sign();
            internal[slot] * sign
        };
        (pick(self.axes[0]), pick(self.axes[1]), pick(self.axes[2]))
    }

    /// Convert external ordered coordinates into internal `(east, north, up)`.
    #[must_use]
    #[inline]
    pub fn to_internal_3d(&self, a: f64, b: f64, c: f64) -> (f64, f64, f64) {
        if *self == Self::enu() {
            return (a, b, c);
        }
        let external = [a, b, c];
        let mut out = [0.0; 3];
        for (idx, dir) in self.axes.iter().enumerate() {
            let (slot, sign) = dir.slot_and_sign();
            out[slot] = external[idx] * sign;
        }
        (out[0], out[1], out[2])
    }

    /// Convert internal 2D `(east, north)` into external horizontal coordinates
    /// (requires the vertical axis to sit in slot 2).
    #[inline]
    pub fn from_internal_2d(&self, east: f64, north: f64) -> Result<(f64, f64), ProjError> {
        if *self == Self::enu() {
            return Ok((east, north));
        }
        if self.axes[2].slot_and_sign().0 != 2 {
            return Err(Self::err_axis_2d(*self));
        }
        let (x, y, _) = self.from_internal_3d(east, north, 0.0);
        Ok((x, y))
    }

    /// Convert external 2D horizontal coordinates into internal `(east, north)`.
    #[inline]
    pub fn to_internal_2d(&self, x: f64, y: f64) -> Result<(f64, f64), ProjError> {
        if *self == Self::enu() {
            return Ok((x, y));
        }
        if self.axes[2].slot_and_sign().0 != 2 {
            return Err(Self::err_axis_2d(*self));
        }
        let (e, n, _) = self.to_internal_3d(x, y, 0.0);
        Ok((e, n))
    }

    #[cold]
    #[inline(never)]
    fn err_axis_2d(order: Self) -> ProjError {
        ProjError::InvalidParameter(format!(
            "2D axis conversion requires vertical axis last, got {}",
            order.to_proj4()
        ))
    }
}
