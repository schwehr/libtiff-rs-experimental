// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Bidirectional PROJ.4 string parser, formatter, and coordinate transformation builder (`S2-T04`).

use core::fmt;

use crate::helmert::{
    AngularUnit, AxisOrder, HelmertParams, LinearUnit, PrimeMeridian, datum_shift_geographic,
    geocentric_to_geodetic, geodetic_to_geocentric,
};
use crate::projections::{
    AlaskaConformal, AlbersEqualArea, AzimuthalEquidistant, CassiniSoldner, CylindricalEqualArea,
    EckertIV, EckertVI, EquidistantConic, Equirectangular, Gnomonic, Laborde,
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Miller, Mollweide,
    NewZealandMapGrid, ObliqueMercator, ObliqueStereographic, Orthographic, PolarStereographic,
    Polyconic, Projection, ProjectionSpec, Robinson, Sinusoidal, Stereographic,
    SwissObliqueCylindrical, TransverseMercator, TransverseMercatorSouthOrientated, Utm,
    VanDerGrinten, WebMercator,
};
use crate::{
    ARCSEC_TO_RAD, DEG_TO_RAD, Ellipsoid, ProjError, RAD_TO_DEG, check_finite_2d, check_finite_3d,
    validate_lat_rad, wrap_lon_rad,
};

/// Parsed representation of a PROJ.4 CRS / operation string.
#[derive(Debug, Clone, PartialEq, Default)]
#[expect(clippy::struct_excessive_bools)]
pub struct Proj4Def {
    /// Projection family (`+proj=`, e.g. `"tmerc"`, `"utm"`, `"lcc"`, `"longlat"`).
    pub proj: Option<String>,
    /// UTM zone (`+zone=1..=60`).
    pub zone: Option<u8>,
    /// UTM southern hemisphere flag (`+south`).
    pub south: bool,
    /// Built-in datum identifier (`+datum=`).
    pub datum: Option<String>,
    /// Built-in ellipsoid identifier (`+ellps=`).
    pub ellps: Option<String>,
    /// Semi-major axis in meters (`+a=`).
    pub a: Option<f64>,
    /// Semi-minor axis in meters (`+b=`).
    pub b: Option<f64>,
    /// Inverse flattening (`+rf=`).
    pub rf: Option<f64>,
    /// Flattening (`+f=`).
    pub f: Option<f64>,
    /// Squared eccentricity (`+es=`).
    pub es: Option<f64>,
    /// First eccentricity (`+e=`).
    pub e: Option<f64>,
    /// Sphere radius (`+R=`).
    pub r_sphere: Option<f64>,
    /// Authalic sphere flag (`+R_A`).
    pub r_a: bool,
    /// Latitude of origin in degrees (`+lat_0=`).
    pub lat_0: Option<f64>,
    /// First standard parallel or first point latitude in degrees (`+lat_1=`).
    pub lat_1: Option<f64>,
    /// Second standard parallel or second point latitude in degrees (`+lat_2=`).
    pub lat_2: Option<f64>,
    /// Latitude of true scale in degrees (`+lat_ts=`).
    pub lat_ts: Option<f64>,
    /// Central meridian in degrees (`+lon_0=`).
    pub lon_0: Option<f64>,
    /// Projection center longitude in degrees (`+lonc=`).
    pub lonc: Option<f64>,
    /// First point longitude in degrees (`+lon_1=`).
    pub lon_1: Option<f64>,
    /// Second point longitude in degrees (`+lon_2=`).
    pub lon_2: Option<f64>,
    /// Azimuth in degrees (`+alpha=`).
    pub alpha: Option<f64>,
    /// Rectified grid angle in degrees (`+gamma=`).
    pub gamma: Option<f64>,
    /// Laborde azimuth in degrees (`+azi=`).
    pub azi: Option<f64>,
    /// Central scale factor (`+k_0=` or `+k=`).
    pub k_0: Option<f64>,
    /// False easting in meters (`+x_0=`).
    pub x_0: Option<f64>,
    /// False northing in meters (`+y_0=`).
    pub y_0: Option<f64>,
    /// Prime meridian name or offset (`+pm=`).
    pub pm: Option<String>,
    /// Horizontal linear unit name (`+units=`).
    pub units: Option<String>,
    /// Horizontal linear unit conversion factor to meters (`+to_meter=`).
    pub to_meter: Option<f64>,
    /// Vertical linear unit name (`+vunits=`).
    pub vunits: Option<String>,
    /// Vertical linear unit conversion factor to meters (`+vto_meter=`).
    pub vto_meter: Option<f64>,
    /// 3- or 7-element Helmert shift (`+towgs84=`).
    pub towgs84: Option<Vec<f64>>,
    /// Grid shift specification (`+nadgrids=`).
    pub nadgrids: Option<String>,
    /// Suppress PROJ defaults file (`+no_defs`).
    pub no_defs: bool,
    /// Legacy init lookup (`+init=epsg:...`).
    pub init: Option<String>,
    /// 3-character axis order (`+axis=`, e.g. `"enu"`, `"wsu"`).
    pub axis: Option<String>,
    /// Hotine Variant A flag (`+no_uoff`).
    pub no_uoff: bool,
    /// Unrotated Oblique Mercator flag (`+no_rot`).
    pub no_rot: bool,
    /// Disable longitude wrapping (`+over`).
    pub over: bool,
    /// Geocentric latitude input flag (`+geoc`).
    pub geoc: bool,
    /// WKT provenance marker (`+wktext`).
    pub wktext: bool,
    /// Explicit CRS marker (`+type=crs`).
    pub is_crs: bool,
    /// Belgian Lambert 72 (`EPSG:9803`) `-29.2985"` rotation marker for WKT/PROJ round-trip.
    pub lcc_belgium: bool,
}

/// Parse a decimal degree or PROJ DMS string (e.g. `"45d30'15.5\"N"`, `"-122d40'W"`, `"2.5"`).
pub fn parse_dms_deg(raw: &str) -> Result<f64, ProjError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ProjError::ParseError("empty angle value".to_owned()));
    }
    if let Ok(val) = trimmed.parse::<f64>() {
        if val.is_finite() {
            return Ok(val);
        }
        return Err(ProjError::ParseError(format!("non-finite angle '{raw}'")));
    }

    let mut body = trimmed;
    let mut hemi_sign = 1.0_f64;
    if let Some(last) = body.chars().last() {
        match last {
            'N' | 'n' | 'E' | 'e' => {
                body = &body[..body.len() - 1];
            }
            'S' | 's' | 'W' | 'w' => {
                hemi_sign = -1.0;
                body = &body[..body.len() - 1];
            }
            _ => {}
        }
    }
    let lead_sign = if let Some(rest) = body.strip_prefix('-') {
        body = rest;
        -1.0
    } else if let Some(rest) = body.strip_prefix('+') {
        body = rest;
        1.0
    } else {
        1.0
    };

    let Some((deg_str, after_deg)) = body.split_once(['d', 'D']) else {
        return Err(ProjError::ParseError(format!("invalid DMS angle '{raw}'")));
    };
    let deg: f64 = deg_str
        .parse()
        .map_err(|_| ProjError::ParseError(format!("invalid degrees in '{raw}'")))?;
    let mut total = deg;
    if !after_deg.is_empty() {
        let (min_str, after_min) = if let Some((m, rest)) = after_deg.split_once('\'') {
            (m, rest)
        } else if let Some(s) = after_deg.strip_suffix('"') {
            ("", s)
        } else {
            return Err(ProjError::ParseError(format!(
                "invalid minutes/seconds in '{raw}'"
            )));
        };
        if !min_str.is_empty() {
            let min: f64 = min_str
                .parse()
                .map_err(|_| ProjError::ParseError(format!("invalid minutes in '{raw}'")))?;
            total += min / 60.0;
        }
        if !after_min.is_empty() {
            let sec_str = after_min.strip_suffix('"').unwrap_or(after_min);
            if !sec_str.is_empty() {
                let sec: f64 = sec_str
                    .parse()
                    .map_err(|_| ProjError::ParseError(format!("invalid seconds in '{raw}'")))?;
                total += sec / 3600.0;
            }
        }
    }
    if !total.is_finite() {
        return Err(ProjError::ParseError(format!("non-finite DMS '{raw}'")));
    }
    Ok(lead_sign * hemi_sign * total)
}

fn parse_float(key: &str, val: &str) -> Result<f64, ProjError> {
    let parsed: f64 = val
        .trim()
        .parse()
        .map_err(|_| ProjError::ParseError(format!("invalid float for +{key}={val}")))?;
    if !parsed.is_finite() {
        return Err(ProjError::ParseError(format!(
            "non-finite value for +{key}={val}"
        )));
    }
    Ok(parsed)
}

fn require_val<'a>(key: &str, val: Option<&'a str>) -> Result<&'a str, ProjError> {
    val.filter(|s| !s.is_empty())
        .ok_or_else(|| ProjError::ParseError(format!("missing value for +{key}")))
}

fn ellipsoid_with_a(a: f64, e_ref: Ellipsoid) -> Result<Ellipsoid, ProjError> {
    if e_ref.is_sphere() {
        Ellipsoid::sphere(a)
    } else {
        Ellipsoid::from_a_rf(a, e_ref.rf())
    }
}

fn datum_defaults(name: &str) -> Option<(&'static str, &'static [f64])> {
    match name.to_ascii_lowercase().as_str() {
        "wgs84" => Some(("WGS84", &[0.0, 0.0, 0.0])),
        "nad83" => Some(("GRS80", &[0.0, 0.0, 0.0])),
        "nad27" => Some(("clrk66", &[-8.0, 160.0, 176.0])),
        "ggrs87" => Some(("GRS80", &[-199.87, 74.79, 246.62])),
        "osgb36" => Some((
            "airy",
            &[446.448, -125.157, 542.06, 0.15, 0.247, 0.842, -20.489],
        )),
        "potsdam" => Some(("bessel", &[598.1, 73.7, 418.2, 0.202, 0.045, -2.455, 6.7])),
        "carthage" => Some(("clrk80ign", &[-263.0, 6.0, 431.0])),
        "hermannskogel" => Some((
            "bessel",
            &[577.326, 90.129, 463.919, 5.137, 1.474, 5.297, 2.4232],
        )),
        "ire65" => Some((
            "mod_airy",
            &[482.5, -130.6, 564.6, -1.042, -0.214, -0.631, 8.15],
        )),
        "nzgd49" => Some(("intl", &[59.47, -5.04, 187.44, 0.47, -0.1, 1.024, -4.5993])),
        _ => None,
    }
}

/// Resolve common `+init=epsg:...` codes directly into PROJ.4 definitions without external files.
#[must_use]
pub fn builtin_epsg_proj4(code: u32) -> Option<String> {
    match code {
        4326 | 4979 => Some("+proj=longlat +datum=WGS84 +no_defs".to_owned()),
        4269 => Some("+proj=longlat +datum=NAD83 +no_defs".to_owned()),
        4267 => Some("+proj=longlat +datum=NAD27 +no_defs".to_owned()),
        4322 => Some("+proj=longlat +ellps=WGS72 +no_defs".to_owned()),
        4978 => Some("+proj=geocent +datum=WGS84 +units=m +no_defs".to_owned()),
        3857 | 900_913 => Some(
            "+proj=webmerc +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=6378137 +b=6378137 +units=m +no_defs"
                .to_owned(),
        ),
        3395 => Some(
            "+proj=merc +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs".to_owned(),
        ),
        3413 => Some(
            "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
                .to_owned(),
        ),
        3031 => Some(
            "+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
                .to_owned(),
        ),
        27200 => Some(
            "+proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 +datum=nzgd49 +units=m +no_defs"
                .to_owned(),
        ),
        21781 => Some(
            "+proj=somerc +lat_0=46.9524055555556 +lon_0=7.43958333333333 +k_0=1 +x_0=600000 +y_0=200000 +ellps=bessel +towgs84=674.374,15.056,405.346,0,0,0,0 +units=m +no_defs"
                .to_owned(),
        ),
        31370 => Some(
            "+proj=lcc +lat_0=90 +lon_0=4.36748666666667 +lat_1=51.1666672333333 +lat_2=49.8333339 +x_0=150000.013 +y_0=5400088.438 +ellps=intl +units=m +no_defs"
                .to_owned(),
        ),
        32601..=32660 => {
            let z = code - 32600;
            Some(format!("+proj=utm +zone={z} +datum=WGS84 +units=m +no_defs"))
        }
        32701..=32760 => {
            let z = code - 32700;
            Some(format!(
                "+proj=utm +zone={z} +south +datum=WGS84 +units=m +no_defs"
            ))
        }
        26901..=26923 => {
            let z = code - 26900;
            Some(format!("+proj=utm +zone={z} +datum=NAD83 +units=m +no_defs"))
        }
        _ => None,
    }
}

fn format_num(v: f64) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    let s = format!("{v:.15}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_owned()
}

impl Proj4Def {
    /// Parse a PROJ.4 string into a [`Proj4Def`], expanding built-in `+init=epsg:...` codes if present.
    pub fn parse(input: &str) -> Result<Self, ProjError> {
        Self::parse_with_init(input, builtin_epsg_proj4)
    }

    /// Parse a PROJ.4 string with a caller-supplied `+init=epsg:...` resolver.
    pub fn parse_with_init<F>(input: &str, init_resolver: F) -> Result<Self, ProjError>
    where
        F: Fn(u32) -> Option<String>,
    {
        let tokens: Vec<&str> = input.split_whitespace().collect();
        if tokens.is_empty() {
            return Err(ProjError::ParseError("empty PROJ.4 string".to_owned()));
        }
        let mut parsed_tokens = Vec::with_capacity(tokens.len());
        let mut def = Self::default();
        let mut init_applied = false;
        for tok in tokens {
            let stripped = tok.strip_prefix('+').ok_or_else(|| {
                ProjError::ParseError(format!("PROJ.4 token must start with '+': '{tok}'"))
            })?;
            if stripped.is_empty() {
                return Err(ProjError::ParseError("empty '+' token".to_owned()));
            }
            let (key, val) = match stripped.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (stripped, None),
            };
            if key == "init" {
                let v = require_val(key, val)?;
                if !init_applied {
                    let lower = v.to_ascii_lowercase();
                    let code_str = lower.strip_prefix("epsg:").ok_or_else(|| {
                        ProjError::UnsupportedMethod(format!("unsupported +init={v}"))
                    })?;
                    let code: u32 = code_str.parse().map_err(|_| {
                        ProjError::ParseError(format!("invalid EPSG code in +init={v}"))
                    })?;
                    let expanded = init_resolver(code).ok_or_else(|| {
                        ProjError::UnsupportedMethod(format!("unknown EPSG code {code}"))
                    })?;
                    def = Self::parse(&expanded)?;
                    init_applied = true;
                }
                def.init = Some(v.to_owned());
            } else {
                parsed_tokens.push((key, val));
            }
        }
        for (key, val) in parsed_tokens {
            def.apply_token(key, val)?;
        }
        Ok(def)
    }

    fn apply_token(&mut self, key: &str, val: Option<&str>) -> Result<(), ProjError> {
        match key {
            "zone" => {
                let v = require_val(key, val)?;
                let z: u8 = v
                    .parse()
                    .map_err(|_| ProjError::ParseError(format!("invalid +zone={v}")))?;
                if !(1..=60).contains(&z) {
                    return Err(ProjError::InvalidParameter(format!(
                        "UTM zone out of range 1..=60: {z}"
                    )));
                }
                self.zone = Some(z);
            }
            "south" => self.south = true,
            "R_A" => self.r_a = true,
            "proj" | "datum" | "ellps" | "pm" | "units" | "vunits" | "nadgrids" => {
                let v = require_val(key, val)?.to_owned();
                let slot = match key {
                    "proj" => &mut self.proj,
                    "datum" => &mut self.datum,
                    "ellps" => &mut self.ellps,
                    "pm" => &mut self.pm,
                    "units" => &mut self.units,
                    "vunits" => &mut self.vunits,
                    _ => &mut self.nadgrids,
                };
                *slot = Some(v);
            }
            "a" | "b" | "rf" | "f" | "es" | "e" | "R" | "k" | "k_0" | "x_0" | "y_0"
            | "to_meter" | "vto_meter" => {
                let v = parse_float(key, require_val(key, val)?)?;
                let slot = match key {
                    "a" => &mut self.a,
                    "b" => &mut self.b,
                    "rf" => &mut self.rf,
                    "f" => &mut self.f,
                    "es" => &mut self.es,
                    "e" => &mut self.e,
                    "R" => &mut self.r_sphere,
                    "k" | "k_0" => &mut self.k_0,
                    "x_0" => &mut self.x_0,
                    "y_0" => &mut self.y_0,
                    "to_meter" => &mut self.to_meter,
                    _ => &mut self.vto_meter,
                };
                *slot = Some(v);
            }
            "lat_0" | "lat_1" | "lat_2" | "lat_ts" | "lon_0" | "lonc" | "lon_1" | "lon_2"
            | "alpha" | "gamma" | "azi" => {
                let v = parse_dms_deg(require_val(key, val)?)?;
                let slot = match key {
                    "lat_0" => &mut self.lat_0,
                    "lat_1" => &mut self.lat_1,
                    "lat_2" => &mut self.lat_2,
                    "lat_ts" => &mut self.lat_ts,
                    "lon_0" => &mut self.lon_0,
                    "lonc" => &mut self.lonc,
                    "lon_1" => &mut self.lon_1,
                    "lon_2" => &mut self.lon_2,
                    "alpha" => &mut self.alpha,
                    "gamma" => &mut self.gamma,
                    _ => &mut self.azi,
                };
                *slot = Some(v);
            }
            "towgs84" => {
                let v = require_val(key, val)?;
                let mut vals = Vec::new();
                for part in v.split(',') {
                    vals.push(parse_float(key, part)?);
                }
                // Validate length eagerly (3 or 7).
                let _ = HelmertParams::from_towgs84(&vals)?;
                self.towgs84 = Some(vals);
            }
            "no_defs" => self.no_defs = true,
            "axis" => {
                let v = require_val(key, val)?;
                let _ = AxisOrder::from_proj4(v)?;
                self.axis = Some(v.to_ascii_lowercase());
            }
            "no_uoff" | "no_off" => self.no_uoff = true,
            "no_rot" => self.no_rot = true,
            "over" => self.over = true,
            "geoc" => self.geoc = true,
            "wktext" => self.wktext = true,
            "type" => {
                let v = require_val(key, val)?;
                if v.eq_ignore_ascii_case("crs") {
                    self.is_crs = true;
                } else {
                    return Err(ProjError::ParseError(format!("unsupported +type={v}")));
                }
            }
            other => {
                return Err(ProjError::ParseError(format!(
                    "unrecognized PROJ.4 parameter '+{other}'"
                )));
            }
        }
        Ok(())
    }

    /// Resolve the effective [`Ellipsoid`] according to PROJ parameter precedence:
    /// `+R`, else (`+a` -> `+ellps` -> `+datum` -> `WGS84`) paired with `+b`/`+rf`/`+f`/`+es`/`+e`
    /// (or `sphere(+a)` when `+a` stands alone without flattening, `+ellps`, or `+datum`).
    pub fn resolve_ellipsoid(&self) -> Result<Ellipsoid, ProjError> {
        let base = if let Some(r) = self.r_sphere {
            Ellipsoid::sphere(r)?
        } else {
            let named_ell = if let Some(ref ellps_name) = self.ellps {
                Some(Ellipsoid::from_name(ellps_name)?)
            } else if let Some(ref datum_name) = self.datum {
                let (ellps_name, _) = datum_defaults(datum_name).ok_or_else(|| {
                    ProjError::UnsupportedMethod(format!("unknown +datum={datum_name}"))
                })?;
                Some(Ellipsoid::from_name(ellps_name)?)
            } else {
                None
            };
            let a = self
                .a
                .or_else(|| named_ell.as_ref().map(Ellipsoid::a))
                .unwrap_or_else(|| Ellipsoid::wgs84().a());
            if let Some(b) = self.b {
                Ellipsoid::from_a_b(a, b)?
            } else if let Some(rf) = self.rf {
                Ellipsoid::from_a_rf(a, rf)?
            } else if let Some(f) = self.f {
                Ellipsoid::from_a_f(a, f)?
            } else if let Some(es) = self.es {
                Ellipsoid::from_a_es(a, es)?
            } else if let Some(e) = self.e {
                Ellipsoid::from_a_e(a, e)?
            } else if let Some(a_explicit) = self.a {
                match named_ell {
                    Some(e_ref) => ellipsoid_with_a(a_explicit, e_ref)?,
                    None => Ellipsoid::sphere(a_explicit)?,
                }
            } else {
                named_ell.unwrap_or_else(Ellipsoid::wgs84)
            }
        };

        if self.r_a {
            Ellipsoid::sphere(base.authalic_radius())
        } else {
            Ok(base)
        }
    }

    /// Whether this PROJ.4 definition specifies an explicit datum/Helmert shift
    /// (matching PROJ's `has_datum` rule: `+towgs84`, grid, or un-overridden `+datum`,
    /// excluding `+nadgrids=@null` and `+proj=webmerc`).
    #[must_use]
    pub fn has_datum_shift(&self, ellipsoid: &Ellipsoid) -> bool {
        if self.proj.as_deref() == Some("webmerc") || self.nadgrids.as_deref() == Some("@null") {
            return false;
        }
        if self.towgs84.is_some() || self.nadgrids.is_some() {
            return true;
        }
        let Some(ref datum_name) = self.datum else {
            return false;
        };
        datum_defaults(datum_name)
            .and_then(|(ell_name, _)| Ellipsoid::from_name(ell_name).ok())
            .is_none_or(|datum_ell| *ellipsoid == datum_ell)
    }

    /// Resolve the [`HelmertParams`] (`+towgs84=` overriding `+datum=`).
    pub fn resolve_helmert(&self) -> Result<HelmertParams, ProjError> {
        if let Some(ref vals) = self.towgs84 {
            return HelmertParams::from_towgs84(vals);
        }
        if let Some(ref datum_name) = self.datum {
            let (_, defaults) = datum_defaults(datum_name).ok_or_else(|| {
                ProjError::UnsupportedMethod(format!("unknown +datum={datum_name}"))
            })?;
            return HelmertParams::from_towgs84(defaults);
        }
        Ok(HelmertParams::Identity)
    }

    /// Resolve the [`PrimeMeridian`] (`+pm=`).
    pub fn resolve_pm(&self) -> Result<PrimeMeridian, ProjError> {
        match self.pm {
            None => Ok(PrimeMeridian::greenwich()),
            Some(ref s) => PrimeMeridian::from_name(s)
                .or_else(|_| parse_dms_deg(s).and_then(PrimeMeridian::from_deg)),
        }
    }

    /// Resolve the horizontal [`LinearUnit`] (`+units=` overriding `+to_meter=`).
    pub fn resolve_linear_unit(&self) -> Result<LinearUnit, ProjError> {
        if let Some(ref name) = self.units {
            return LinearUnit::from_name(name);
        }
        if let Some(tm) = self.to_meter {
            return LinearUnit::from_to_meter(tm);
        }
        Ok(LinearUnit::meter())
    }

    /// Resolve the vertical [`LinearUnit`] (`+vunits=` overriding `+vto_meter=`).
    pub fn resolve_vertical_unit(&self) -> Result<LinearUnit, ProjError> {
        if let Some(ref name) = self.vunits {
            return LinearUnit::from_name(name);
        }
        if let Some(vtm) = self.vto_meter {
            return LinearUnit::from_to_meter(vtm);
        }
        Ok(LinearUnit::meter())
    }

    /// Resolve the [`AxisOrder`] (`+axis=`, defaulting to `enu`).
    pub fn resolve_axis_order(&self) -> Result<AxisOrder, ProjError> {
        match self.axis {
            None => Ok(AxisOrder::enu()),
            Some(ref spec) => AxisOrder::from_proj4(spec),
        }
    }

    /// Build the concrete [`ProjectionSpec`] if `+proj=` names a cartographic projection
    /// (`Err` for `longlat`/`geocent` or unsupported projection names).
    pub fn to_projection(&self) -> Result<ProjectionSpec, ProjError> {
        let proj = self
            .proj
            .as_deref()
            .ok_or_else(|| ProjError::InvalidParameter("missing +proj parameter".to_owned()))?;
        let ell = self.resolve_ellipsoid()?;
        let lat_0 = self.lat_0.unwrap_or(0.0) * DEG_TO_RAD;
        let lon_0 = self.lon_0.unwrap_or(0.0) * DEG_TO_RAD;
        let k_0 = self.k_0.unwrap_or(1.0);
        let x_0 = self.x_0.unwrap_or(0.0);
        let y_0 = self.y_0.unwrap_or(0.0);

        match proj {
            "tmerc" | "etmerc" => {
                if self.axis.as_deref() == Some("wsu") {
                    Ok(ProjectionSpec::TransverseMercatorSouthOrientated(
                        TransverseMercatorSouthOrientated::new(ell, lon_0, lat_0, k_0, x_0, y_0)?,
                    ))
                } else {
                    Ok(ProjectionSpec::TransverseMercator(TransverseMercator::new(
                        ell, lon_0, lat_0, k_0, x_0, y_0,
                    )?))
                }
            }
            "utm" => {
                let zone = self.zone.ok_or_else(|| {
                    ProjError::InvalidParameter("UTM projection requires +zone=1..=60".to_owned())
                })?;
                Ok(ProjectionSpec::Utm(Utm::new(ell, zone, !self.south)?))
            }
            "merc" => {
                if let Some(lat_ts) = self.lat_ts {
                    Ok(ProjectionSpec::Mercator(Mercator::new_2sp(
                        ell,
                        lon_0,
                        lat_ts * DEG_TO_RAD,
                        x_0,
                        y_0,
                    )?))
                } else {
                    Ok(ProjectionSpec::Mercator(Mercator::new_1sp(
                        ell, lon_0, k_0, x_0, y_0,
                    )?))
                }
            }
            "webmerc" => Ok(ProjectionSpec::WebMercator(WebMercator::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "omerc" => {
                if let (Some(lat_1), Some(lon_1), Some(lat_2), Some(lon_2)) =
                    (self.lat_1, self.lon_1, self.lat_2, self.lon_2)
                {
                    Ok(ProjectionSpec::ObliqueMercator(
                        ObliqueMercator::new_two_point(
                            ell,
                            lat_0,
                            lat_1 * DEG_TO_RAD,
                            lon_1 * DEG_TO_RAD,
                            lat_2 * DEG_TO_RAD,
                            lon_2 * DEG_TO_RAD,
                            k_0,
                            x_0,
                            y_0,
                            self.no_uoff,
                            self.no_rot,
                        )?,
                    ))
                } else {
                    let lonc = self.lonc.or(self.lon_0).unwrap_or(0.0) * DEG_TO_RAD;
                    let alpha = self.alpha.ok_or_else(|| {
                        ProjError::InvalidParameter(
                            "omerc requires +alpha or two-point +lat_1/+lon_1/+lat_2/+lon_2"
                                .to_owned(),
                        )
                    })? * DEG_TO_RAD;
                    let gamma = self.gamma.map(|g| g * DEG_TO_RAD);
                    Ok(ProjectionSpec::ObliqueMercator(
                        ObliqueMercator::new_azimuth(
                            ell,
                            lonc,
                            lat_0,
                            alpha,
                            gamma,
                            k_0,
                            x_0,
                            y_0,
                            self.no_uoff,
                            self.no_rot,
                        )?,
                    ))
                }
            }
            "labrd" => {
                let azi = self.azi.or(self.alpha).unwrap_or(0.0) * DEG_TO_RAD;
                Ok(ProjectionSpec::Laborde(Laborde::new(
                    ell, lon_0, lat_0, azi, k_0, x_0, y_0,
                )?))
            }
            "somerc" => Ok(ProjectionSpec::SwissObliqueCylindrical(
                SwissObliqueCylindrical::new(ell, lon_0, lat_0, k_0, x_0, y_0)?,
            )),
            "alsk" => Ok(ProjectionSpec::AlaskaConformal(AlaskaConformal::new(
                ell, x_0, y_0,
            )?)),
            "lcc" => match (self.lat_1, self.lat_2) {
                (Some(l1), Some(l2))
                    if (l1 - l2).abs() > 1.0e-12 || (k_0 - 1.0).abs() <= 1.0e-12 =>
                {
                    let lcc = if self.lcc_belgium {
                        LambertConformalConic::new_belgium(
                            ell,
                            lon_0,
                            lat_0,
                            l1 * DEG_TO_RAD,
                            l2 * DEG_TO_RAD,
                            x_0,
                            y_0,
                        )?
                    } else {
                        LambertConformalConic::new_2sp(
                            ell,
                            lon_0,
                            lat_0,
                            l1 * DEG_TO_RAD,
                            l2 * DEG_TO_RAD,
                            x_0,
                            y_0,
                        )?
                    };
                    Ok(ProjectionSpec::LambertConformalConic(lcc))
                }
                (Some(l1), Some(_) | None) | (None, Some(l1)) => {
                    Ok(ProjectionSpec::LambertConformalConic(
                        LambertConformalConic::new_1sp_variant_b(
                            ell,
                            l1 * DEG_TO_RAD,
                            k_0,
                            lon_0,
                            lat_0,
                            x_0,
                            y_0,
                        )?,
                    ))
                }
                (None, None) => Ok(ProjectionSpec::LambertConformalConic(
                    LambertConformalConic::new_1sp(ell, lon_0, lat_0, k_0, x_0, y_0)?,
                )),
            },
            "laea" => Ok(ProjectionSpec::LambertAzimuthalEqualArea(
                LambertAzimuthalEqualArea::new(ell, lon_0, lat_0, x_0, y_0)?,
            )),
            "aea" => {
                let l1 = self.lat_1.unwrap_or(29.5) * DEG_TO_RAD;
                let l2 = self.lat_2.unwrap_or(45.5) * DEG_TO_RAD;
                Ok(ProjectionSpec::AlbersEqualArea(AlbersEqualArea::new(
                    ell, lon_0, lat_0, l1, l2, x_0, y_0,
                )?))
            }
            "cea" => {
                let lat_ts = self.lat_ts.unwrap_or(0.0) * DEG_TO_RAD;
                Ok(ProjectionSpec::CylindricalEqualArea(
                    CylindricalEqualArea::new(ell, lon_0, lat_ts, x_0, y_0)?,
                ))
            }
            "stere" => {
                if (lat_0.abs() - core::f64::consts::FRAC_PI_2).abs() < 1.0e-10 {
                    if let Some(lat_ts) = self.lat_ts {
                        Ok(ProjectionSpec::PolarStereographic(
                            PolarStereographic::new_variant_b(
                                ell,
                                lon_0,
                                lat_ts * DEG_TO_RAD,
                                x_0,
                                y_0,
                            )?,
                        ))
                    } else {
                        Ok(ProjectionSpec::PolarStereographic(
                            PolarStereographic::new_variant_a(
                                ell,
                                lon_0,
                                lat_0 > 0.0,
                                k_0,
                                x_0,
                                y_0,
                            )?,
                        ))
                    }
                } else {
                    Ok(ProjectionSpec::Stereographic(Stereographic::new(
                        ell, lon_0, lat_0, k_0, x_0, y_0,
                    )?))
                }
            }
            "sterea" => Ok(ProjectionSpec::ObliqueStereographic(
                ObliqueStereographic::new(ell, lon_0, lat_0, k_0, x_0, y_0)?,
            )),
            "eqc" => {
                let lat_ts = self.lat_ts.unwrap_or(0.0) * DEG_TO_RAD;
                Ok(ProjectionSpec::Equirectangular(Equirectangular::new(
                    ell, lon_0, lat_0, lat_ts, x_0, y_0,
                )?))
            }
            "cass" => Ok(ProjectionSpec::CassiniSoldner(CassiniSoldner::new(
                ell, lon_0, lat_0, x_0, y_0,
            )?)),
            "poly" => Ok(ProjectionSpec::Polyconic(Polyconic::new(
                ell, lon_0, lat_0, x_0, y_0,
            )?)),
            "eqdc" => {
                let l1 = self.lat_1.ok_or_else(|| {
                    ProjError::InvalidParameter("eqdc requires +lat_1".to_owned())
                })? * DEG_TO_RAD;
                let l2 = self.lat_2.unwrap_or(self.lat_1.unwrap_or(0.0)) * DEG_TO_RAD;
                Ok(ProjectionSpec::EquidistantConic(EquidistantConic::new(
                    ell, lon_0, lat_0, l1, l2, x_0, y_0,
                )?))
            }
            "mill" => Ok(ProjectionSpec::Miller(Miller::new(ell, lon_0, x_0, y_0)?)),
            "aeqd" => Ok(ProjectionSpec::AzimuthalEquidistant(
                AzimuthalEquidistant::new(ell, lon_0, lat_0, x_0, y_0)?,
            )),
            "ortho" => Ok(ProjectionSpec::Orthographic(Orthographic::new(
                ell, lon_0, lat_0, x_0, y_0,
            )?)),
            "gnom" => Ok(ProjectionSpec::Gnomonic(Gnomonic::new(
                ell, lon_0, lat_0, x_0, y_0,
            )?)),
            "sinu" => Ok(ProjectionSpec::Sinusoidal(Sinusoidal::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "robin" => Ok(ProjectionSpec::Robinson(Robinson::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "moll" => Ok(ProjectionSpec::Mollweide(Mollweide::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "eck4" => Ok(ProjectionSpec::EckertIV(EckertIV::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "eck6" => Ok(ProjectionSpec::EckertVI(EckertVI::new(
                ell, lon_0, x_0, y_0,
            )?)),
            "nzmg" => {
                let lon_nz = self.lon_0.unwrap_or(173.0) * DEG_TO_RAD;
                let lat_nz = self.lat_0.unwrap_or(-41.0) * DEG_TO_RAD;
                Ok(ProjectionSpec::NewZealandMapGrid(NewZealandMapGrid::new(
                    ell, lon_nz, lat_nz, x_0, y_0,
                )?))
            }
            "vandg" => Ok(ProjectionSpec::VanDerGrinten(VanDerGrinten::new(
                ell, lon_0, x_0, y_0,
            )?)),
            other => Err(ProjError::UnsupportedMethod(format!(
                "unsupported +proj={other}"
            ))),
        }
    }

    /// Format this definition back into a canonical PROJ.4 string.
    #[must_use]
    pub fn format(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref p) = self.proj {
            parts.push(format!("+proj={p}"));
        }
        if let Some(z) = self.zone {
            parts.push(format!("+zone={z}"));
        }
        if self.south {
            parts.push("+south".to_owned());
        }
        if let Some(v) = self.lat_0 {
            parts.push(format!("+lat_0={}", format_num(v)));
        }
        if let Some(v) = self.lat_1 {
            parts.push(format!("+lat_1={}", format_num(v)));
        }
        if let Some(v) = self.lat_2 {
            parts.push(format!("+lat_2={}", format_num(v)));
        }
        if let Some(v) = self.lat_ts {
            parts.push(format!("+lat_ts={}", format_num(v)));
        }
        if let Some(v) = self.lon_0 {
            let lon_out = if self.lcc_belgium {
                if let Ok(ProjectionSpec::LambertConformalConic(lcc)) = self.to_projection() {
                    v + (29.2985 * ARCSEC_TO_RAD * RAD_TO_DEG) / lcc.cone_constant()
                } else {
                    v
                }
            } else {
                v
            };
            parts.push(format!("+lon_0={}", format_num(lon_out)));
        }
        if let Some(v) = self.lonc {
            parts.push(format!("+lonc={}", format_num(v)));
        }
        if let Some(v) = self.lon_1 {
            parts.push(format!("+lon_1={}", format_num(v)));
        }
        if let Some(v) = self.lon_2 {
            parts.push(format!("+lon_2={}", format_num(v)));
        }
        if let Some(v) = self.alpha {
            parts.push(format!("+alpha={}", format_num(v)));
        }
        if let Some(v) = self.gamma {
            parts.push(format!("+gamma={}", format_num(v)));
        }
        if let Some(v) = self.azi {
            parts.push(format!("+azi={}", format_num(v)));
        }
        if let Some(v) = self.k_0 {
            parts.push(format!("+k_0={}", format_num(v)));
        }
        if let Some(v) = self.x_0 {
            parts.push(format!("+x_0={}", format_num(v)));
        }
        if let Some(v) = self.y_0 {
            parts.push(format!("+y_0={}", format_num(v)));
        }
        if self.no_uoff {
            parts.push("+no_uoff".to_owned());
        }
        if self.no_rot {
            parts.push("+no_rot".to_owned());
        }
        if let Some(ref d) = self.datum {
            parts.push(format!("+datum={d}"));
        }
        if let Some(ref e) = self.ellps {
            parts.push(format!("+ellps={e}"));
        }
        if let Some(v) = self.a {
            parts.push(format!("+a={}", format_num(v)));
        }
        if let Some(v) = self.b {
            parts.push(format!("+b={}", format_num(v)));
        }
        if let Some(v) = self.rf {
            parts.push(format!("+rf={}", format_num(v)));
        }
        if let Some(v) = self.f {
            parts.push(format!("+f={}", format_num(v)));
        }
        if let Some(v) = self.es {
            parts.push(format!("+es={}", format_num(v)));
        }
        if let Some(v) = self.e {
            parts.push(format!("+e={}", format_num(v)));
        }
        if let Some(v) = self.r_sphere {
            parts.push(format!("+R={}", format_num(v)));
        }
        if self.r_a {
            parts.push("+R_A".to_owned());
        }
        if let Some(ref pm) = self.pm {
            parts.push(format!("+pm={pm}"));
        }
        if let Some(ref tw) = self.towgs84 {
            let joined: Vec<String> = tw.iter().map(|&v| format_num(v)).collect();
            parts.push(format!("+towgs84={}", joined.join(",")));
        }
        if let Some(ref ng) = self.nadgrids {
            parts.push(format!("+nadgrids={ng}"));
        }
        if let Some(ref u) = self.units {
            parts.push(format!("+units={u}"));
        }
        if let Some(tm) = self.to_meter {
            parts.push(format!("+to_meter={}", format_num(tm)));
        }
        if let Some(ref vu) = self.vunits {
            parts.push(format!("+vunits={vu}"));
        }
        if let Some(vtm) = self.vto_meter {
            parts.push(format!("+vto_meter={}", format_num(vtm)));
        }
        if let Some(ref ax) = self.axis {
            parts.push(format!("+axis={ax}"));
        }
        if self.over {
            parts.push("+over".to_owned());
        }
        if self.geoc {
            parts.push("+geoc".to_owned());
        }
        if self.wktext {
            parts.push("+wktext".to_owned());
        }
        if self.no_defs {
            parts.push("+no_defs".to_owned());
        }
        if self.is_crs {
            parts.push("+type=crs".to_owned());
        }
        parts.join(" ")
    }

    /// Construct a [`Proj4Def`] from a [`ProjectionSpec`].
    #[must_use]
    pub fn from_projection_spec(spec: &ProjectionSpec) -> Self {
        let mut def = Self {
            no_defs: true,
            units: Some("m".to_owned()),
            ..Self::default()
        };
        let apply_ell = |d: &mut Self, ell: Ellipsoid| {
            if let Some(name) = ell.to_proj4_name() {
                d.ellps = Some(name.to_owned());
            } else {
                d.a = Some(ell.a());
                if ell.is_sphere() {
                    d.b = Some(ell.b());
                } else {
                    d.rf = Some(ell.rf());
                }
            }
        };
        match *spec {
            ProjectionSpec::TransverseMercator(p) => {
                def.proj = Some("tmerc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Utm(p) => {
                def.proj = Some("utm".to_owned());
                def.zone = Some(p.zone());
                def.south = !p.is_north();
                apply_ell(&mut def, p.transverse_mercator().ellipsoid());
            }
            ProjectionSpec::TransverseMercatorSouthOrientated(p) => {
                def.proj = Some("tmerc".to_owned());
                def.lat_0 = Some(p.inner().lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.inner().lon_0() * RAD_TO_DEG);
                def.k_0 = Some(p.inner().k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                def.axis = Some("wsu".to_owned());
                apply_ell(&mut def, p.inner().ellipsoid());
            }
            ProjectionSpec::AlaskaConformal(p) => {
                def.proj = Some("alsk".to_owned());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Mercator(p) => {
                def.proj = Some("merc".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                if let Some(ts) = p.lat_ts() {
                    def.lat_ts = Some(ts * RAD_TO_DEG);
                } else {
                    def.k_0 = Some(p.k_0());
                }
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::WebMercator(p) => {
                def.proj = Some("webmerc".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::ObliqueMercator(p) => {
                def.proj = Some("omerc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lonc = Some(p.lonc() * RAD_TO_DEG);
                def.alpha = Some(p.alpha() * RAD_TO_DEG);
                def.gamma = Some(p.gamma() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                def.no_uoff = p.no_uoff();
                def.no_rot = p.no_rot();
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Laborde(p) => {
                def.proj = Some("labrd".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.azi = Some(p.azimuth() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::SwissObliqueCylindrical(p) => {
                def.proj = Some("somerc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::LambertConformalConic(p) => {
                def.proj = Some("lcc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                if (p.lat_1() - p.lat_2()).abs() > 1.0e-12 {
                    def.lat_1 = Some(p.lat_1() * RAD_TO_DEG);
                    def.lat_2 = Some(p.lat_2() * RAD_TO_DEG);
                    def.lcc_belgium = p.is_belgium();
                } else {
                    if (p.lat_1() - p.lat_0()).abs() > 1.0e-12 {
                        def.lat_1 = Some(p.lat_1() * RAD_TO_DEG);
                    }
                    def.k_0 = Some(p.k_0());
                }
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::LambertAzimuthalEqualArea(p) => {
                def.proj = Some("laea".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::AlbersEqualArea(p) => {
                def.proj = Some("aea".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.lat_1 = Some(p.lat_1() * RAD_TO_DEG);
                def.lat_2 = Some(p.lat_2() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::CylindricalEqualArea(p) => {
                def.proj = Some("cea".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.lat_ts = Some(p.lat_ts() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Stereographic(p) => {
                def.proj = Some("stere".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::PolarStereographic(p) => {
                def.proj = Some("stere".to_owned());
                def.lat_0 = Some(if p.is_north() { 90.0 } else { -90.0 });
                if let Some(ts) = p.lat_ts() {
                    def.lat_ts = Some(ts * RAD_TO_DEG);
                } else {
                    def.k_0 = Some(p.inner().k_0());
                }
                def.lon_0 = Some(p.inner().lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.inner().x_0());
                def.y_0 = Some(p.inner().y_0());
                apply_ell(&mut def, p.inner().ellipsoid());
            }
            ProjectionSpec::ObliqueStereographic(p) => {
                def.proj = Some("sterea".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.k_0 = Some(p.k_0());
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Equirectangular(p) => {
                def.proj = Some("eqc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lat_ts = Some(p.lat_ts() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::CassiniSoldner(p) => {
                def.proj = Some("cass".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Polyconic(p) => {
                def.proj = Some("poly".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::EquidistantConic(p) => {
                def.proj = Some("eqdc".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.lat_1 = Some(p.lat_1() * RAD_TO_DEG);
                def.lat_2 = Some(p.lat_2() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Miller(p) => {
                def.proj = Some("mill".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::AzimuthalEquidistant(p) => {
                def.proj = Some("aeqd".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Orthographic(p) => {
                def.proj = Some("ortho".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Gnomonic(p) => {
                def.proj = Some("gnom".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Sinusoidal(p) => {
                def.proj = Some("sinu".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Robinson(p) => {
                def.proj = Some("robin".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::Mollweide(p) => {
                def.proj = Some("moll".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::EckertIV(p) => {
                def.proj = Some("eck4".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::EckertVI(p) => {
                def.proj = Some("eck6".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::NewZealandMapGrid(p) => {
                def.proj = Some("nzmg".to_owned());
                def.lat_0 = Some(p.lat_0() * RAD_TO_DEG);
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
            ProjectionSpec::VanDerGrinten(p) => {
                def.proj = Some("vandg".to_owned());
                def.lon_0 = Some(p.lon_0() * RAD_TO_DEG);
                def.x_0 = Some(p.x_0());
                def.y_0 = Some(p.y_0());
                apply_ell(&mut def, p.ellipsoid());
            }
        }
        def
    }
}

impl fmt::Display for Proj4Def {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format())
    }
}

#[derive(Debug, Clone)]
enum CompiledKind {
    Geographic,
    Geocentric,
    Projected(Box<ProjectionSpec>),
}

/// Ready-to-run coordinate transformation compiled from a [`Proj4Def`],
/// applying Prime Meridian, Helmert datum shift, linear/angular units, and axis order.
#[derive(Debug, Clone)]
pub struct Proj4Crs {
    kind: CompiledKind,
    ellipsoid: Ellipsoid,
    helmert: HelmertParams,
    pm: PrimeMeridian,
    linear_unit: LinearUnit,
    vertical_unit: LinearUnit,
    axis_order: AxisOrder,
    angular_unit: AngularUnit,
    no_datum_shift: bool,
}

impl Proj4Crs {
    /// Compile a [`Proj4Def`] into an executable CRS model.
    pub fn from_def(def: &Proj4Def) -> Result<Self, ProjError> {
        let proj = def.proj.as_deref().ok_or_else(|| {
            ProjError::InvalidParameter("missing +proj in PROJ.4 definition".to_owned())
        })?;
        let ellipsoid = def.resolve_ellipsoid()?;
        let mut helmert = def.resolve_helmert()?;
        let pm = def.resolve_pm()?;
        let linear_unit = def.resolve_linear_unit()?;
        let vertical_unit = def.resolve_vertical_unit()?;
        let mut axis_order = def.resolve_axis_order()?;
        let no_datum_shift = !def.has_datum_shift(&ellipsoid);
        if no_datum_shift {
            helmert = HelmertParams::Identity;
        }
        let kind = match proj {
            "longlat" | "latlon" => CompiledKind::Geographic,
            "geocent" | "cart" => CompiledKind::Geocentric,
            _ => {
                let spec = def.to_projection()?;
                if matches!(spec, ProjectionSpec::TransverseMercatorSouthOrientated(_))
                    && axis_order == AxisOrder::wsu()
                {
                    // `TransverseMercatorSouthOrientated` emits West/South coordinates directly.
                    axis_order = AxisOrder::enu();
                }
                CompiledKind::Projected(Box::new(spec))
            }
        };
        Ok(Self {
            kind,
            ellipsoid,
            helmert,
            pm,
            linear_unit,
            vertical_unit,
            axis_order,
            angular_unit: AngularUnit::degree(),
            no_datum_shift,
        })
    }

    /// Parse a PROJ.4 string directly into a [`Proj4Crs`].
    pub fn parse(proj4: &str) -> Result<Self, ProjError> {
        Self::from_def(&Proj4Def::parse(proj4)?)
    }

    /// Convert a coordinate in this CRS to WGS84 Greenwich `(lon_deg, lat_deg, h_m)`.
    pub fn to_wgs84_lonlat(&self, x: f64, y: f64, z: f64) -> Result<(f64, f64, f64), ProjError> {
        check_finite_3d(x, y, z)?;
        let z_m = self.vertical_unit.to_meters(z);
        let wgs84 = Ellipsoid::wgs84();
        let (gx, gy, gz) = match &self.kind {
            CompiledKind::Geographic => {
                let (lon_u, lat_u, z_ext) = self.axis_order.to_internal_3d(x, y, z);
                let lon_local = self.angular_unit.to_rad(lon_u);
                let lat_rad = validate_lat_rad(self.angular_unit.to_rad(lat_u))?;
                let lon_greenwich = self.pm.to_greenwich_rad(lon_local);
                let h_m = self.vertical_unit.to_meters(z_ext);
                if (self.ellipsoid == wgs84 || self.no_datum_shift) && self.helmert.is_identity() {
                    let out = (lon_greenwich * RAD_TO_DEG, lat_rad * RAD_TO_DEG, h_m);
                    check_finite_3d(out.0, out.1, out.2)?;
                    return Ok(out);
                }
                geodetic_to_geocentric(&self.ellipsoid, lon_greenwich, lat_rad, h_m)?
            }
            CompiledKind::Geocentric => {
                let xm = self.linear_unit.to_meters(x);
                let ym = self.linear_unit.to_meters(y);
                let zm = self.linear_unit.to_meters(z);
                if (self.ellipsoid == wgs84 || self.no_datum_shift) && self.helmert.is_identity() {
                    let (lon_rad, lat_rad, h_out) =
                        geocentric_to_geodetic(&self.ellipsoid, xm, ym, zm)?;
                    let out = (lon_rad * RAD_TO_DEG, lat_rad * RAD_TO_DEG, h_out);
                    check_finite_3d(out.0, out.1, out.2)?;
                    return Ok(out);
                }
                (xm, ym, zm)
            }
            CompiledKind::Projected(proj) => {
                let (e_u, n_u) = self.axis_order.to_internal_2d(x, y)?;
                let e_m = self.linear_unit.to_meters(e_u);
                let n_m = self.linear_unit.to_meters(n_u);
                let (lon_local, lat_rad) = proj.inverse(e_m, n_m)?;
                let lon_greenwich = self.pm.to_greenwich_rad(lon_local);
                if (self.ellipsoid == wgs84 || self.no_datum_shift) && self.helmert.is_identity() {
                    let out = (lon_greenwich * RAD_TO_DEG, lat_rad * RAD_TO_DEG, z_m);
                    check_finite_3d(out.0, out.1, out.2)?;
                    return Ok(out);
                }
                geodetic_to_geocentric(&self.ellipsoid, lon_greenwich, lat_rad, z_m)?
            }
        };
        let (wx, wy, wz) = self.helmert.forward(gx, gy, gz)?;
        let (lon_rad, lat_rad, h_out) = geocentric_to_geodetic(&wgs84, wx, wy, wz)?;
        let out = (lon_rad * RAD_TO_DEG, lat_rad * RAD_TO_DEG, h_out);
        check_finite_3d(out.0, out.1, out.2)?;
        Ok(out)
    }

    /// Convert WGS84 Greenwich `(lon_deg, lat_deg, h_m)` into this CRS's coordinates.
    pub fn from_wgs84_lonlat(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        h_m: f64,
    ) -> Result<(f64, f64, f64), ProjError> {
        check_finite_3d(lon_deg, lat_deg, h_m)?;
        let wgs84 = Ellipsoid::wgs84();
        let lon_rad = wrap_lon_rad(lon_deg * DEG_TO_RAD);
        let lat_rad = validate_lat_rad(lat_deg * DEG_TO_RAD)?;
        let (wx, wy, wz) = geodetic_to_geocentric(&wgs84, lon_rad, lat_rad, h_m)?;
        let (lx, ly, lz) = self.helmert.inverse(wx, wy, wz)?;
        let identity_wgs =
            (self.ellipsoid == wgs84 || self.no_datum_shift) && self.helmert.is_identity();
        let out = match &self.kind {
            CompiledKind::Geographic => {
                let (lon_g, lat_l, h_l) = if identity_wgs {
                    (lon_rad, lat_rad, h_m)
                } else {
                    geocentric_to_geodetic(&self.ellipsoid, lx, ly, lz)?
                };
                let lon_local = self.pm.from_greenwich_rad(lon_g);
                let lon_u = self.angular_unit.from_rad(lon_local);
                let lat_u = self.angular_unit.from_rad(lat_l);
                let z_u = self.vertical_unit.from_meters(h_l);
                self.axis_order.from_internal_3d(lon_u, lat_u, z_u)
            }
            CompiledKind::Geocentric => {
                let (gx, gy, gz) = if identity_wgs {
                    geodetic_to_geocentric(&self.ellipsoid, lon_rad, lat_rad, h_m)?
                } else {
                    (lx, ly, lz)
                };
                (
                    self.linear_unit.from_meters(gx),
                    self.linear_unit.from_meters(gy),
                    self.linear_unit.from_meters(gz),
                )
            }
            CompiledKind::Projected(proj) => {
                let (lon_g, lat_l, h_l) = if identity_wgs {
                    (lon_rad, lat_rad, h_m)
                } else {
                    geocentric_to_geodetic(&self.ellipsoid, lx, ly, lz)?
                };
                let lon_local = self.pm.from_greenwich_rad(lon_g);
                let (e_m, n_m) = proj.forward(lon_local, lat_l)?;
                let e_u = self.linear_unit.from_meters(e_m);
                let n_u = self.linear_unit.from_meters(n_m);
                let (ox, oy) = self.axis_order.from_internal_2d(e_u, n_u)?;
                (ox, oy, self.vertical_unit.from_meters(h_l))
            }
        };
        check_finite_3d(out.0, out.1, out.2)?;
        Ok(out)
    }
}

/// Convert projected `(x, y)` coordinates in a PROJ.4 CRS into decimal degrees `(lon, lat)`
/// on the same datum (matching `GTIFProj4ToLatLong` semantics).
pub fn proj4_to_lonlat(proj4: &str, coords: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, ProjError> {
    let def = Proj4Def::parse(proj4)?;
    let crs = Proj4Crs::from_def(&def)?;
    let mut out = Vec::with_capacity(coords.len());
    for &(x, y) in coords {
        check_finite_2d(x, y)?;
        match &crs.kind {
            CompiledKind::Geographic => {
                let (lon_u, lat_u) = crs.axis_order.to_internal_2d(x, y)?;
                let lon_g = crs.pm.to_greenwich_rad(crs.angular_unit.to_rad(lon_u));
                let lat_r = validate_lat_rad(crs.angular_unit.to_rad(lat_u))?;
                out.push((lon_g * RAD_TO_DEG, lat_r * RAD_TO_DEG));
            }
            CompiledKind::Projected(proj) => {
                let (e_u, n_u) = crs.axis_order.to_internal_2d(x, y)?;
                let (lon_l, lat_r) = proj.inverse(
                    crs.linear_unit.to_meters(e_u),
                    crs.linear_unit.to_meters(n_u),
                )?;
                let lon_g = crs.pm.to_greenwich_rad(lon_l);
                out.push((lon_g * RAD_TO_DEG, lat_r * RAD_TO_DEG));
            }
            CompiledKind::Geocentric => {
                return Err(ProjError::InvalidParameter(
                    "proj4_to_lonlat requires a 2D geographic or projected CRS".to_owned(),
                ));
            }
        }
    }
    Ok(out)
}

/// Convert decimal degrees `(lon, lat)` on the CRS's datum into projected `(x, y)` coordinates
/// (matching `GTIFProj4FromLatLong` semantics).
pub fn lonlat_to_proj4(proj4: &str, coords: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, ProjError> {
    let def = Proj4Def::parse(proj4)?;
    let crs = Proj4Crs::from_def(&def)?;
    let mut out = Vec::with_capacity(coords.len());
    for &(lon_deg, lat_deg) in coords {
        check_finite_2d(lon_deg, lat_deg)?;
        let lon_rad = crs.pm.from_greenwich_rad(lon_deg * DEG_TO_RAD);
        let lat_rad = validate_lat_rad(lat_deg * DEG_TO_RAD)?;
        match &crs.kind {
            CompiledKind::Geographic => {
                let (ox, oy) = crs
                    .axis_order
                    .from_internal_2d(lon_rad * RAD_TO_DEG, lat_rad * RAD_TO_DEG)?;
                out.push((ox, oy));
            }
            CompiledKind::Projected(proj) => {
                let (e_m, n_m) = proj.forward(lon_rad, lat_rad)?;
                let (ox, oy) = crs.axis_order.from_internal_2d(
                    crs.linear_unit.from_meters(e_m),
                    crs.linear_unit.from_meters(n_m),
                )?;
                out.push((ox, oy));
            }
            CompiledKind::Geocentric => {
                return Err(ProjError::InvalidParameter(
                    "lonlat_to_proj4 requires a 2D geographic or projected CRS".to_owned(),
                ));
            }
        }
    }
    Ok(out)
}

/// Transform 3D coordinates between any two PROJ.4 CRS definitions, including
/// Helmert datum shifts, prime meridians, unit conversions, and axis orders.
pub fn proj4_transform(
    src_proj4: &str,
    dst_proj4: &str,
    coords: &[(f64, f64, f64)],
) -> Result<Vec<(f64, f64, f64)>, ProjError> {
    let src = Proj4Crs::parse(src_proj4)?;
    let dst = Proj4Crs::parse(dst_proj4)?;
    let same_datum = src.no_datum_shift
        || dst.no_datum_shift
        || (src.ellipsoid == dst.ellipsoid && src.helmert == dst.helmert);
    let mut out = Vec::with_capacity(coords.len());
    for &(x, y, z) in coords {
        check_finite_3d(x, y, z)?;
        if same_datum {
            // Skip unnecessary geocentric round-trip when datum and ellipsoid match.
            let (lon_deg, lat_deg, h_m) = match &src.kind {
                CompiledKind::Geographic => {
                    let (lu, phiu, zu) = src.axis_order.to_internal_3d(x, y, z);
                    let lon_g = src.pm.to_greenwich_rad(src.angular_unit.to_rad(lu));
                    let lat_r = validate_lat_rad(src.angular_unit.to_rad(phiu))?;
                    (
                        lon_g * RAD_TO_DEG,
                        lat_r * RAD_TO_DEG,
                        src.vertical_unit.to_meters(zu),
                    )
                }
                CompiledKind::Projected(proj) => {
                    let (eu, nu) = src.axis_order.to_internal_2d(x, y)?;
                    let (lon_l, lat_r) =
                        proj.inverse(src.linear_unit.to_meters(eu), src.linear_unit.to_meters(nu))?;
                    let lon_g = src.pm.to_greenwich_rad(lon_l);
                    (
                        lon_g * RAD_TO_DEG,
                        lat_r * RAD_TO_DEG,
                        src.vertical_unit.to_meters(z),
                    )
                }
                CompiledKind::Geocentric => {
                    let (lon_w, lat_w, h_w) = src.to_wgs84_lonlat(x, y, z)?;
                    let (ox, oy, oz) = dst.from_wgs84_lonlat(lon_w, lat_w, h_w)?;
                    out.push((ox, oy, oz));
                    continue;
                }
            };
            match &dst.kind {
                CompiledKind::Geographic => {
                    let lon_l = dst.pm.from_greenwich_rad(lon_deg * DEG_TO_RAD);
                    let res = dst.axis_order.from_internal_3d(
                        dst.angular_unit.from_rad(lon_l),
                        dst.angular_unit.from_rad(lat_deg * DEG_TO_RAD),
                        dst.vertical_unit.from_meters(h_m),
                    );
                    out.push(res);
                }
                CompiledKind::Projected(proj) => {
                    let lon_l = dst.pm.from_greenwich_rad(lon_deg * DEG_TO_RAD);
                    let (em, nm) = proj.forward(lon_l, lat_deg * DEG_TO_RAD)?;
                    let (ox, oy) = dst.axis_order.from_internal_2d(
                        dst.linear_unit.from_meters(em),
                        dst.linear_unit.from_meters(nm),
                    )?;
                    out.push((ox, oy, dst.vertical_unit.from_meters(h_m)));
                }
                CompiledKind::Geocentric => {
                    let (gx, gy, gz) = geodetic_to_geocentric(
                        &dst.ellipsoid,
                        lon_deg * DEG_TO_RAD,
                        lat_deg * DEG_TO_RAD,
                        h_m,
                    )?;
                    out.push((
                        dst.linear_unit.from_meters(gx),
                        dst.linear_unit.from_meters(gy),
                        dst.linear_unit.from_meters(gz),
                    ));
                }
            }
            continue;
        }
        // Full 3D datum shift via geocentric hub (avoiding redundant WGS84 conversion if direct).
        let _ = datum_shift_geographic;
        let (lon_w, lat_w, h_w) = src.to_wgs84_lonlat(x, y, z)?;
        out.push(dst.from_wgs84_lonlat(lon_w, lat_w, h_w)?);
    }
    Ok(out)
}
