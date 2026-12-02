// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! WKT1 (OGC 01-009 / GDAL) and WKT2 (ISO 19162:2015 / 2019) AST parser,
//! formatter, and bidirectional `Proj4Def` parameter bridge (`S2-T04`).

use crate::helmert::HelmertParams;
use crate::proj4::Proj4Def;
use crate::{ARCSEC_TO_RAD, DEG_TO_RAD, Ellipsoid, ProjError};

const MAX_WKT_DEPTH: usize = 64;

fn rest_preview(s: &str) -> &str {
    s.char_indices().nth(40).map_or(s, |(idx, _)| &s[..idx])
}

/// Target WKT formatting dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WktDialect {
    /// Legacy OGC 01-009 / GDAL WKT1 (`GEOGCS` / `PROJCS`).
    Wkt1Gdal,
    /// ISO 19162:2015 WKT2 (`GEODCRS` / `PROJCRS`).
    Wkt2_2015,
    /// ISO 19162:2019 WKT2 (`GEOGCRS` / `PROJCRS`).
    Wkt2_2019,
}

/// An argument inside a WKT node `[...]`.
#[derive(Debug, Clone, PartialEq)]
pub enum WktArg {
    /// Quoted string literal.
    String(String),
    /// Numeric literal.
    Number(f64),
    /// Bare keyword/identifier (e.g. `east`, `north`, `up`, `ORDER`).
    Ident(String),
    /// Nested WKT node.
    Node(WktNode),
}

/// Generic WKT syntax tree node `KEYWORD[arg1, arg2, ...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WktNode {
    /// Uppercase or original node keyword.
    pub keyword: String,
    /// Positional arguments inside `[...]`.
    pub args: Vec<WktArg>,
}

impl WktNode {
    /// Create a new WKT node.
    #[must_use]
    pub fn new(keyword: impl Into<String>, args: Vec<WktArg>) -> Self {
        Self {
            keyword: keyword.into(),
            args,
        }
    }

    /// Parse a WKT string into a [`WktNode`] AST.
    pub fn parse(input: &str) -> Result<Self, ProjError> {
        let mut cursor = WktParser::new(input);
        let node = cursor.parse_node(0)?;
        cursor.skip_ws();
        if !cursor.is_eof() {
            return Err(ProjError::ParseError(format!(
                "trailing characters in WKT after root node: '{}'",
                rest_preview(cursor.rest())
            )));
        }
        Ok(node)
    }

    /// Format this node as single-line compact WKT.
    #[must_use]
    pub fn format(&self) -> String {
        self.format_impl(false, 0)
    }

    /// Format this node as indented multi-line WKT.
    #[must_use]
    pub fn format_pretty(&self) -> String {
        self.format_impl(true, 0)
    }

    fn format_impl(&self, pretty: bool, indent: usize) -> String {
        if indent >= MAX_WKT_DEPTH {
            return "...".to_owned();
        }
        let mut out = String::new();
        out.push_str(&self.keyword);
        out.push('[');
        for (idx, arg) in self.args.iter().enumerate() {
            if idx > 0 {
                out.push(',');
                if pretty && !matches!(arg, WktArg::Node(_)) {
                    out.push(' ');
                }
            }
            match arg {
                WktArg::String(s) => {
                    out.push('"');
                    for ch in s.chars() {
                        if ch == '"' {
                            out.push_str("\"\"");
                        } else {
                            out.push(ch);
                        }
                    }
                    out.push('"');
                }
                WktArg::Number(v) => out.push_str(&format_wkt_num(*v)),
                WktArg::Ident(id) => out.push_str(id),
                WktArg::Node(child) => {
                    if pretty {
                        out.push('\n');
                        for _ in 0..((indent + 1) * 4) {
                            out.push(' ');
                        }
                    }
                    out.push_str(&child.format_impl(pretty, indent + 1));
                }
            }
        }
        out.push(']');
        out
    }

    /// Find the first child node whose keyword matches `name` (case-insensitive).
    #[must_use]
    pub fn find_child(&self, name: &str) -> Option<&WktNode> {
        self.args.iter().find_map(|arg| match arg {
            WktArg::Node(n) if n.keyword.eq_ignore_ascii_case(name) => Some(n),
            _ => None,
        })
    }

    /// Return all child nodes matching `name` (case-insensitive).
    #[must_use]
    pub fn find_children<'a>(&'a self, name: &str) -> Vec<&'a WktNode> {
        self.args
            .iter()
            .filter_map(|arg| match arg {
                WktArg::Node(n) if n.keyword.eq_ignore_ascii_case(name) => Some(n),
                _ => None,
            })
            .collect()
    }

    /// Return the string argument at `index`, if present and a string.
    #[must_use]
    pub fn str_arg(&self, index: usize) -> Option<&str> {
        match self.args.get(index) {
            Some(WktArg::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return the numeric argument at `index`, if present and a number.
    #[must_use]
    pub fn num_arg(&self, index: usize) -> Option<f64> {
        match self.args.get(index) {
            Some(WktArg::Number(n)) => Some(*n),
            _ => None,
        }
    }
}

fn format_wkt_num(v: f64) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    format!("{v}")
}

struct WktParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> WktParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_node(&mut self, depth: usize) -> Result<WktNode, ProjError> {
        if depth >= MAX_WKT_DEPTH {
            return Err(ProjError::ParseError(
                "WKT nesting depth exceeded".to_owned(),
            ));
        }
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(ProjError::ParseError(format!(
                "expected WKT keyword at '{}'",
                rest_preview(self.rest())
            )));
        }
        let keyword = self.src[start..self.pos].to_owned();
        self.skip_ws();
        let close = match self.peek() {
            Some(b'[') => b']',
            Some(b'(') => b')',
            _ => {
                return Err(ProjError::ParseError(format!(
                    "expected '[' after keyword '{keyword}'"
                )));
            }
        };
        self.pos += 1;

        let mut args = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(close) {
                self.pos += 1;
                break;
            }
            if !args.is_empty() {
                if self.peek() != Some(b',') {
                    return Err(ProjError::ParseError(format!(
                        "expected ',' or '{}' in '{keyword}' at '{}'",
                        close as char,
                        rest_preview(self.rest())
                    )));
                }
                self.pos += 1;
                self.skip_ws();
            }
            args.push(self.parse_arg(depth + 1)?);
        }
        Ok(WktNode { keyword, args })
    }

    fn parse_arg(&mut self, depth: usize) -> Result<WktArg, ProjError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(WktArg::String),
            Some(ch) if ch == b'-' || ch == b'+' || ch == b'.' || ch.is_ascii_digit() => {
                self.parse_number().map(WktArg::Number)
            }
            Some(ch) if ch.is_ascii_alphabetic() || ch == b'_' => {
                let saved = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let word = self.src[saved..self.pos].to_owned();
                self.skip_ws();
                if matches!(self.peek(), Some(b'[' | b'(')) {
                    self.pos = saved;
                    Ok(WktArg::Node(self.parse_node(depth)?))
                } else {
                    Ok(WktArg::Ident(word))
                }
            }
            _ => Err(ProjError::ParseError(format!(
                "unexpected WKT token at '{}'",
                rest_preview(self.rest())
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, ProjError> {
        self.pos += 1; // consume opening '"'
        let mut out = String::new();
        while let Some(ch) = self.src[self.pos..].chars().next() {
            self.pos += ch.len_utf8();
            if ch == '"' {
                if self.peek() == Some(b'"') {
                    self.pos += 1;
                    out.push('"');
                } else {
                    return Ok(out);
                }
            } else {
                out.push(ch);
            }
        }
        Err(ProjError::ParseError(
            "unterminated string literal in WKT".to_owned(),
        ))
    }

    fn parse_number(&mut self) -> Result<f64, ProjError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = &self.src[start..self.pos];
        let v: f64 = s
            .parse()
            .map_err(|_| ProjError::ParseError(format!("invalid WKT number '{s}'")))?;
        if !v.is_finite() {
            return Err(ProjError::ParseError(format!(
                "non-finite WKT number '{s}'"
            )));
        }
        Ok(v)
    }
}

/// Authority / ID pair `(authority, code)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WktAuthority {
    /// Authority name (e.g. `"EPSG"`).
    pub authority: String,
    /// Object code (e.g. `"4326"`).
    pub code: String,
}

/// Named projection parameter with optional unit factor to SI (meters or radians).
#[derive(Debug, Clone, PartialEq)]
pub struct WktParameter {
    /// Parameter name (e.g. `"central_meridian"`, `"Latitude of natural origin"`).
    pub name: String,
    /// Parameter numeric value (in `unit_factor` or canonical degrees/meters).
    pub value: f64,
}

/// WKT Axis description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WktAxis {
    /// Axis display name (e.g. `"Easting"`, `"Geodetic latitude"`).
    pub name: String,
    /// Cardinal orientation (`"EAST"`, `"NORTH"`, `"WEST"`, `"SOUTH"`, `"UP"`).
    pub orientation: String,
}

/// Geographic CRS metadata parsed from / formatted to WKT1/WKT2.
#[derive(Debug, Clone, PartialEq)]
pub struct WktGeogCrs {
    /// CRS name.
    pub name: String,
    /// Datum name.
    pub datum_name: String,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major: f64,
    /// Inverse flattening (`0.0` for sphere).
    pub inv_flattening: f64,
    /// Optional 3- or 7-param `TOWGS84`.
    pub towgs84: Option<HelmertParams>,
    /// Prime meridian name.
    pub pm_name: String,
    /// Prime meridian longitude relative to Greenwich in degrees.
    pub pm_lon_deg: f64,
    /// Angular unit name.
    pub angular_unit_name: String,
    /// Angular unit conversion factor to radians.
    pub angular_unit_rad: f64,
    /// Axis declarations.
    pub axes: Vec<WktAxis>,
    /// Optional authority identifier.
    pub authority: Option<WktAuthority>,
}

/// Projected CRS metadata parsed from / formatted to WKT1/WKT2.
#[derive(Debug, Clone, PartialEq)]
pub struct WktProjCrs {
    /// Projected CRS name.
    pub name: String,
    /// Underlying geographic CRS.
    pub base_geog: WktGeogCrs,
    /// Projection / conversion name.
    pub conversion_name: String,
    /// Projection method name (e.g. `"Transverse_Mercator"` or `"Transverse Mercator"`).
    pub method_name: String,
    /// Projection parameters (angles in degrees, linear offsets in meters).
    pub params: Vec<WktParameter>,
    /// Linear unit name.
    pub linear_unit_name: String,
    /// Linear unit conversion factor to meters.
    pub linear_unit_to_meter: f64,
    /// Axis declarations.
    pub axes: Vec<WktAxis>,
    /// Optional authority identifier.
    pub authority: Option<WktAuthority>,
    /// Optional GDAL `EXTENSION["PROJ4", ...]` override string.
    pub extension_proj4: Option<String>,
}

/// Geocentric CRS metadata parsed from / formatted to WKT1/WKT2.
#[derive(Debug, Clone, PartialEq)]
pub struct WktGeocentricCrs {
    /// Geocentric CRS name.
    pub name: String,
    /// Datum name.
    pub datum_name: String,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major: f64,
    /// Inverse flattening (`0.0` for sphere).
    pub inv_flattening: f64,
    /// Optional `TOWGS84` Helmert shift.
    pub towgs84: Option<HelmertParams>,
    /// Prime meridian name.
    pub pm_name: String,
    /// Prime meridian longitude in degrees.
    pub pm_lon_deg: f64,
    /// Linear unit name.
    pub linear_unit_name: String,
    /// Linear unit conversion factor to meters.
    pub linear_unit_to_meter: f64,
    /// Optional authority identifier.
    pub authority: Option<WktAuthority>,
}

/// Structured CRS representation convertible between WKT1, WKT2, and [`Proj4Def`].
#[derive(Debug, Clone, PartialEq)]
pub enum WktCrs {
    /// Geographic 2D/3D CRS (`GEOGCS` / `GEOGCRS` / `GEODCRS`).
    Geographic(WktGeogCrs),
    /// Projected CRS (`PROJCS` / `PROJCRS`).
    Projected(Box<WktProjCrs>),
    /// Geocentric Cartesian CRS (`GEOCCS`).
    Geocentric(WktGeocentricCrs),
}

fn parse_authority(node: &WktNode) -> Option<WktAuthority> {
    if let Some(auth) = node.find_child("AUTHORITY") {
        let a = auth.str_arg(0)?;
        let c = auth.str_arg(1)?;
        return Some(WktAuthority {
            authority: a.to_owned(),
            code: c.to_owned(),
        });
    }
    if let Some(id) = node.find_child("ID") {
        let a = id.str_arg(0)?;
        let c = match id.args.get(1) {
            Some(WktArg::String(s)) => s.clone(),
            Some(WktArg::Number(n)) => format_wkt_num(*n),
            _ => return None,
        };
        return Some(WktAuthority {
            authority: a.to_owned(),
            code: c,
        });
    }
    None
}

fn parse_axes(node: &WktNode) -> Vec<WktAxis> {
    let mut axes = Vec::new();
    for ax in node.find_children("AXIS") {
        let name = ax.str_arg(0).unwrap_or("unnamed").to_owned();
        let orientation = match ax.args.get(1) {
            Some(WktArg::Ident(id)) => id.to_ascii_uppercase(),
            Some(WktArg::String(s)) => s.to_ascii_uppercase(),
            _ => "UNKNOWN".to_owned(),
        };
        axes.push(WktAxis { name, orientation });
    }
    axes
}

fn validate_pos_finite(label: &str, v: f64) -> Result<f64, ProjError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(ProjError::InvalidParameter(format!(
            "{label} must be finite and positive: {v}"
        )));
    }
    Ok(v)
}

fn scale_angular_to_deg(raw_val: f64, factor: f64) -> f64 {
    if (factor - DEG_TO_RAD).abs() <= 1.0e-14 {
        raw_val
    } else {
        raw_val * factor / DEG_TO_RAD
    }
}

fn scale_linear_or_scale(raw_val: f64, factor: f64) -> f64 {
    if (factor - 1.0).abs() <= 1.0e-14 {
        raw_val
    } else {
        raw_val * factor
    }
}

fn find_crs_unit<'a>(node: &'a WktNode, wkt2_kw: &str) -> Option<&'a WktNode> {
    node.find_child("UNIT")
        .or_else(|| node.find_child(wkt2_kw))
        .or_else(|| {
            node.find_child("CS")
                .and_then(|cs| cs.find_child(wkt2_kw).or_else(|| cs.find_child("UNIT")))
        })
        .or_else(|| {
            node.find_children("AXIS")
                .into_iter()
                .find_map(|ax| ax.find_child(wkt2_kw).or_else(|| ax.find_child("UNIT")))
        })
}

fn parse_unit_factor(
    u: Option<&WktNode>,
    def_name: &str,
    def_val: f64,
    label: &str,
) -> Result<(String, f64), ProjError> {
    let (name, factor) = match u {
        Some(u) => (
            u.str_arg(0).unwrap_or(def_name).to_owned(),
            u.num_arg(1).unwrap_or(def_val),
        ),
        None => (def_name.to_owned(), def_val),
    };
    Ok((name, validate_pos_finite(label, factor)?))
}

fn preserve_explicit_zero_towgs84(
    helmert: HelmertParams,
    semi_major: f64,
    inv_flattening: f64,
) -> HelmertParams {
    if helmert.is_identity()
        && Ellipsoid::from_a_rf(semi_major, inv_flattening) != Ok(Ellipsoid::wgs84())
    {
        HelmertParams::Shift3 {
            dx: 0.0,
            dy: 0.0,
            dz: 0.0,
        }
    } else {
        helmert
    }
}

fn parse_datum_and_spheroid(
    node: &WktNode,
    crs_label: &str,
) -> Result<(String, String, f64, f64, Option<HelmertParams>), ProjError> {
    let datum = node
        .find_child("DATUM")
        .or_else(|| node.find_child("ENSEMBLE"))
        .ok_or_else(|| ProjError::ParseError(format!("missing DATUM in {crs_label}")))?;
    let datum_name = datum.str_arg(0).unwrap_or("unknown").to_owned();
    let sph = datum
        .find_child("SPHEROID")
        .or_else(|| datum.find_child("ELLIPSOID"))
        .ok_or_else(|| {
            ProjError::ParseError(format!("missing SPHEROID/ELLIPSOID in {crs_label} DATUM"))
        })?;
    let ellipsoid_name = sph.str_arg(0).unwrap_or("unknown").to_owned();
    let semi_major = validate_pos_finite(
        "ellipsoid semi-major axis",
        sph.num_arg(1)
            .ok_or_else(|| ProjError::ParseError("missing ellipsoid semi-major axis".to_owned()))?,
    )?;
    let inv_flattening = sph
        .num_arg(2)
        .ok_or_else(|| ProjError::ParseError("missing ellipsoid inv flattening".to_owned()))?;
    if !inv_flattening.is_finite() || inv_flattening < 0.0 {
        return Err(ProjError::InvalidParameter(format!(
            "invalid ellipsoid inverse flattening: {inv_flattening}"
        )));
    }
    let towgs84 = datum
        .find_child("TOWGS84")
        .map(|tw| {
            let vals: Vec<f64> = tw
                .args
                .iter()
                .filter_map(|arg| match arg {
                    WktArg::Number(v) => Some(*v),
                    _ => None,
                })
                .collect();
            let helmert = HelmertParams::from_towgs84(&vals)?;
            Ok(if vals.is_empty() {
                helmert
            } else {
                preserve_explicit_zero_towgs84(helmert, semi_major, inv_flattening)
            })
        })
        .transpose()?;
    Ok((
        datum_name,
        ellipsoid_name,
        semi_major,
        inv_flattening,
        towgs84,
    ))
}

fn parse_primem(
    node: &WktNode,
    default_ang_rad: f64,
    is_wkt1: bool,
) -> Result<(String, f64), ProjError> {
    let Some(pm) = node.find_child("PRIMEM") else {
        return Ok(("Greenwich".to_owned(), 0.0));
    };
    let pm_name = pm.str_arg(0).unwrap_or("Greenwich").to_owned();
    let raw_lon = pm.num_arg(1).unwrap_or(0.0);
    let lon_deg = if let Some(u) = pm.find_child("ANGLEUNIT").or_else(|| pm.find_child("UNIT")) {
        let factor = validate_pos_finite("PRIMEM unit", u.num_arg(1).unwrap_or(default_ang_rad))?;
        scale_angular_to_deg(raw_lon, factor)
    } else if !is_wkt1 {
        scale_angular_to_deg(raw_lon, default_ang_rad)
    } else {
        raw_lon
    };
    if !lon_deg.is_finite() {
        return Err(ProjError::InvalidParameter(
            "non-finite PRIMEM longitude".to_owned(),
        ));
    }
    Ok((pm_name, lon_deg))
}

fn parse_geog_node(node: &WktNode) -> Result<WktGeogCrs, ProjError> {
    let name = node
        .str_arg(0)
        .ok_or_else(|| ProjError::ParseError("missing geographic CRS name".to_owned()))?
        .to_owned();
    let (datum_name, ellipsoid_name, semi_major, inv_flattening, towgs84) =
        parse_datum_and_spheroid(node, "geographic CRS")?;
    let (angular_unit_name, angular_unit_rad) = parse_unit_factor(
        find_crs_unit(node, "ANGLEUNIT"),
        "degree",
        DEG_TO_RAD,
        "angular unit",
    )?;
    let is_wkt1 = node.keyword.eq_ignore_ascii_case("GEOGCS");
    let (pm_name, pm_lon_deg) = parse_primem(node, angular_unit_rad, is_wkt1)?;

    Ok(WktGeogCrs {
        name,
        datum_name,
        ellipsoid_name,
        semi_major,
        inv_flattening,
        towgs84,
        pm_name,
        pm_lon_deg,
        angular_unit_name,
        angular_unit_rad,
        axes: parse_axes(node),
        authority: parse_authority(node),
    })
}

fn parse_geocentric_node(node: &WktNode) -> Result<WktGeocentricCrs, ProjError> {
    let name = node.str_arg(0).unwrap_or("unknown").to_owned();
    let (datum_name, ellipsoid_name, semi_major, inv_flattening, towgs84) =
        parse_datum_and_spheroid(node, "GEOCCS")?;
    let is_wkt1 = node.keyword.eq_ignore_ascii_case("GEOCCS");
    let (pm_name, pm_lon_deg) = parse_primem(node, DEG_TO_RAD, is_wkt1)?;
    let (linear_unit_name, linear_unit_to_meter) = parse_unit_factor(
        find_crs_unit(node, "LENGTHUNIT"),
        "metre",
        1.0,
        "linear unit",
    )?;
    Ok(WktGeocentricCrs {
        name,
        datum_name,
        ellipsoid_name,
        semi_major,
        inv_flattening,
        towgs84,
        pm_name,
        pm_lon_deg,
        linear_unit_name,
        linear_unit_to_meter,
        authority: parse_authority(node),
    })
}

fn parse_parameter_value_in_canonical_units(
    p: &WktNode,
    default_ang_rad: f64,
    default_lin_m: f64,
) -> Result<WktParameter, ProjError> {
    let name = p
        .str_arg(0)
        .ok_or_else(|| ProjError::ParseError("missing PARAMETER name".to_owned()))?
        .to_owned();
    let raw_val = p
        .num_arg(1)
        .ok_or_else(|| ProjError::ParseError(format!("missing value for PARAMETER '{name}'")))?;
    let val = if let Some(u) = p
        .find_child("ANGLEUNIT")
        .or_else(|| p.find_child("LENGTHUNIT"))
        .or_else(|| p.find_child("SCALEUNIT"))
        .or_else(|| p.find_child("UNIT"))
    {
        let factor = validate_pos_finite("parameter unit", u.num_arg(1).unwrap_or(1.0))?;
        if u.keyword.eq_ignore_ascii_case("ANGLEUNIT")
            || (u.keyword.eq_ignore_ascii_case("UNIT") && is_angular_param(&name))
        {
            scale_angular_to_deg(raw_val, factor)
        } else {
            scale_linear_or_scale(raw_val, factor)
        }
    } else if is_angular_param(&name) {
        scale_angular_to_deg(raw_val, default_ang_rad)
    } else if is_linear_param(&name) {
        scale_linear_or_scale(raw_val, default_lin_m)
    } else {
        raw_val
    };
    if !val.is_finite() {
        return Err(ProjError::InvalidParameter(format!(
            "non-finite value for PARAMETER '{name}'"
        )));
    }
    Ok(WktParameter { name, value: val })
}

fn is_angular_param(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("latitude")
        || low.contains("longitude")
        || low.contains("meridian")
        || low.contains("parallel")
        || low.contains("azimuth")
        || low.contains("angle")
}

fn is_linear_param(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("easting") || low.contains("northing") || low == "x_0" || low == "y_0"
}

fn normalize_method_key(name: &str) -> String {
    name.replace(['(', ')', '-', '_'], " ")
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("_")
}

fn normalize_method_to_proj4(name: &str) -> Option<&'static str> {
    match normalize_method_key(name).as_str() {
        "transverse_mercator" => Some("tmerc"),
        "transverse_mercator_south_orientated" | "transverse_mercator_south_oriented" => {
            Some("tmerc_so")
        }
        "mercator_1sp" | "mercator_2sp" | "mercator_variant_a" | "mercator_variant_b"
        | "mercator" => Some("merc"),
        "popular_visualisation_pseudo_mercator" | "mercator_auxiliary_sphere" | "webmerc" => {
            Some("webmerc")
        }
        "hotine_oblique_mercator" | "hotine_oblique_mercator_variant_a" | "oblique_mercator" => {
            Some("omerc_a")
        }
        "hotine_oblique_mercator_azimuth_center"
        | "hotine_oblique_mercator_variant_b"
        | "hotine_oblique_mercator_two_point_natural_origin" => Some("omerc_b"),
        "laborde_oblique_mercator" => Some("labrd"),
        "swiss_oblique_cylindrical" => Some("somerc"),
        "lambert_conic_conformal_2sp_belgium" | "lambert_conformal_conic_2sp_belgium" => {
            Some("lcc_belgium")
        }
        "lambert_conformal_conic_1sp"
        | "lambert_conic_conformal_1sp"
        | "lambert_conformal_conic_2sp"
        | "lambert_conic_conformal_2sp"
        | "lambert_conformal_conic" => Some("lcc"),
        "lambert_azimuthal_equal_area" => Some("laea"),
        "albers_conic_equal_area" | "albers_equal_area" => Some("aea"),
        "cylindrical_equal_area"
        | "lambert_cylindrical_equal_area"
        | "lambert_cylindrical_equal_area_spherical" => Some("cea"),
        "stereographic" => Some("stere"),
        "polar_stereographic"
        | "polar_stereographic_variant_a"
        | "polar_stereographic_variant_b" => Some("polar_stere"),
        "polar_stereographic_variant_c" => Some("polar_stere_c"),
        "oblique_stereographic" => Some("sterea"),
        "equirectangular" | "equidistant_cylindrical" => Some("eqc"),
        "cassini_soldner" => Some("cass"),
        "polyconic" | "american_polyconic" => Some("poly"),
        "equidistant_conic" => Some("eqdc"),
        "miller_cylindrical" => Some("mill"),
        "azimuthal_equidistant" => Some("aeqd"),
        "orthographic" => Some("ortho"),
        "gnomonic" => Some("gnom"),
        "sinusoidal" => Some("sinu"),
        "robinson" => Some("robin"),
        "mollweide" => Some("moll"),
        "eckert_iv" => Some("eck4"),
        "eckert_vi" => Some("eck6"),
        "new_zealand_map_grid" => Some("nzmg"),
        "van_der_grinten" | "vandergrinten" => Some("vandg"),
        "alaska_conformal" | "modified_stereographic_of_alaska" | "proj_alsk" => Some("alsk"),
        _ => None,
    }
}

fn wkt1_method_name(proj: &str, def: &Proj4Def) -> &'static str {
    match proj {
        "tmerc" | "etmerc" | "utm" => {
            if def.axis.as_deref() == Some("wsu") {
                "Transverse_Mercator_South_Orientated"
            } else {
                "Transverse_Mercator"
            }
        }
        "merc" => {
            if def.lat_ts.is_some() {
                "Mercator_2SP"
            } else {
                "Mercator_1SP"
            }
        }
        "webmerc" => "Mercator_Auxiliary_Sphere",
        "omerc" => {
            if def.lat_1.is_some()
                && def.lon_1.is_some()
                && def.lat_2.is_some()
                && def.lon_2.is_some()
            {
                "Hotine_Oblique_Mercator_Two_Point_Natural_Origin"
            } else if def.no_uoff {
                "Hotine_Oblique_Mercator"
            } else {
                "Hotine_Oblique_Mercator_Azimuth_Center"
            }
        }
        "labrd" => "Laborde_Oblique_Mercator",
        "somerc" => "Swiss_Oblique_Cylindrical",
        "alsk" => "Alaska_Conformal",
        "lcc" => {
            if def.lcc_belgium {
                "Lambert_Conformal_Conic_2SP_Belgium"
            } else if def.lat_2.is_some() {
                "Lambert_Conformal_Conic_2SP"
            } else {
                "Lambert_Conformal_Conic_1SP"
            }
        }
        "laea" => "Lambert_Azimuthal_Equal_Area",
        "aea" => "Albers_Conic_Equal_Area",
        "cea" => "Cylindrical_Equal_Area",
        "stere" => {
            if def.lat_0.is_some_and(|v| (v.abs() - 90.0).abs() < 1.0e-7) {
                "Polar_Stereographic"
            } else {
                "Stereographic"
            }
        }
        "sterea" => "Oblique_Stereographic",
        "eqc" => "Equirectangular",
        "cass" => "Cassini_Soldner",
        "poly" => "Polyconic",
        "eqdc" => "Equidistant_Conic",
        "mill" => "Miller_Cylindrical",
        "aeqd" => "Azimuthal_Equidistant",
        "ortho" => "Orthographic",
        "gnom" => "Gnomonic",
        "sinu" => "Sinusoidal",
        "robin" => "Robinson",
        "moll" => "Mollweide",
        "eck4" => "Eckert_IV",
        "eck6" => "Eckert_VI",
        "nzmg" => "New_Zealand_Map_Grid",
        "vandg" => "VanDerGrinten",
        _ => "Unknown",
    }
}

fn parse_crs_node(root: &WktNode) -> Result<WktCrs, ProjError> {
    let kw = root.keyword.to_ascii_uppercase();
    match kw.as_str() {
        "GEOGCS" | "GEOGCRS" | "GEODCRS" => {
            let is_cartesian = root.find_child("CS").is_some_and(|cs| {
                matches!(
                    cs.args.first(),
                    Some(WktArg::Ident(id)) if id.eq_ignore_ascii_case("Cartesian")
                )
            });
            if is_cartesian {
                parse_geocentric_node(root).map(WktCrs::Geocentric)
            } else {
                Ok(WktCrs::Geographic(parse_geog_node(root)?))
            }
        }
        "PROJCS" | "PROJCRS" => {
            let name = root
                .str_arg(0)
                .ok_or_else(|| ProjError::ParseError("missing projected CRS name".to_owned()))?
                .to_owned();
            let base_geog_node = root
                .find_child("GEOGCS")
                .or_else(|| root.find_child("BASEGEOGCRS"))
                .or_else(|| root.find_child("BASEGEODCRS"))
                .ok_or_else(|| {
                    ProjError::ParseError(
                        "missing base geographic CRS in PROJCS/PROJCRS".to_owned(),
                    )
                })?;
            let base_geog = parse_geog_node(base_geog_node)?;

            let (conversion_name, method_name, raw_param_nodes) =
                if let Some(conv) = root.find_child("CONVERSION") {
                    let cname = conv.str_arg(0).unwrap_or("unnamed").to_owned();
                    let method = conv
                        .find_child("METHOD")
                        .and_then(|m| m.str_arg(0))
                        .ok_or_else(|| {
                            ProjError::ParseError("missing METHOD in CONVERSION".to_owned())
                        })?
                        .to_owned();
                    (cname, method, conv.find_children("PARAMETER"))
                } else {
                    let method = root
                        .find_child("PROJECTION")
                        .and_then(|p| p.str_arg(0))
                        .ok_or_else(|| {
                            ProjError::ParseError("missing PROJECTION in PROJCS".to_owned())
                        })?
                        .to_owned();
                    (name.clone(), method, root.find_children("PARAMETER"))
                };

            let (linear_unit_name, linear_unit_to_meter) = parse_unit_factor(
                find_crs_unit(root, "LENGTHUNIT"),
                "metre",
                1.0,
                "linear unit",
            )?;

            let mut params = Vec::with_capacity(raw_param_nodes.len());
            for p in raw_param_nodes {
                params.push(parse_parameter_value_in_canonical_units(
                    p,
                    base_geog.angular_unit_rad,
                    linear_unit_to_meter,
                )?);
            }

            let extension_proj4 = root
                .find_children("EXTENSION")
                .into_iter()
                .find(|n| {
                    n.str_arg(0)
                        .is_some_and(|s| s.eq_ignore_ascii_case("PROJ4"))
                })
                .and_then(|n| n.str_arg(1).map(str::to_owned));

            Ok(WktCrs::Projected(Box::new(WktProjCrs {
                name,
                base_geog,
                conversion_name,
                method_name,
                params,
                linear_unit_name,
                linear_unit_to_meter,
                axes: parse_axes(root),
                authority: parse_authority(root),
                extension_proj4,
            })))
        }
        "GEOCCS" => parse_geocentric_node(root).map(WktCrs::Geocentric),
        other => Err(ProjError::UnsupportedMethod(format!(
            "unsupported root WKT node '{other}'"
        ))),
    }
}

fn abridged_linear_m(raw_val: f64, unit_node: Option<&WktNode>) -> Result<f64, ProjError> {
    if let Some(u) = unit_node {
        let factor = validate_pos_finite("abridged translation unit", u.num_arg(1).unwrap_or(1.0))?;
        Ok(scale_linear_or_scale(raw_val, factor))
    } else {
        Ok(raw_val)
    }
}

fn abridged_arcsec(raw_val: f64, unit_node: Option<&WktNode>) -> Result<f64, ProjError> {
    if let Some(u) = unit_node {
        let factor = validate_pos_finite(
            "abridged rotation unit",
            u.num_arg(1).unwrap_or(ARCSEC_TO_RAD),
        )?;
        if (factor - ARCSEC_TO_RAD).abs() <= 1.0e-14 {
            Ok(raw_val)
        } else {
            Ok(raw_val * factor / ARCSEC_TO_RAD)
        }
    } else {
        Ok(raw_val)
    }
}

fn abridged_scale_ppm(raw_val: f64, unit_node: Option<&WktNode>) -> Result<f64, ProjError> {
    if let Some(u) = unit_node {
        let factor = validate_pos_finite("abridged scale unit", u.num_arg(1).unwrap_or(1.0))?;
        if factor < 1.0e-3 {
            Ok(raw_val * factor * 1.0e6)
        } else {
            Ok((scale_linear_or_scale(raw_val, factor) - 1.0) * 1.0e6)
        }
    } else {
        Ok((raw_val - 1.0) * 1.0e6)
    }
}

fn parse_abridged_transformation(at: &WktNode) -> Result<HelmertParams, ProjError> {
    let method = at.find_child("METHOD").ok_or_else(|| {
        ProjError::ParseError("missing METHOD in ABRIDGEDTRANSFORMATION".to_owned())
    })?;
    let method_key = normalize_method_key(method.str_arg(0).unwrap_or(""));
    let method_code = parse_authority(method)
        .filter(|a| a.authority.eq_ignore_ascii_case("EPSG"))
        .map(|a| a.code);
    let (mut saw_7param, rot_sign) = if matches!(method_code.as_deref(), Some("9607" | "1032"))
        || method_key.contains("coordinate_frame")
    {
        (true, -1.0)
    } else if matches!(method_code.as_deref(), Some("9606" | "1033"))
        || method_key.contains("position_vector")
    {
        (true, 1.0)
    } else if matches!(method_code.as_deref(), Some("9603" | "1031"))
        || method_key.contains("geocentric_translations")
    {
        (false, 1.0)
    } else {
        return Err(ProjError::UnsupportedMethod(format!(
            "unsupported ABRIDGEDTRANSFORMATION method '{}'",
            method.str_arg(0).unwrap_or("unknown")
        )));
    };

    let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
    let (mut rx, mut ry, mut rz, mut ds_ppm) = (0.0, 0.0, 0.0, 0.0);
    for p in at.find_children("PARAMETER") {
        let name = p
            .str_arg(0)
            .ok_or_else(|| ProjError::ParseError("missing PARAMETER name".to_owned()))?;
        let raw_val = p.num_arg(1).ok_or_else(|| {
            ProjError::ParseError(format!("missing value for PARAMETER '{name}'"))
        })?;
        let pcode = parse_authority(p)
            .filter(|a| a.authority.eq_ignore_ascii_case("EPSG"))
            .map(|a| a.code);
        let pkey = normalize_method_key(name);
        let unit_node = p
            .find_child("LENGTHUNIT")
            .or_else(|| p.find_child("ANGLEUNIT"))
            .or_else(|| p.find_child("SCALEUNIT"))
            .or_else(|| p.find_child("UNIT"));
        if matches!(pcode.as_deref(), Some("8605")) || pkey == "x_axis_translation" {
            dx = abridged_linear_m(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8606")) || pkey == "y_axis_translation" {
            dy = abridged_linear_m(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8607")) || pkey == "z_axis_translation" {
            dz = abridged_linear_m(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8608")) || pkey == "x_axis_rotation" {
            saw_7param = true;
            rx = abridged_arcsec(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8609")) || pkey == "y_axis_rotation" {
            saw_7param = true;
            ry = abridged_arcsec(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8610")) || pkey == "z_axis_rotation" {
            saw_7param = true;
            rz = abridged_arcsec(raw_val, unit_node)?;
        } else if matches!(pcode.as_deref(), Some("8611")) || pkey == "scale_difference" {
            saw_7param = true;
            ds_ppm = abridged_scale_ppm(raw_val, unit_node)?;
        }
    }
    if saw_7param {
        HelmertParams::from_towgs84(&[
            dx,
            dy,
            dz,
            rot_sign * rx,
            rot_sign * ry,
            rot_sign * rz,
            ds_ppm,
        ])
    } else {
        HelmertParams::from_towgs84(&[dx, dy, dz])
    }
}

fn build_bound_crs_node(
    source: WktNode,
    tw: &HelmertParams,
    is_geocentric: bool,
    dialect: WktDialect,
) -> WktNode {
    let wgs84_auth = Some(WktAuthority {
        authority: "EPSG".to_owned(),
        code: if is_geocentric { "4978" } else { "4326" }.to_owned(),
    });
    let target_node = if is_geocentric {
        build_geocentric_node(
            &WktGeocentricCrs {
                name: "WGS 84".to_owned(),
                datum_name: "World Geodetic System 1984".to_owned(),
                ellipsoid_name: "WGS 84".to_owned(),
                semi_major: 6_378_137.0,
                inv_flattening: 298.257_223_563,
                towgs84: None,
                pm_name: "Greenwich".to_owned(),
                pm_lon_deg: 0.0,
                linear_unit_name: "metre".to_owned(),
                linear_unit_to_meter: 1.0,
                authority: wgs84_auth,
            },
            dialect,
        )
    } else {
        build_geog_node(
            &WktGeogCrs {
                name: "WGS 84".to_owned(),
                datum_name: "World Geodetic System 1984".to_owned(),
                ellipsoid_name: "WGS 84".to_owned(),
                semi_major: 6_378_137.0,
                inv_flattening: 298.257_223_563,
                towgs84: None,
                pm_name: "Greenwich".to_owned(),
                pm_lon_deg: 0.0,
                angular_unit_name: "degree".to_owned(),
                angular_unit_rad: DEG_TO_RAD,
                axes: vec![
                    WktAxis {
                        name: "latitude".to_owned(),
                        orientation: "NORTH".to_owned(),
                    },
                    WktAxis {
                        name: "longitude".to_owned(),
                        orientation: "EAST".to_owned(),
                    },
                ],
                authority: wgs84_auth,
            },
            dialect,
            false,
        )
    };

    let vals = tw.to_towgs84();
    let (method_name, method_code) = match (is_geocentric, vals.len()) {
        (false, 3) => ("Geocentric translations (geog2D domain)", 9603.0),
        (true, 3) => ("Geocentric translations (geocentric domain)", 1031.0),
        (false, _) => ("Position Vector transformation (geog2D domain)", 9606.0),
        (true, _) => ("Position Vector transformation (geocentric domain)", 1033.0),
    };
    let mut at_args = vec![
        WktArg::String("Transformation to WGS84".to_owned()),
        WktArg::Node(WktNode::new(
            "METHOD",
            vec![
                WktArg::String(method_name.to_owned()),
                WktArg::Node(WktNode::new(
                    "ID",
                    vec![
                        WktArg::String("EPSG".to_owned()),
                        WktArg::Number(method_code),
                    ],
                )),
            ],
        )),
    ];
    let param_defs: &[(&str, f64, f64)] = if vals.len() == 3 {
        &[
            ("X-axis translation", vals[0], 8605.0),
            ("Y-axis translation", vals[1], 8606.0),
            ("Z-axis translation", vals[2], 8607.0),
        ]
    } else {
        &[
            ("X-axis translation", vals[0], 8605.0),
            ("Y-axis translation", vals[1], 8606.0),
            ("Z-axis translation", vals[2], 8607.0),
            ("X-axis rotation", vals[3], 8608.0),
            ("Y-axis rotation", vals[4], 8609.0),
            ("Z-axis rotation", vals[5], 8610.0),
            ("Scale difference", 1.0 + vals[6] * 1.0e-6, 8611.0),
        ]
    };
    for &(pname, pval, pcode) in param_defs {
        at_args.push(WktArg::Node(WktNode::new(
            "PARAMETER",
            vec![
                WktArg::String(pname.to_owned()),
                WktArg::Number(pval),
                WktArg::Node(WktNode::new(
                    "ID",
                    vec![WktArg::String("EPSG".to_owned()), WktArg::Number(pcode)],
                )),
            ],
        )));
    }
    WktNode::new(
        "BOUNDCRS",
        vec![
            WktArg::Node(WktNode::new("SOURCECRS", vec![WktArg::Node(source)])),
            WktArg::Node(WktNode::new("TARGETCRS", vec![WktArg::Node(target_node)])),
            WktArg::Node(WktNode::new("ABRIDGEDTRANSFORMATION", at_args)),
        ],
    )
}

impl WktCrs {
    /// Parse a WKT1 or WKT2 CRS string into a [`WktCrs`].
    pub fn parse(wkt: &str) -> Result<Self, ProjError> {
        let root = WktNode::parse(wkt)?;
        if root.keyword.eq_ignore_ascii_case("BOUNDCRS") {
            let source_wrapper = root
                .find_child("SOURCECRS")
                .ok_or_else(|| ProjError::ParseError("missing SOURCECRS in BOUNDCRS".to_owned()))?;
            let source_node = source_wrapper
                .args
                .iter()
                .find_map(|arg| match arg {
                    WktArg::Node(n) => Some(n),
                    _ => None,
                })
                .ok_or_else(|| ProjError::ParseError("missing CRS node in SOURCECRS".to_owned()))?;
            let at_node = root.find_child("ABRIDGEDTRANSFORMATION").ok_or_else(|| {
                ProjError::ParseError("missing ABRIDGEDTRANSFORMATION in BOUNDCRS".to_owned())
            })?;
            let helmert = parse_abridged_transformation(at_node)?;
            let mut crs = parse_crs_node(source_node)?;
            match crs {
                Self::Geographic(ref mut g) => {
                    g.towgs84 = Some(preserve_explicit_zero_towgs84(
                        helmert,
                        g.semi_major,
                        g.inv_flattening,
                    ));
                }
                Self::Projected(ref mut p) => {
                    p.base_geog.towgs84 = Some(preserve_explicit_zero_towgs84(
                        helmert,
                        p.base_geog.semi_major,
                        p.base_geog.inv_flattening,
                    ));
                }
                Self::Geocentric(ref mut gc) => {
                    gc.towgs84 = Some(preserve_explicit_zero_towgs84(
                        helmert,
                        gc.semi_major,
                        gc.inv_flattening,
                    ));
                }
            }
            return Ok(crs);
        }
        parse_crs_node(&root)
    }

    /// Format this CRS into a WKT node tree in the requested dialect.
    #[must_use]
    pub fn to_wkt_node(&self, dialect: WktDialect) -> WktNode {
        let (node, towgs84, is_geocentric) = match self {
            Self::Geographic(g) => (build_geog_node(g, dialect, false), g.towgs84, false),
            Self::Projected(p) => (build_proj_node(p, dialect), p.base_geog.towgs84, false),
            Self::Geocentric(gc) => (build_geocentric_node(gc, dialect), gc.towgs84, true),
        };
        if !matches!(dialect, WktDialect::Wkt1Gdal)
            && let Some(ref tw) = towgs84
            && !tw.is_identity()
        {
            return build_bound_crs_node(node, tw, is_geocentric, dialect);
        }
        node
    }

    /// Format this CRS as a WKT string (`compact` or `pretty` multi-line).
    #[must_use]
    pub fn format(&self, dialect: WktDialect, pretty: bool) -> String {
        let node = self.to_wkt_node(dialect);
        if pretty {
            node.format_pretty()
        } else {
            node.format()
        }
    }

    /// Convert this [`WktCrs`] into an equivalent [`Proj4Def`].
    pub fn to_proj4(&self) -> Result<Proj4Def, ProjError> {
        let apply_geog = |def: &mut Proj4Def,
                          semi_major: f64,
                          inv_flat: f64,
                          pm_deg: f64,
                          towgs84: Option<HelmertParams>| {
            if inv_flat == 0.0 || inv_flat.is_infinite() {
                def.a = Some(semi_major);
                def.b = Some(semi_major);
            } else {
                def.a = Some(semi_major);
                def.rf = Some(inv_flat);
            }
            if pm_deg != 0.0 {
                def.pm = Some(format_wkt_num(pm_deg));
            }
            if let Some(tw) = towgs84 {
                let v = tw.to_towgs84();
                if !v.is_empty() {
                    def.towgs84 = Some(v);
                }
            }
        };

        match self {
            Self::Geographic(g) => {
                let mut def = Proj4Def {
                    proj: Some("longlat".to_owned()),
                    no_defs: true,
                    ..Proj4Def::default()
                };
                apply_geog(
                    &mut def,
                    g.semi_major,
                    g.inv_flattening,
                    g.pm_lon_deg,
                    g.towgs84,
                );
                if g.axes.len() >= 2
                    && g.axes[0].orientation == "NORTH"
                    && g.axes[1].orientation == "EAST"
                {
                    def.axis = Some("neu".to_owned());
                }
                Ok(def)
            }
            Self::Geocentric(gc) => {
                let mut def = Proj4Def {
                    proj: Some("geocent".to_owned()),
                    no_defs: true,
                    ..Proj4Def::default()
                };
                apply_geog(
                    &mut def,
                    gc.semi_major,
                    gc.inv_flattening,
                    gc.pm_lon_deg,
                    gc.towgs84,
                );
                if (gc.linear_unit_to_meter - 1.0).abs() > 1.0e-12 {
                    def.to_meter = Some(gc.linear_unit_to_meter);
                } else {
                    def.units = Some("m".to_owned());
                }
                Ok(def)
            }
            Self::Projected(p) => {
                if let Some(ref ext_proj4) = p.extension_proj4
                    && let Ok(def) = Proj4Def::parse(ext_proj4)
                {
                    return Ok(def);
                }
                let method = normalize_method_to_proj4(&p.method_name).ok_or_else(|| {
                    ProjError::UnsupportedMethod(format!(
                        "unsupported WKT projection method '{}'",
                        p.method_name
                    ))
                })?;
                let mut def = Proj4Def {
                    no_defs: true,
                    ..Proj4Def::default()
                };
                match method {
                    "tmerc_so" => {
                        def.proj = Some("tmerc".to_owned());
                        def.axis = Some("wsu".to_owned());
                    }
                    "omerc_a" => {
                        def.proj = Some("omerc".to_owned());
                        def.no_uoff = true;
                    }
                    "omerc_b" => {
                        def.proj = Some("omerc".to_owned());
                        def.no_uoff = false;
                    }
                    "lcc_belgium" => {
                        def.proj = Some("lcc".to_owned());
                        def.lcc_belgium = true;
                    }
                    "polar_stere" | "polar_stere_c" => def.proj = Some("stere".to_owned()),
                    other => def.proj = Some(other.to_owned()),
                }
                apply_geog(
                    &mut def,
                    p.base_geog.semi_major,
                    p.base_geog.inv_flattening,
                    p.base_geog.pm_lon_deg,
                    p.base_geog.towgs84,
                );
                for param in &p.params {
                    let key = normalize_method_key(&param.name);
                    match key.as_str() {
                        "latitude_of_origin"
                        | "latitude_of_natural_origin"
                        | "latitude_of_false_origin"
                        | "latitude_of_center"
                        | "latitude_of_projection_centre" => {
                            if matches!(method, "polar_stere" | "polar_stere_c")
                                && (param.value.abs() - 90.0).abs() > 1.0e-7
                            {
                                // GDAL WKT1 encodes standard parallel in `latitude_of_origin`.
                                def.lat_ts = Some(param.value);
                                def.lat_0 = Some(if param.value >= 0.0 { 90.0 } else { -90.0 });
                            } else {
                                def.lat_0 = Some(param.value);
                            }
                        }
                        "central_meridian"
                        | "longitude_of_origin"
                        | "longitude_of_natural_origin"
                        | "longitude_of_false_origin" => def.lon_0 = Some(param.value),
                        "longitude_of_center" | "longitude_of_projection_centre" => {
                            if matches!(method, "omerc_a" | "omerc_b") {
                                def.lonc = Some(param.value);
                            } else {
                                def.lon_0 = Some(param.value);
                            }
                        }
                        "latitude_of_point_1" | "latitude_of_1st_point" => {
                            def.lat_1 = Some(param.value);
                        }
                        "longitude_of_point_1" | "longitude_of_1st_point" => {
                            def.lon_1 = Some(param.value);
                        }
                        "latitude_of_point_2"
                        | "latitude_of_2nd_point"
                        | "standard_parallel_2"
                        | "latitude_of_2nd_standard_parallel" => {
                            def.lat_2 = Some(param.value);
                        }
                        "longitude_of_point_2" | "longitude_of_2nd_point" => {
                            def.lon_2 = Some(param.value);
                        }
                        "standard_parallel_1"
                        | "latitude_of_1st_standard_parallel"
                        | "latitude_of_standard_parallel" => {
                            if matches!(
                                method,
                                "merc" | "cea" | "eqc" | "polar_stere" | "polar_stere_c"
                            ) || (method == "stere"
                                && def.lat_0.is_some_and(|v| (v.abs() - 90.0).abs() < 1.0e-7))
                            {
                                def.lat_ts = Some(param.value);
                                if matches!(method, "polar_stere" | "polar_stere_c")
                                    && def.lat_0.is_none()
                                {
                                    def.lat_0 = Some(if param.value >= 0.0 { 90.0 } else { -90.0 });
                                }
                            } else {
                                def.lat_1 = Some(param.value);
                            }
                        }
                        "scale_factor"
                        | "scale_factor_at_natural_origin"
                        | "scale_factor_on_initial_line"
                        | "scale_factor_at_projection_centre" => def.k_0 = Some(param.value),
                        "azimuth" | "azimuth_at_projection_centre" | "azimuth_of_initial_line" => {
                            if method == "labrd" {
                                def.azi = Some(param.value);
                            } else {
                                def.alpha = Some(param.value);
                            }
                        }
                        "rectified_grid_angle" | "angle_from_rectified_to_skew_grid" => {
                            def.gamma = Some(param.value);
                        }
                        "false_easting"
                        | "easting_at_false_origin"
                        | "easting_at_projection_centre"
                        | "x_0" => def.x_0 = Some(param.value),
                        "false_northing"
                        | "northing_at_false_origin"
                        | "northing_at_projection_centre"
                        | "y_0" => def.y_0 = Some(param.value),
                        _ => {}
                    }
                }
                if def.proj.as_deref() == Some("lcc") && def.lat_1.is_none() && def.lat_2.is_none()
                {
                    def.lat_1 = def.lat_0;
                }
                if method == "polar_stere_c"
                    && let Some(ts_deg) = def.lat_ts
                    && let Ok(ell) = def.resolve_ellipsoid()
                {
                    let phi_ts = ts_deg * DEG_TO_RAD;
                    let s = if phi_ts >= 0.0 { 1.0 } else { -1.0 };
                    let (sin_ts, cos_ts) = phi_ts.sin_cos();
                    let rho_f = ell.a() * ell.msfn(sin_ts, cos_ts);
                    let y0 = def.y_0.unwrap_or(0.0) + s * rho_f;
                    if !y0.is_finite() {
                        return Err(ProjError::InvalidParameter(
                            "polar_stere_c y_0 overflowed to non-finite value".to_owned(),
                        ));
                    }
                    def.y_0 = Some(y0);
                }
                if (p.linear_unit_to_meter - 1.0).abs() > 1.0e-12 {
                    def.to_meter = Some(p.linear_unit_to_meter);
                } else {
                    def.units = Some("m".to_owned());
                }
                if def.axis.is_none()
                    && p.axes.len() >= 2
                    && p.axes[0].orientation == "NORTH"
                    && p.axes[1].orientation == "EAST"
                {
                    def.axis = Some("neu".to_owned());
                }
                Ok(def)
            }
        }
    }

    /// Construct a [`WktCrs`] from a [`Proj4Def`].
    pub fn from_proj4(def: &Proj4Def) -> Result<Self, ProjError> {
        let proj = def.proj.as_deref().ok_or_else(|| {
            ProjError::InvalidParameter("missing +proj in PROJ.4 definition".to_owned())
        })?;
        let ell = def.resolve_ellipsoid()?;
        let pm = def.resolve_pm()?;
        let has_shift = def.has_datum_shift(&ell);
        let helmert = if has_shift {
            def.resolve_helmert()?
        } else {
            HelmertParams::Identity
        };
        let lin_unit = def.resolve_linear_unit()?;
        let ell_name = ell.to_proj4_name().unwrap_or("unnamed").to_owned();
        let inv_f = if ell.is_sphere() { 0.0 } else { ell.rf() };
        let non_wgs84_target = ell != Ellipsoid::wgs84()
            || def
                .datum
                .as_deref()
                .is_some_and(|d| !d.eq_ignore_ascii_case("wgs84"));
        let towgs84 = if !helmert.is_identity() {
            Some(helmert)
        } else if def.towgs84.is_some() && has_shift && non_wgs84_target {
            Some(HelmertParams::Shift3 {
                dx: 0.0,
                dy: 0.0,
                dz: 0.0,
            })
        } else {
            None
        };
        let pm_name = pm.name().unwrap_or("unnamed").to_owned();
        let keep_datum_name = has_shift
            || (def
                .datum
                .as_deref()
                .is_some_and(|d| d.eq_ignore_ascii_case("wgs84"))
                && def.nadgrids.as_deref() != Some("@null")
                && ell == Ellipsoid::wgs84());
        let datum_name = if keep_datum_name {
            def.datum.clone().unwrap_or_else(|| "unknown".to_owned())
        } else {
            "unknown".to_owned()
        };

        if matches!(proj, "longlat" | "latlon") {
            let axes = if def.axis.as_deref() == Some("neu") {
                vec![
                    WktAxis {
                        name: "Latitude".to_owned(),
                        orientation: "NORTH".to_owned(),
                    },
                    WktAxis {
                        name: "Longitude".to_owned(),
                        orientation: "EAST".to_owned(),
                    },
                ]
            } else {
                vec![
                    WktAxis {
                        name: "Longitude".to_owned(),
                        orientation: "EAST".to_owned(),
                    },
                    WktAxis {
                        name: "Latitude".to_owned(),
                        orientation: "NORTH".to_owned(),
                    },
                ]
            };
            return Ok(Self::Geographic(WktGeogCrs {
                name: datum_name.clone(),
                datum_name,
                ellipsoid_name: ell_name,
                semi_major: ell.a(),
                inv_flattening: inv_f,
                towgs84,
                pm_name,
                pm_lon_deg: pm.lon_deg(),
                angular_unit_name: "degree".to_owned(),
                angular_unit_rad: DEG_TO_RAD,
                axes,
                authority: None,
            }));
        }

        if matches!(proj, "geocent" | "cart") {
            return Ok(Self::Geocentric(WktGeocentricCrs {
                name: "Geocentric".to_owned(),
                datum_name,
                ellipsoid_name: ell_name,
                semi_major: ell.a(),
                inv_flattening: inv_f,
                towgs84,
                pm_name,
                pm_lon_deg: pm.lon_deg(),
                linear_unit_name: lin_unit.name().unwrap_or("metre").to_owned(),
                linear_unit_to_meter: lin_unit.to_meter(),
                authority: None,
            }));
        }

        let base_geog = WktGeogCrs {
            name: datum_name.clone(),
            datum_name,
            ellipsoid_name: ell_name,
            semi_major: ell.a(),
            inv_flattening: inv_f,
            towgs84,
            pm_name,
            pm_lon_deg: pm.lon_deg(),
            angular_unit_name: "degree".to_owned(),
            angular_unit_rad: DEG_TO_RAD,
            axes: Vec::new(),
            authority: None,
        };

        let mut params = Vec::new();
        let method_name = wkt1_method_name(proj, def).to_owned();
        if proj == "utm" {
            let zone = def.zone.ok_or_else(|| {
                ProjError::InvalidParameter("UTM requires +zone=1..=60".to_owned())
            })?;
            params.push(WktParameter {
                name: "latitude_of_origin".to_owned(),
                value: 0.0,
            });
            params.push(WktParameter {
                name: "central_meridian".to_owned(),
                value: -183.0 + 6.0 * f64::from(zone),
            });
            params.push(WktParameter {
                name: "scale_factor".to_owned(),
                value: 0.9996,
            });
            params.push(WktParameter {
                name: "false_easting".to_owned(),
                value: 500_000.0,
            });
            params.push(WktParameter {
                name: "false_northing".to_owned(),
                value: if def.south { 10_000_000.0 } else { 0.0 },
            });
        } else {
            let is_omerc_2pt = proj == "omerc"
                && def.lat_1.is_some()
                && def.lon_1.is_some()
                && def.lat_2.is_some()
                && def.lon_2.is_some();
            if is_omerc_2pt {
                params.push(WktParameter {
                    name: "latitude_of_center".to_owned(),
                    value: def.lat_0.unwrap_or(0.0),
                });
                params.push(WktParameter {
                    name: "latitude_of_point_1".to_owned(),
                    value: def.lat_1.unwrap_or(0.0),
                });
                params.push(WktParameter {
                    name: "longitude_of_point_1".to_owned(),
                    value: def.lon_1.unwrap_or(0.0),
                });
                params.push(WktParameter {
                    name: "latitude_of_point_2".to_owned(),
                    value: def.lat_2.unwrap_or(0.0),
                });
                params.push(WktParameter {
                    name: "longitude_of_point_2".to_owned(),
                    value: def.lon_2.unwrap_or(0.0),
                });
            } else {
                if let Some(v) = def.lat_0 {
                    params.push(WktParameter {
                        name: "latitude_of_origin".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.lon_0 {
                    params.push(WktParameter {
                        name: "central_meridian".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.lonc {
                    params.push(WktParameter {
                        name: "longitude_of_center".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.lat_1 {
                    params.push(WktParameter {
                        name: "standard_parallel_1".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.lat_2 {
                    params.push(WktParameter {
                        name: "standard_parallel_2".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.lat_ts {
                    params.push(WktParameter {
                        name: "standard_parallel_1".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.alpha {
                    params.push(WktParameter {
                        name: "azimuth".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.azi {
                    params.push(WktParameter {
                        name: "azimuth".to_owned(),
                        value: v,
                    });
                }
                if let Some(v) = def.gamma {
                    params.push(WktParameter {
                        name: "rectified_grid_angle".to_owned(),
                        value: v,
                    });
                }
            }
            if let Some(v) = def.k_0 {
                params.push(WktParameter {
                    name: "scale_factor".to_owned(),
                    value: v,
                });
            }
            params.push(WktParameter {
                name: "false_easting".to_owned(),
                value: def.x_0.unwrap_or(0.0),
            });
            params.push(WktParameter {
                name: "false_northing".to_owned(),
                value: def.y_0.unwrap_or(0.0),
            });
        }

        let axes = if def.axis.as_deref() == Some("wsu") {
            vec![
                WktAxis {
                    name: "Westing".to_owned(),
                    orientation: "WEST".to_owned(),
                },
                WktAxis {
                    name: "Southing".to_owned(),
                    orientation: "SOUTH".to_owned(),
                },
            ]
        } else if def.axis.as_deref() == Some("neu") {
            vec![
                WktAxis {
                    name: "Northing".to_owned(),
                    orientation: "NORTH".to_owned(),
                },
                WktAxis {
                    name: "Easting".to_owned(),
                    orientation: "EAST".to_owned(),
                },
            ]
        } else {
            vec![
                WktAxis {
                    name: "Easting".to_owned(),
                    orientation: "EAST".to_owned(),
                },
                WktAxis {
                    name: "Northing".to_owned(),
                    orientation: "NORTH".to_owned(),
                },
            ]
        };

        Ok(Self::Projected(Box::new(WktProjCrs {
            name: "unnamed".to_owned(),
            base_geog,
            conversion_name: method_name.clone(),
            method_name,
            params,
            linear_unit_name: lin_unit.name().unwrap_or("metre").to_owned(),
            linear_unit_to_meter: lin_unit.to_meter(),
            axes,
            authority: None,
            extension_proj4: None,
        })))
    }
}

fn build_authority_node(auth: &WktAuthority, dialect: WktDialect) -> WktNode {
    match dialect {
        WktDialect::Wkt1Gdal => WktNode::new(
            "AUTHORITY",
            vec![
                WktArg::String(auth.authority.clone()),
                WktArg::String(auth.code.clone()),
            ],
        ),
        WktDialect::Wkt2_2015 | WktDialect::Wkt2_2019 => {
            let code_arg = match auth.code.parse::<f64>() {
                Ok(num) if num.is_finite() => WktArg::Number(num),
                _ => WktArg::String(auth.code.clone()),
            };
            WktNode::new("ID", vec![WktArg::String(auth.authority.clone()), code_arg])
        }
    }
}

fn build_geog_node(g: &WktGeogCrs, dialect: WktDialect, as_base: bool) -> WktNode {
    let sph_kw = match dialect {
        WktDialect::Wkt1Gdal => "SPHEROID",
        WktDialect::Wkt2_2015 | WktDialect::Wkt2_2019 => "ELLIPSOID",
    };
    let mut sph_args = vec![
        WktArg::String(g.ellipsoid_name.clone()),
        WktArg::Number(g.semi_major),
        WktArg::Number(g.inv_flattening),
    ];
    if !matches!(dialect, WktDialect::Wkt1Gdal) {
        sph_args.push(WktArg::Node(WktNode::new(
            "LENGTHUNIT",
            vec![WktArg::String("metre".to_owned()), WktArg::Number(1.0)],
        )));
    }
    let mut datum_args = vec![
        WktArg::String(g.datum_name.clone()),
        WktArg::Node(WktNode::new(sph_kw, sph_args)),
    ];
    if matches!(dialect, WktDialect::Wkt1Gdal)
        && let Some(ref tw) = g.towgs84
    {
        let vals = tw.to_towgs84();
        if !vals.is_empty() {
            datum_args.push(WktArg::Node(WktNode::new(
                "TOWGS84",
                vals.into_iter().map(WktArg::Number).collect(),
            )));
        }
    }
    let datum_node = WktNode::new("DATUM", datum_args);

    let pm_val = if matches!(dialect, WktDialect::Wkt1Gdal)
        || (g.angular_unit_rad - DEG_TO_RAD).abs() <= 1.0e-14
    {
        g.pm_lon_deg
    } else {
        g.pm_lon_deg * DEG_TO_RAD / g.angular_unit_rad
    };
    let mut pm_args = vec![WktArg::String(g.pm_name.clone()), WktArg::Number(pm_val)];
    if !matches!(dialect, WktDialect::Wkt1Gdal) {
        pm_args.push(WktArg::Node(WktNode::new(
            "ANGLEUNIT",
            vec![
                WktArg::String(g.angular_unit_name.clone()),
                WktArg::Number(g.angular_unit_rad),
            ],
        )));
    }
    let pm_node = WktNode::new("PRIMEM", pm_args);

    let root_kw = match (dialect, as_base) {
        (WktDialect::Wkt1Gdal, _) => "GEOGCS",
        (WktDialect::Wkt2_2015, false) => "GEODCRS",
        (WktDialect::Wkt2_2015, true) => "BASEGEODCRS",
        (WktDialect::Wkt2_2019, false) => "GEOGCRS",
        (WktDialect::Wkt2_2019, true) => "BASEGEOGCRS",
    };

    let mut args = vec![
        WktArg::String(g.name.clone()),
        WktArg::Node(datum_node),
        WktArg::Node(pm_node),
    ];
    let ang_unit_node = WktNode::new(
        if matches!(dialect, WktDialect::Wkt1Gdal) {
            "UNIT"
        } else {
            "ANGLEUNIT"
        },
        vec![
            WktArg::String(g.angular_unit_name.clone()),
            WktArg::Number(g.angular_unit_rad),
        ],
    );
    if matches!(dialect, WktDialect::Wkt1Gdal) {
        args.push(WktArg::Node(ang_unit_node.clone()));
    }
    if !as_base {
        if matches!(dialect, WktDialect::Wkt1Gdal) {
            for ax in &g.axes {
                args.push(WktArg::Node(WktNode::new(
                    "AXIS",
                    vec![
                        WktArg::String(ax.name.clone()),
                        WktArg::Ident(ax.orientation.clone()),
                    ],
                )));
            }
        } else {
            args.push(WktArg::Node(WktNode::new(
                "CS",
                vec![WktArg::Ident("ellipsoidal".to_owned()), WktArg::Number(2.0)],
            )));
            let default_axes = [
                WktAxis {
                    name: "Longitude".to_owned(),
                    orientation: "EAST".to_owned(),
                },
                WktAxis {
                    name: "Latitude".to_owned(),
                    orientation: "NORTH".to_owned(),
                },
            ];
            let axes_slice: &[WktAxis] = if g.axes.is_empty() {
                &default_axes
            } else {
                &g.axes
            };
            for (axis_num, ax) in (1_u32..).zip(axes_slice) {
                args.push(WktArg::Node(WktNode::new(
                    "AXIS",
                    vec![
                        WktArg::String(ax.name.clone()),
                        WktArg::Ident(ax.orientation.to_ascii_lowercase()),
                        WktArg::Node(WktNode::new(
                            "ORDER",
                            vec![WktArg::Number(f64::from(axis_num))],
                        )),
                    ],
                )));
            }
            args.push(WktArg::Node(ang_unit_node));
        }
        if let Some(ref auth) = g.authority {
            args.push(WktArg::Node(build_authority_node(auth, dialect)));
        }
    }
    WktNode::new(root_kw, args)
}

fn wkt1_param_value(name: &str, canonical: f64, ang_factor: f64, lin_factor: f64) -> f64 {
    if is_angular_param(name) {
        canonical / ang_factor
    } else if is_linear_param(name) {
        canonical / lin_factor
    } else {
        canonical
    }
}

fn canonical_method_tag(
    p: &WktProjCrs,
    has_polar_lat_ts: bool,
    is_omerc_2pt: bool,
) -> &'static str {
    match normalize_method_key(&p.method_name).as_str() {
        "transverse_mercator" => "tmerc",
        "transverse_mercator_south_orientated" | "transverse_mercator_south_oriented" => "tmerc_so",
        "mercator_1sp" | "mercator_variant_a" => "merc_1sp",
        "mercator_2sp" | "mercator_variant_b" => "merc_2sp",
        "mercator" => {
            if p.params.iter().any(|pr| {
                matches!(
                    normalize_method_key(&pr.name).as_str(),
                    "standard_parallel_1" | "latitude_of_1st_standard_parallel"
                )
            }) {
                "merc_2sp"
            } else {
                "merc_1sp"
            }
        }
        "popular_visualisation_pseudo_mercator" | "mercator_auxiliary_sphere" | "webmerc" => {
            "webmerc"
        }
        "hotine_oblique_mercator" | "hotine_oblique_mercator_variant_a" | "oblique_mercator" => {
            if is_omerc_2pt {
                "omerc_2pt"
            } else {
                "omerc_a"
            }
        }
        "hotine_oblique_mercator_azimuth_center" | "hotine_oblique_mercator_variant_b" => {
            if is_omerc_2pt {
                "omerc_2pt"
            } else {
                "omerc_b"
            }
        }
        "hotine_oblique_mercator_two_point_natural_origin" => "omerc_2pt",
        "laborde_oblique_mercator" => "labrd",
        "swiss_oblique_cylindrical" => "somerc",
        "lambert_conic_conformal_2sp_belgium" | "lambert_conformal_conic_2sp_belgium" => {
            "lcc_belgium"
        }
        "lambert_conformal_conic_1sp" | "lambert_conic_conformal_1sp" => "lcc_1sp",
        "lambert_conformal_conic_2sp"
        | "lambert_conic_conformal_2sp"
        | "lambert_conformal_conic" => "lcc_2sp",
        "lambert_azimuthal_equal_area" => "laea",
        "albers_conic_equal_area" | "albers_equal_area" => "aea",
        "cylindrical_equal_area"
        | "lambert_cylindrical_equal_area"
        | "lambert_cylindrical_equal_area_spherical" => "cea",
        "polar_stereographic_variant_c" => "polar_c",
        "polar_stereographic"
        | "polar_stereographic_variant_a"
        | "polar_stereographic_variant_b" => {
            if has_polar_lat_ts {
                "polar_b"
            } else {
                "polar_a"
            }
        }
        "stereographic" => "stere",
        "oblique_stereographic" => "sterea",
        "equirectangular" | "equidistant_cylindrical" => "eqc",
        "cassini_soldner" => "cass",
        "polyconic" | "american_polyconic" => "poly",
        "equidistant_conic" => "eqdc",
        "miller_cylindrical" => "mill",
        "azimuthal_equidistant" => "aeqd",
        "orthographic" => "ortho",
        "gnomonic" => "gnom",
        "sinusoidal" => "sinu",
        "robinson" => "robin",
        "mollweide" => "moll",
        "eckert_iv" => "eck4",
        "eckert_vi" => "eck6",
        "new_zealand_map_grid" => "nzmg",
        "van_der_grinten" | "vandergrinten" => "vandg",
        "alaska_conformal" | "modified_stereographic_of_alaska" | "proj_alsk" => "alsk",
        _ => "unknown",
    }
}

fn wkt1_export_method_name(tag: &str, fallback: &str) -> String {
    match tag {
        "tmerc" => "Transverse_Mercator".to_owned(),
        "tmerc_so" => "Transverse_Mercator_South_Orientated".to_owned(),
        "merc_1sp" => "Mercator_1SP".to_owned(),
        "merc_2sp" => "Mercator_2SP".to_owned(),
        "omerc_a" => "Hotine_Oblique_Mercator".to_owned(),
        "omerc_b" | "somerc" => "Hotine_Oblique_Mercator_Azimuth_Center".to_owned(),
        "omerc_2pt" => "Hotine_Oblique_Mercator_Two_Point_Natural_Origin".to_owned(),
        "labrd" => "Laborde_Oblique_Mercator".to_owned(),
        "lcc_1sp" => "Lambert_Conformal_Conic_1SP".to_owned(),
        "lcc_2sp" => "Lambert_Conformal_Conic_2SP".to_owned(),
        "lcc_belgium" => "Lambert_Conformal_Conic_2SP_Belgium".to_owned(),
        "laea" => "Lambert_Azimuthal_Equal_Area".to_owned(),
        "aea" => "Albers_Conic_Equal_Area".to_owned(),
        "cea" => "Cylindrical_Equal_Area".to_owned(),
        "polar_a" | "polar_b" | "polar_c" => "Polar_Stereographic".to_owned(),
        "stere" => "Stereographic".to_owned(),
        "sterea" => "Oblique_Stereographic".to_owned(),
        "eqc" => "Equirectangular".to_owned(),
        "cass" => "Cassini_Soldner".to_owned(),
        "poly" => "Polyconic".to_owned(),
        "eqdc" => "Equidistant_Conic".to_owned(),
        "mill" => "Miller_Cylindrical".to_owned(),
        "aeqd" => "Azimuthal_Equidistant".to_owned(),
        "ortho" => "Orthographic".to_owned(),
        "gnom" => "Gnomonic".to_owned(),
        "sinu" => "Sinusoidal".to_owned(),
        "robin" => "Robinson".to_owned(),
        "moll" => "Mollweide".to_owned(),
        "eck4" => "Eckert_IV".to_owned(),
        "eck6" => "Eckert_VI".to_owned(),
        "nzmg" => "New_Zealand_Map_Grid".to_owned(),
        "vandg" => "VanDerGrinten".to_owned(),
        _ => fallback.to_owned(),
    }
}

fn wkt1_param_name<'a>(tag: &str, raw_name: &'a str) -> &'a str {
    let use_center = matches!(
        tag,
        "aea"
            | "eqdc"
            | "laea"
            | "aeqd"
            | "ortho"
            | "gnom"
            | "omerc_a"
            | "omerc_b"
            | "omerc_2pt"
            | "somerc"
            | "labrd"
    );
    match normalize_method_key(raw_name).as_str() {
        "latitude_of_origin"
        | "latitude_of_natural_origin"
        | "latitude_of_false_origin"
        | "latitude_of_projection_centre"
        | "latitude_of_center" => {
            if use_center {
                "latitude_of_center"
            } else {
                "latitude_of_origin"
            }
        }
        "central_meridian"
        | "longitude_of_origin"
        | "longitude_of_natural_origin"
        | "longitude_of_false_origin"
        | "longitude_of_projection_centre"
        | "longitude_of_center" => {
            if use_center {
                "longitude_of_center"
            } else {
                "central_meridian"
            }
        }
        "standard_parallel_1" | "latitude_of_1st_standard_parallel" => "standard_parallel_1",
        "standard_parallel_2" | "latitude_of_2nd_standard_parallel" => "standard_parallel_2",
        "scale_factor"
        | "scale_factor_at_natural_origin"
        | "scale_factor_at_projection_centre"
        | "scale_factor_on_initial_line" => "scale_factor",
        "false_easting" | "easting_at_false_origin" | "easting_at_projection_centre" => {
            "false_easting"
        }
        "false_northing" | "northing_at_false_origin" | "northing_at_projection_centre" => {
            "false_northing"
        }
        "azimuth" | "azimuth_at_projection_centre" | "azimuth_of_initial_line" => "azimuth",
        "rectified_grid_angle" | "angle_from_rectified_to_skew_grid" => "rectified_grid_angle",
        "latitude_of_point_1" | "latitude_of_1st_point" => "latitude_of_point_1",
        "longitude_of_point_1" | "longitude_of_1st_point" => "longitude_of_point_1",
        "latitude_of_point_2" | "latitude_of_2nd_point" => "latitude_of_point_2",
        "longitude_of_point_2" | "longitude_of_2nd_point" => "longitude_of_point_2",
        _ => raw_name,
    }
}

fn wkt2_method_name(tag: &str, fallback: &str) -> String {
    match tag {
        "tmerc" => "Transverse Mercator".to_owned(),
        "tmerc_so" => "Transverse Mercator (South Orientated)".to_owned(),
        "merc_1sp" => "Mercator (variant A)".to_owned(),
        "merc_2sp" => "Mercator (variant B)".to_owned(),
        "webmerc" => "Popular Visualisation Pseudo Mercator".to_owned(),
        "omerc_a" => "Hotine Oblique Mercator (variant A)".to_owned(),
        "omerc_b" | "somerc" => "Hotine Oblique Mercator (variant B)".to_owned(),
        "omerc_2pt" => "Hotine Oblique Mercator Two Point Natural Origin".to_owned(),
        "labrd" => "Laborde Oblique Mercator".to_owned(),
        "lcc_1sp" => "Lambert Conic Conformal (1SP)".to_owned(),
        "lcc_2sp" => "Lambert Conic Conformal (2SP)".to_owned(),
        "lcc_belgium" => "Lambert Conic Conformal (2SP Belgium)".to_owned(),
        "laea" => "Lambert Azimuthal Equal Area".to_owned(),
        "aea" => "Albers Equal Area".to_owned(),
        "cea" => "Lambert Cylindrical Equal Area".to_owned(),
        "polar_a" => "Polar Stereographic (variant A)".to_owned(),
        "polar_b" => "Polar Stereographic (variant B)".to_owned(),
        "polar_c" => "Polar Stereographic (variant C)".to_owned(),
        "stere" => "Stereographic".to_owned(),
        "sterea" => "Oblique Stereographic".to_owned(),
        "eqc" => "Equidistant Cylindrical".to_owned(),
        "cass" => "Cassini-Soldner".to_owned(),
        "poly" => "American Polyconic".to_owned(),
        "eqdc" => "Equidistant Conic".to_owned(),
        "mill" => "Miller Cylindrical".to_owned(),
        "aeqd" => "Azimuthal Equidistant".to_owned(),
        "ortho" => "Orthographic".to_owned(),
        "gnom" => "Gnomonic".to_owned(),
        "sinu" => "Sinusoidal".to_owned(),
        "robin" => "Robinson".to_owned(),
        "moll" => "Mollweide".to_owned(),
        "eck4" => "Eckert IV".to_owned(),
        "eck6" => "Eckert VI".to_owned(),
        "nzmg" => "New Zealand Map Grid".to_owned(),
        "vandg" => "Van Der Grinten".to_owned(),
        "alsk" => "PROJ alsk".to_owned(),
        _ => fallback.replace('_', " "),
    }
}

fn wkt2_param_name(tag: &str, param_key: &str) -> Option<&'static str> {
    match tag {
        "polar_b" | "polar_c" => match param_key {
            "standard_parallel_1" | "latitude_of_standard_parallel" | "latitude_of_origin" => {
                Some("Latitude of standard parallel")
            }
            "central_meridian" | "longitude_of_origin" => Some("Longitude of origin"),
            "false_easting" | "easting_at_false_origin" => Some(if tag == "polar_c" {
                "Easting at false origin"
            } else {
                "False easting"
            }),
            "false_northing" | "northing_at_false_origin" => Some(if tag == "polar_c" {
                "Northing at false origin"
            } else {
                "False northing"
            }),
            _ => None,
        },
        "polar_a" => match param_key {
            "latitude_of_origin" | "latitude_of_natural_origin" => {
                Some("Latitude of natural origin")
            }
            "central_meridian" | "longitude_of_origin" | "longitude_of_natural_origin" => {
                Some("Longitude of origin")
            }
            "scale_factor" | "scale_factor_at_natural_origin" => {
                Some("Scale factor at natural origin")
            }
            "false_easting" => Some("False easting"),
            "false_northing" => Some("False northing"),
            _ => None,
        },
        "omerc_a" | "omerc_b" | "omerc_2pt" | "labrd" | "somerc" => match param_key {
            "latitude_of_origin" | "latitude_of_center" | "latitude_of_projection_centre" => {
                Some("Latitude of projection centre")
            }
            "central_meridian" | "longitude_of_center" | "longitude_of_projection_centre" => {
                Some("Longitude of projection centre")
            }
            "latitude_of_point_1" | "latitude_of_1st_point" => Some("Latitude of 1st point"),
            "longitude_of_point_1" | "longitude_of_1st_point" => Some("Longitude of 1st point"),
            "latitude_of_point_2" | "latitude_of_2nd_point" => Some("Latitude of 2nd point"),
            "longitude_of_point_2" | "longitude_of_2nd_point" => Some("Longitude of 2nd point"),
            "azimuth" | "azimuth_at_projection_centre" | "azimuth_of_initial_line" => {
                Some("Azimuth at projection centre")
            }
            "rectified_grid_angle" | "angle_from_rectified_to_skew_grid" => {
                Some("Angle from Rectified to Skew Grid")
            }
            "scale_factor"
            | "scale_factor_at_projection_centre"
            | "scale_factor_on_initial_line" => Some("Scale factor at projection centre"),
            "false_easting" | "easting_at_projection_centre" => Some(if tag == "omerc_a" {
                "False easting"
            } else {
                "Easting at projection centre"
            }),
            "false_northing" | "northing_at_projection_centre" => Some(if tag == "omerc_a" {
                "False northing"
            } else {
                "Northing at projection centre"
            }),
            _ => None,
        },
        "lcc_2sp" | "lcc_belgium" | "aea" | "eqdc" => match param_key {
            "latitude_of_origin" | "latitude_of_false_origin" | "latitude_of_center" => {
                Some("Latitude of false origin")
            }
            "central_meridian" | "longitude_of_false_origin" | "longitude_of_center" => {
                Some("Longitude of false origin")
            }
            "standard_parallel_1" | "latitude_of_1st_standard_parallel" => {
                Some("Latitude of 1st standard parallel")
            }
            "standard_parallel_2" | "latitude_of_2nd_standard_parallel" => {
                Some("Latitude of 2nd standard parallel")
            }
            "false_easting" | "easting_at_false_origin" => Some("Easting at false origin"),
            "false_northing" | "northing_at_false_origin" => Some("Northing at false origin"),
            _ => None,
        },
        "alsk" => match param_key {
            "false_easting" | "x_0" => Some("x_0"),
            "false_northing" | "y_0" => Some("y_0"),
            _ => None,
        },
        _ => match param_key {
            "latitude_of_origin" | "latitude_of_natural_origin" | "latitude_of_center" => {
                if matches!(tag, "merc_2sp" | "cea") {
                    None
                } else {
                    Some("Latitude of natural origin")
                }
            }
            "standard_parallel_1" | "latitude_of_1st_standard_parallel" => {
                Some("Latitude of 1st standard parallel")
            }
            "central_meridian"
            | "longitude_of_natural_origin"
            | "longitude_of_center"
            | "longitude_of_origin" => Some("Longitude of natural origin"),
            "scale_factor" | "scale_factor_at_natural_origin" => {
                if matches!(
                    tag,
                    "tmerc" | "tmerc_so" | "merc_1sp" | "lcc_1sp" | "stere" | "sterea"
                ) {
                    Some("Scale factor at natural origin")
                } else {
                    None
                }
            }
            "false_easting" => Some("False easting"),
            "false_northing" => Some("False northing"),
            _ => None,
        },
    }
}

fn wkt2_param_unit_node(emitted_name: &str) -> WktNode {
    if is_angular_param(emitted_name) {
        WktNode::new(
            "ANGLEUNIT",
            vec![
                WktArg::String("degree".to_owned()),
                WktArg::Number(DEG_TO_RAD),
            ],
        )
    } else if emitted_name.to_ascii_lowercase().contains("scale") {
        WktNode::new(
            "SCALEUNIT",
            vec![WktArg::String("unity".to_owned()), WktArg::Number(1.0)],
        )
    } else {
        WktNode::new(
            "LENGTHUNIT",
            vec![WktArg::String("metre".to_owned()), WktArg::Number(1.0)],
        )
    }
}

fn build_proj_node(p: &WktProjCrs, dialect: WktDialect) -> WktNode {
    let is_polar = normalize_method_key(&p.method_name).starts_with("polar_stereographic");
    let has_polar_std_parallel = is_polar
        && p.params.iter().any(|pr| {
            matches!(
                normalize_method_key(&pr.name).as_str(),
                "standard_parallel_1" | "latitude_of_standard_parallel"
            )
        });
    let polar_lat_ts = if is_polar {
        p.params
            .iter()
            .find_map(|pr| {
                matches!(
                    normalize_method_key(&pr.name).as_str(),
                    "standard_parallel_1" | "latitude_of_standard_parallel"
                )
                .then_some(pr.value)
            })
            .or_else(|| {
                p.params.iter().find_map(|pr| {
                    (normalize_method_key(&pr.name) == "latitude_of_origin"
                        && (pr.value.abs() - 90.0).abs() > 1.0e-7)
                        .then_some(pr.value)
                })
            })
    } else {
        None
    };
    let is_omerc_2pt = p.params.iter().any(|pr| {
        matches!(
            normalize_method_key(&pr.name).as_str(),
            "latitude_of_point_1" | "latitude_of_1st_point"
        )
    });
    match dialect {
        WktDialect::Wkt1Gdal => {
            let ang_factor = if (p.base_geog.angular_unit_rad - DEG_TO_RAD).abs() <= 1.0e-14 {
                1.0
            } else {
                p.base_geog.angular_unit_rad / DEG_TO_RAD
            };
            let lin_factor = if (p.linear_unit_to_meter - 1.0).abs() <= 1.0e-14 {
                1.0
            } else {
                p.linear_unit_to_meter
            };
            let tag = canonical_method_tag(p, polar_lat_ts.is_some(), is_omerc_2pt);
            let wkt1_method = wkt1_export_method_name(tag, &p.method_name);
            let mut args = vec![
                WktArg::String(p.name.clone()),
                WktArg::Node(build_geog_node(&p.base_geog, dialect, true)),
                WktArg::Node(WktNode::new(
                    "PROJECTION",
                    vec![WktArg::String(wkt1_method)],
                )),
            ];
            let has_lat_origin = p
                .params
                .iter()
                .any(|pr| normalize_method_key(&pr.name) == "latitude_of_origin");
            let mut emitted_polar_lat = false;
            for param in &p.params {
                if let Some(ts) = polar_lat_ts {
                    let pkey = normalize_method_key(&param.name);
                    if pkey == "latitude_of_origin" {
                        args.push(WktArg::Node(WktNode::new(
                            "PARAMETER",
                            vec![
                                WktArg::String("latitude_of_origin".to_owned()),
                                WktArg::Number(ts / ang_factor),
                            ],
                        )));
                        emitted_polar_lat = true;
                        continue;
                    }
                    if matches!(
                        pkey.as_str(),
                        "standard_parallel_1" | "latitude_of_standard_parallel"
                    ) {
                        if !has_lat_origin && !emitted_polar_lat {
                            args.push(WktArg::Node(WktNode::new(
                                "PARAMETER",
                                vec![
                                    WktArg::String("latitude_of_origin".to_owned()),
                                    WktArg::Number(ts / ang_factor),
                                ],
                            )));
                            emitted_polar_lat = true;
                        }
                        continue;
                    }
                }
                if p.method_name == "Swiss_Oblique_Cylindrical" {
                    let mapped_name = match param.name.as_str() {
                        "latitude_of_origin" => "latitude_of_center",
                        "central_meridian" => "longitude_of_center",
                        other => other,
                    };
                    args.push(WktArg::Node(WktNode::new(
                        "PARAMETER",
                        vec![
                            WktArg::String(mapped_name.to_owned()),
                            WktArg::Number(wkt1_param_value(
                                mapped_name,
                                param.value,
                                ang_factor,
                                lin_factor,
                            )),
                        ],
                    )));
                    if param.name == "central_meridian" {
                        args.push(WktArg::Node(WktNode::new(
                            "PARAMETER",
                            vec![
                                WktArg::String("azimuth".to_owned()),
                                WktArg::Number(90.0 / ang_factor),
                            ],
                        )));
                        args.push(WktArg::Node(WktNode::new(
                            "PARAMETER",
                            vec![
                                WktArg::String("rectified_grid_angle".to_owned()),
                                WktArg::Number(90.0 / ang_factor),
                            ],
                        )));
                    }
                    continue;
                }
                let mapped_name = wkt1_param_name(tag, &param.name);
                args.push(WktArg::Node(WktNode::new(
                    "PARAMETER",
                    vec![
                        WktArg::String(mapped_name.to_owned()),
                        WktArg::Number(wkt1_param_value(
                            mapped_name,
                            param.value,
                            ang_factor,
                            lin_factor,
                        )),
                    ],
                )));
            }
            args.push(WktArg::Node(WktNode::new(
                "UNIT",
                vec![
                    WktArg::String(p.linear_unit_name.clone()),
                    WktArg::Number(p.linear_unit_to_meter),
                ],
            )));
            for ax in &p.axes {
                args.push(WktArg::Node(WktNode::new(
                    "AXIS",
                    vec![
                        WktArg::String(ax.name.clone()),
                        WktArg::Ident(ax.orientation.clone()),
                    ],
                )));
            }
            if let Some(ref auth) = p.authority {
                args.push(WktArg::Node(build_authority_node(auth, dialect)));
            }
            WktNode::new("PROJCS", args)
        }
        WktDialect::Wkt2_2015 | WktDialect::Wkt2_2019 => {
            let tag = canonical_method_tag(p, polar_lat_ts.is_some(), is_omerc_2pt);
            let method_str = wkt2_method_name(tag, &p.method_name);
            let mut conv_args = vec![
                WktArg::String(p.conversion_name.clone()),
                WktArg::Node(WktNode::new("METHOD", vec![WktArg::String(method_str)])),
            ];
            for param in &p.params {
                let norm_key = normalize_method_key(&param.name);
                if tag == "polar_b" && has_polar_std_parallel && norm_key == "latitude_of_origin" {
                    continue;
                }
                let emitted_name = if tag == "unknown" {
                    param.name.replace('_', " ")
                } else if let Some(mapped) = wkt2_param_name(tag, &norm_key) {
                    mapped.to_owned()
                } else {
                    continue;
                };
                let unit_node = wkt2_param_unit_node(&emitted_name);
                conv_args.push(WktArg::Node(WktNode::new(
                    "PARAMETER",
                    vec![
                        WktArg::String(emitted_name),
                        WktArg::Number(param.value),
                        WktArg::Node(unit_node),
                    ],
                )));
                if tag == "somerc" && norm_key == "central_meridian" {
                    for extra in [
                        "Azimuth at projection centre",
                        "Angle from Rectified to Skew Grid",
                    ] {
                        conv_args.push(WktArg::Node(WktNode::new(
                            "PARAMETER",
                            vec![
                                WktArg::String(extra.to_owned()),
                                WktArg::Number(90.0),
                                WktArg::Node(wkt2_param_unit_node(extra)),
                            ],
                        )));
                    }
                }
            }
            let mut args = vec![
                WktArg::String(p.name.clone()),
                WktArg::Node(build_geog_node(&p.base_geog, dialect, true)),
                WktArg::Node(WktNode::new("CONVERSION", conv_args)),
                WktArg::Node(WktNode::new(
                    "CS",
                    vec![WktArg::Ident("Cartesian".to_owned()), WktArg::Number(2.0)],
                )),
            ];
            let default_axes = [
                WktAxis {
                    name: "Easting".to_owned(),
                    orientation: "EAST".to_owned(),
                },
                WktAxis {
                    name: "Northing".to_owned(),
                    orientation: "NORTH".to_owned(),
                },
            ];
            let axes_slice: &[WktAxis] = if p.axes.is_empty() {
                &default_axes
            } else {
                &p.axes
            };
            for (axis_num, ax) in (1_u32..).zip(axes_slice) {
                args.push(WktArg::Node(WktNode::new(
                    "AXIS",
                    vec![
                        WktArg::String(ax.name.clone()),
                        WktArg::Ident(ax.orientation.to_ascii_lowercase()),
                        WktArg::Node(WktNode::new(
                            "ORDER",
                            vec![WktArg::Number(f64::from(axis_num))],
                        )),
                        WktArg::Node(WktNode::new(
                            "LENGTHUNIT",
                            vec![
                                WktArg::String(p.linear_unit_name.clone()),
                                WktArg::Number(p.linear_unit_to_meter),
                            ],
                        )),
                    ],
                )));
            }
            if let Some(ref auth) = p.authority {
                args.push(WktArg::Node(build_authority_node(auth, dialect)));
            }
            WktNode::new("PROJCRS", args)
        }
    }
}

fn build_geocentric_node(gc: &WktGeocentricCrs, dialect: WktDialect) -> WktNode {
    let is_wkt1 = matches!(dialect, WktDialect::Wkt1Gdal);
    let sph_kw = if is_wkt1 { "SPHEROID" } else { "ELLIPSOID" };
    let mut sph_args = vec![
        WktArg::String(gc.ellipsoid_name.clone()),
        WktArg::Number(gc.semi_major),
        WktArg::Number(gc.inv_flattening),
    ];
    if !is_wkt1 {
        sph_args.push(WktArg::Node(WktNode::new(
            "LENGTHUNIT",
            vec![WktArg::String("metre".to_owned()), WktArg::Number(1.0)],
        )));
    }
    let mut datum_args = vec![
        WktArg::String(gc.datum_name.clone()),
        WktArg::Node(WktNode::new(sph_kw, sph_args)),
    ];
    if is_wkt1 && let Some(ref tw) = gc.towgs84 {
        let vals = tw.to_towgs84();
        if !vals.is_empty() {
            datum_args.push(WktArg::Node(WktNode::new(
                "TOWGS84",
                vals.into_iter().map(WktArg::Number).collect(),
            )));
        }
    }
    let mut pm_args = vec![
        WktArg::String(gc.pm_name.clone()),
        WktArg::Number(gc.pm_lon_deg),
    ];
    if !is_wkt1 {
        pm_args.push(WktArg::Node(WktNode::new(
            "ANGLEUNIT",
            vec![
                WktArg::String("degree".to_owned()),
                WktArg::Number(DEG_TO_RAD),
            ],
        )));
    }
    let mut args = vec![
        WktArg::String(gc.name.clone()),
        WktArg::Node(WktNode::new("DATUM", datum_args)),
        WktArg::Node(WktNode::new("PRIMEM", pm_args)),
    ];
    let unit_node = WktNode::new(
        if is_wkt1 { "UNIT" } else { "LENGTHUNIT" },
        vec![
            WktArg::String(gc.linear_unit_name.clone()),
            WktArg::Number(gc.linear_unit_to_meter),
        ],
    );
    if is_wkt1 {
        args.push(WktArg::Node(unit_node));
    } else {
        args.push(WktArg::Node(WktNode::new(
            "CS",
            vec![WktArg::Ident("Cartesian".to_owned()), WktArg::Number(3.0)],
        )));
        for (order, (label, dir)) in (1_u32..).zip([
            ("(X)", "geocentricX"),
            ("(Y)", "geocentricY"),
            ("(Z)", "geocentricZ"),
        ]) {
            args.push(WktArg::Node(WktNode::new(
                "AXIS",
                vec![
                    WktArg::String(label.to_owned()),
                    WktArg::Ident(dir.to_owned()),
                    WktArg::Node(WktNode::new(
                        "ORDER",
                        vec![WktArg::Number(f64::from(order))],
                    )),
                ],
            )));
        }
        args.push(WktArg::Node(unit_node));
    }
    if let Some(ref auth) = gc.authority {
        args.push(WktArg::Node(build_authority_node(auth, dialect)));
    }
    WktNode::new(if is_wkt1 { "GEOCCS" } else { "GEODCRS" }, args)
}
