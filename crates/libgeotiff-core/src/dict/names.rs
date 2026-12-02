// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `GeoTIFF` 1.0 and OGC `GeoTIFF` 1.1 symbolic name/code dictionaries.

use std::borrow::Cow;

use super::codes::{
    COMMON_VALUE_INFO, COORD_TRANS_VALUES, ELLIPSOID_VALUES, GEO_UNITS_VALUES,
    GEODETIC_DATUM_VALUES, GEOGRAPHIC_VALUES, GeoTiffVersion, KEY_INFO_V10, KEY_INFO_V11,
    MODEL_TYPE_VALUES, PCS_TYPE_VALUES, PRIME_MERIDIAN_VALUES, PROJECTION_VALUES,
    RASTER_TYPE_VALUES, TAG_INFO, TYPE_INFO, VDATUM_VALUES, VERT_CS_TYPE_VALUES, key_ids,
};

/// EPSG database lookup categories queried by [`value_name_ex`] when resolving
/// codes absent from static `GeoTIFF` 1.0 tables or under OGC `GeoTIFF` 1.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EpsgDomain {
    /// Projected, geographic, or vertical CRS (`EPSG` CRS table).
    Crs,
    /// Geodetic or vertical datum (`EPSG` datum table).
    Datum,
    /// Prime meridian (`EPSG` prime meridian table).
    PrimeMeridian,
    /// Reference ellipsoid (`EPSG` ellipsoid table).
    Ellipsoid,
    /// Linear or angular unit of measure (`EPSG` unit of measure table).
    UnitOfMeasure,
    /// Coordinate operation / projection (`EPSG` coordinate operation table).
    CoordinateOperation,
}

/// Optional resolver callback providing EPSG human-readable names for [`value_name_ex`].
pub trait EpsgNameResolver {
    /// Return the official EPSG name for `(domain, code)` if known.
    fn resolve_epsg_name(&self, domain: EpsgDomain, code: i32) -> Option<String>;
}

impl<F> EpsgNameResolver for F
where
    F: Fn(EpsgDomain, i32) -> Option<String>,
{
    fn resolve_epsg_name(&self, domain: EpsgDomain, code: i32) -> Option<String> {
        self(domain, code)
    }
}

fn find_name_in_table(table: &'static [(i32, &'static str)], code: i32) -> Option<&'static str> {
    table
        .iter()
        .find_map(|&(entry_code, name)| (entry_code == code).then_some(name))
}

fn find_code_in_table(table: &[(i32, &str)], name: &str) -> Option<i32> {
    table
        .iter()
        .find_map(|&(entry_code, entry_name)| (entry_name == name).then_some(entry_code))
}

fn parse_unknown_or_code(name: &str) -> Option<i32> {
    let rest = name
        .strip_prefix("Unknown-")
        .or_else(|| name.strip_prefix("Code-"))?;
    let trimmed = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let (sign, digits_part) = if let Some(after) = trimmed.strip_prefix('-') {
        (true, after)
    } else if let Some(after) = trimmed.strip_prefix('+') {
        (false, after)
    } else {
        (false, trimmed)
    };
    let digit_len = digits_part.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return None;
    }
    let digits = &digits_part[..digit_len];
    if sign {
        let with_sign = format!("-{digits}");
        with_sign.parse::<i32>().ok()
    } else {
        digits.parse::<i32>().ok()
    }
}

fn value_table_for_key(key: u16) -> &'static [(i32, &'static str)] {
    match key {
        key_ids::GTModelTypeGeoKey => MODEL_TYPE_VALUES,
        key_ids::GTRasterTypeGeoKey => RASTER_TYPE_VALUES,
        key_ids::GeogLinearUnitsGeoKey
        | key_ids::GeogAngularUnitsGeoKey
        | key_ids::GeogAzimuthUnitsGeoKey
        | key_ids::ProjLinearUnitsGeoKey
        | key_ids::VerticalUnitsGeoKey => GEO_UNITS_VALUES,
        key_ids::GeographicTypeGeoKey => GEOGRAPHIC_VALUES,
        key_ids::GeogGeodeticDatumGeoKey => GEODETIC_DATUM_VALUES,
        key_ids::GeogEllipsoidGeoKey => ELLIPSOID_VALUES,
        key_ids::GeogPrimeMeridianGeoKey => PRIME_MERIDIAN_VALUES,
        key_ids::ProjectedCSTypeGeoKey => PCS_TYPE_VALUES,
        key_ids::ProjectionGeoKey => PROJECTION_VALUES,
        key_ids::ProjCoordTransGeoKey => COORD_TRANS_VALUES,
        key_ids::VerticalCSTypeGeoKey => VERT_CS_TYPE_VALUES,
        key_ids::VerticalDatumGeoKey => VDATUM_VALUES,
        _ => COMMON_VALUE_INFO,
    }
}

/// Return the [`EpsgDomain`] associated with `key`, if `key` accepts EPSG codes.
#[must_use]
pub const fn epsg_domain_for_key(key: u16) -> Option<EpsgDomain> {
    match key {
        key_ids::GeographicTypeGeoKey
        | key_ids::ProjectedCSTypeGeoKey
        | key_ids::VerticalCSTypeGeoKey => Some(EpsgDomain::Crs),
        key_ids::GeogGeodeticDatumGeoKey | key_ids::VerticalDatumGeoKey => Some(EpsgDomain::Datum),
        key_ids::GeogPrimeMeridianGeoKey => Some(EpsgDomain::PrimeMeridian),
        key_ids::GeogEllipsoidGeoKey => Some(EpsgDomain::Ellipsoid),
        key_ids::GeogLinearUnitsGeoKey
        | key_ids::GeogAngularUnitsGeoKey
        | key_ids::GeogAzimuthUnitsGeoKey
        | key_ids::ProjLinearUnitsGeoKey
        | key_ids::VerticalUnitsGeoKey => Some(EpsgDomain::UnitOfMeasure),
        key_ids::ProjectionGeoKey => Some(EpsgDomain::CoordinateOperation),
        _ => None,
    }
}

/// Return the `GeoTIFF` 1.0 symbolic key name for `key`, or `"Unknown-<key>"` (`GTIFKeyName`).
#[must_use]
pub fn key_name(key: u16) -> Cow<'static, str> {
    if let Some(name) = find_name_in_table(KEY_INFO_V10, i32::from(key)) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("Unknown-{key}"))
    }
}

/// Return the version-aware symbolic key name for `key`, or `"Unknown-<key>"` (`GTIFKeyNameEx`).
#[must_use]
pub fn key_name_ex(version: GeoTiffVersion, key: u16) -> Cow<'static, str> {
    let table = if version.is_v1_1() {
        KEY_INFO_V11
    } else {
        KEY_INFO_V10
    };
    if let Some(name) = find_name_in_table(table, i32::from(key)) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("Unknown-{key}"))
    }
}

/// Return the `GeoTIFF` 1.0 symbolic value name for `(key, value)`, or `"Unknown-<value>"`
/// (`GTIFValueName`).
#[must_use]
pub fn value_name(key: u16, value: i32) -> Cow<'static, str> {
    if let Some(name) = find_name_in_table(value_table_for_key(key), value) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("Unknown-{value}"))
    }
}

/// Return the version-aware symbolic value name for `(key, value)` (`GTIFValueNameEx`).
///
/// Under `GeoTIFF` 1.0, static tables are checked first and `resolver` is queried only as a
/// fallback when `value` is absent from static tables. Under OGC `GeoTIFF` 1.1, EPSG-coded keys
/// bypass legacy static tables and resolve exclusively via `resolver` (aside from universal `0`
/// `"Undefined"` and `32767` `"User-Defined"`).
#[must_use]
pub fn value_name_ex(
    version: GeoTiffVersion,
    key: u16,
    value: i32,
    resolver: Option<&dyn EpsgNameResolver>,
) -> Cow<'static, str> {
    if value == 0 {
        return Cow::Borrowed("Undefined");
    }
    if value == 32767 {
        return Cow::Borrowed("User-Defined");
    }
    if matches!(
        key,
        key_ids::GTModelTypeGeoKey | key_ids::GTRasterTypeGeoKey | key_ids::ProjCoordTransGeoKey
    ) {
        return value_name(key, value);
    }

    if let Some(domain) = epsg_domain_for_key(key) {
        if !version.is_v1_1()
            && let Some(name) = find_name_in_table(value_table_for_key(key), value)
        {
            return Cow::Borrowed(name);
        }
        if key == key_ids::VerticalCSTypeGeoKey
            && (5001..=5033).contains(&value)
            && let Some(name) = find_name_in_table(VERT_CS_TYPE_VALUES, value)
        {
            return Cow::Borrowed(name);
        }
        if let Some(res) = resolver
            && let Some(epsg_name) = res.resolve_epsg_name(domain, value)
        {
            return Cow::Owned(format!("Code-{value} ({epsg_name})"));
        }
    }

    Cow::Owned(format!("Unknown-{value}"))
}

/// Return the symbolic name for a `tagtype_t` type code, or `"Unknown-<tag_type>"`
/// (`GTIFTypeName`).
#[must_use]
pub fn type_name(tag_type: i32) -> Cow<'static, str> {
    if let Some(name) = find_name_in_table(TYPE_INFO, tag_type) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("Unknown-{tag_type}"))
    }
}

/// Return the symbolic name for a `GeoTIFF` TIFF tag ID (`GTIFTagName`).
///
/// Preserves upstream `LibGeoTIFF` 1.7.4 `BUG-GEOTIFF-001` behavior: `33920`
/// (`IntergraphMatrixTag`) and `34735..=34737` (`GeoKeyDirectoryTag`, `GeoDoubleParamsTag`,
/// `GeoAsciiParamsTag`) format as `"Unknown-<tag>"`.
#[must_use]
pub fn tag_name(tag: i32) -> Cow<'static, str> {
    if let Some(name) = find_name_in_table(TAG_INFO, tag) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(format!("Unknown-{tag}"))
    }
}

/// Look up the `GeoKey` code for `name` across `GeoTIFF` 1.0 and 1.1 names/aliases (`GTIFKeyCode`).
///
/// Parses `"Unknown-<id>"` and `"Code-<id>"` strings and returns `-1` if unrecognized.
#[must_use]
pub fn key_code(name: &str) -> i32 {
    if let Some(code) = find_code_in_table(KEY_INFO_V10, name) {
        return code;
    }
    if let Some(code) = find_code_in_table(KEY_INFO_V11, name) {
        return code;
    }
    parse_unknown_or_code(name).unwrap_or(-1)
}

/// Look up the symbolic value code for `(key, name)` (`GTIFValueCode`).
///
/// Parses `"Unknown-<id>"` and `"Code-<id> ..."` strings and returns `-1` if unrecognized.
#[must_use]
pub fn value_code(key: u16, name: &str) -> i32 {
    if let Some(code) = find_code_in_table(value_table_for_key(key), name) {
        return code;
    }
    parse_unknown_or_code(name).unwrap_or(-1)
}

/// Look up the `tagtype_t` code for `name` (`GTIFTypeCode`), returning `-1` if unrecognized.
#[must_use]
pub fn type_code(name: &str) -> i32 {
    if let Some(code) = find_code_in_table(TYPE_INFO, name) {
        return code;
    }
    parse_unknown_or_code(name).unwrap_or(-1)
}

/// Look up the TIFF tag code for `name` (`GTIFTagCode`), returning `-1` if unrecognized.
#[must_use]
pub fn tag_code(name: &str) -> i32 {
    if let Some(code) = find_code_in_table(TAG_INFO, name) {
        return code;
    }
    parse_unknown_or_code(name).unwrap_or(-1)
}
