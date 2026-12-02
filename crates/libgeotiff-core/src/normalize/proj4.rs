// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `PROJ.4` integration mirroring `libgeotiff`'s `GTIFGetProj4Defn`, `GTIFSetFromProj4`,
//! `GTIFProj4ToLatLong`, and `GTIFProj4FromLatLong`, powered in pure Rust by `proj-lite-rs`.

use core::fmt::Write as _;

use crate::GeoTiff;
use crate::dict::{KV_USER_DEFINED, key_ids};
use proj_lite_rs::{Proj4Def, lonlat_to_proj4, proj4_to_lonlat};

use super::NormalizeError;
use super::defn::GtifDefn;
use super::mapsys::MAPSYS_UTM_NORTH;

const KV_USER_DEFINED_I32: i32 = KV_USER_DEFINED as i32;

/// Convert a normalized [`GtifDefn`] into a `PROJ.4` parameter string (`GTIFGetProj4Defn`).
///
/// Returns an empty string when the definition is unmapped (`Model=3` Geocentric,
/// `Model=32767` unset, `CT=2`/`5`/`6`/`27`, or unknown projection method), matching
/// `libgeotiff 1.7.4` formatting.
#[must_use]
pub fn gtif_get_proj4_defn(defn: &GtifDefn) -> String {
    if !defn.defn_set {
        return String::new();
    }
    let p = &defn.proj_parm;
    let mut out = String::with_capacity(160);

    if defn.ct_projection == KV_USER_DEFINED_I32 {
        if defn.model == 2 {
            out.push_str("+proj=latlong ");
        } else {
            return String::new();
        }
    } else if defn.ct_projection == 1
        && defn.map_sys == MAPSYS_UTM_NORTH
        && (1..=60).contains(&defn.zone)
    {
        let _ = write!(out, "+proj=utm +zone={} ", defn.zone);
    } else {
        match defn.ct_projection {
            1 => {
                let _ = write!(
                    out,
                    "+proj=tmerc +lat_0={:.9} +lon_0={:.9} +k={:.6} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[4], p[5], p[6]
                );
            }
            3 => {
                let _ = write!(
                    out,
                    "+proj=omerc +lat_0={:.9} +lonc={:.9} +alpha={:.9} +k={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[4], p[5], p[6]
                );
            }
            9815 => {
                let p0 = format_g16(p[0]);
                let p1 = format_g16(p[1]);
                let p2 = format_g16(p[2]);
                let p4 = format_g16(p[4]);
                let p5 = format_g16(p[5]);
                let p6 = format_g16(p[6]);
                if (p[2] - 90.0).abs() < 1.0e-9 && (p[3] - 90.0).abs() < 1.0e-9 {
                    let _ = write!(
                        out,
                        "+proj=somerc +lat_0={p0} +lon_0={p1} +k_0={p4} +x_0={p5} +y_0={p6} "
                    );
                } else {
                    let _ = write!(
                        out,
                        "+proj=omerc +lat_0={p0} +lonc={p1} +alpha={p2} +k={p4} +x_0={p5} +y_0={p6} "
                    );
                }
            }
            4 => {
                let _ = write!(
                    out,
                    "+proj=labrd +lat_0={:.9} +lon_0={:.9} +azi={:.9} +k={:.6} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[4], p[5], p[6]
                );
            }
            7 => {
                if p[2] == 0.0 {
                    let _ = write!(
                        out,
                        "+proj=merc +lat_ts={:.9} +lon_0={:.9} +k={:.6} +x_0={:.3} +y_0={:.3} ",
                        p[0], p[1], p[4], p[5], p[6]
                    );
                } else {
                    let _ = write!(
                        out,
                        "+proj=merc +lat_ts={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                        p[2], p[1], p[5], p[6]
                    );
                }
            }
            8 => {
                let _ = write!(
                    out,
                    "+proj=lcc +lat_0={:.9} +lon_0={:.9} +lat_1={:.9} +lat_2={:.9}  +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[3], p[5], p[6]
                );
            }
            9 => {
                let _ = write!(
                    out,
                    "+proj=lcc +lat_0={:.9} +lat_1={:.9} +lon_0={:.9} +k_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[0], p[1], p[4], p[5], p[6]
                );
            }
            10 => {
                let _ = write!(
                    out,
                    "+proj=laea +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            11 => {
                let _ = write!(
                    out,
                    "+proj=aea +lat_1={:.9} +lat_2={:.9} +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[3], p[5], p[6]
                );
            }
            12 => {
                let _ = write!(
                    out,
                    "+proj=aeqd +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            13 => {
                let _ = write!(
                    out,
                    "+proj=eqdc +lat_1={:.9} +lat_2={:.9} +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[3], p[5], p[6]
                );
            }
            14 => {
                let _ = write!(
                    out,
                    "+proj=stere +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            15 => {
                let lat0 = if p[0] < 0.0 { -90 } else { 90 };
                let _ = write!(
                    out,
                    "+proj=stere +lat_0={lat0} +lat_ts={:.9} +lon_0={:.9} +k={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[4], p[5], p[6]
                );
            }
            16 => {
                let _ = write!(
                    out,
                    "+proj=stere +lat_0={:.9} +lon_0={:.9} +k={:.6} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[4], p[5], p[6]
                );
            }
            17 => {
                let _ = write!(
                    out,
                    "+proj=eqc +lat_0={:.9} +lon_0={:.9} +lat_ts={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[2], p[5], p[6]
                );
            }
            18 => {
                let _ = write!(
                    out,
                    "+proj=cass +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            19 => {
                let _ = write!(
                    out,
                    "+proj=gnom +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            20 => {
                let _ = write!(
                    out,
                    "+proj=mill +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} +R_A ",
                    p[0], p[1], p[5], p[6]
                );
            }
            21 => {
                let _ = write!(
                    out,
                    "+proj=ortho +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            22 => {
                let _ = write!(
                    out,
                    "+proj=poly +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            23 => {
                let _ = write!(
                    out,
                    "+proj=robin +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[1], p[5], p[6]
                );
            }
            24 => {
                let _ = write!(
                    out,
                    "+proj=sinu +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[1], p[5], p[6]
                );
            }
            25 => {
                let _ = write!(
                    out,
                    "+proj=vandg +lon_0={:.9} +x_0={:.3} +y_0={:.3} +R_A ",
                    p[1], p[5], p[6]
                );
            }
            26 => {
                let _ = write!(
                    out,
                    "+proj=nzmg +lat_0={:.9} +lon_0={:.9} +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            28 => {
                let _ = write!(
                    out,
                    "+proj=cea +lat_ts={:.9} +lon_0={:.9}  +x_0={:.3} +y_0={:.3} ",
                    p[0], p[1], p[5], p[6]
                );
            }
            _ => return String::new(),
        }
    }

    match defn.ellipsoid {
        7030 => out.push_str("+ellps=WGS84 "),
        7019 => out.push_str("+ellps=GRS80 "),
        7008 => out.push_str("+ellps=clrk66 "),
        7034 => out.push_str("+ellps=clrk80 "),
        _ if defn.semi_major > 0.0 && defn.semi_minor > 0.0 => {
            let _ = write!(out, "+a={:.3} +b={:.3} ", defn.semi_major, defn.semi_minor);
        }
        _ => {}
    }

    match defn.uom_length {
        9001 => out.push_str("+units=m "),
        9002 => out.push_str("+units=ft "),
        9003 => out.push_str("+units=us-ft "),
        9014 => out.push_str("+units=fath "),
        _ => {
            let _ = write!(out, "+to_meter={:.10}", defn.uom_length_in_meters);
        }
    }

    out
}

fn format_g16(v: f64) -> String {
    crate::dict::print_import::format_g(v, 16)
}

/// Populate `GeoKeys` on `gtif` from a `PROJ.4` string (`GTIFSetFromProj4`).
///
/// Mirrors `libgeotiff 1.7.4`'s supported projection families (`longlat`/`latlong`, `utm`,
/// `tmerc`, `lcc` 1SP/2SP), `+datum=` (`WGS84`/`NAD83`/`NAD27`), `+ellps=`
/// (`WGS84`/`GRS80`/`clrk66`), `+a=`/`+b=`/`+rf=`, and `+units=`/`+to_meter=`.
pub fn gtif_set_from_proj4(gtif: &mut GeoTiff<'_>, proj4: &str) -> Result<(), NormalizeError> {
    let def = Proj4Def::parse(proj4)?;
    let proj = def
        .proj
        .as_deref()
        .ok_or_else(|| NormalizeError::Unsupported("PROJ.4 string lacks +proj=".to_owned()))?;

    let is_longlat = matches!(proj, "longlat" | "latlong");
    if !matches!(proj, "longlat" | "latlong" | "utm" | "tmerc" | "lcc") {
        return Err(NormalizeError::Unsupported(format!(
            "GTIFSetFromProj4 does not support +proj={proj}"
        )));
    }

    let mut shorts: Vec<(u16, u16)> = Vec::new();
    let mut doubles: Vec<(u16, f64)> = Vec::new();

    if let Some(datum) = def.datum.as_deref() {
        if datum.eq_ignore_ascii_case("WGS84") {
            shorts.push((key_ids::GeographicTypeGeoKey, 4326));
        } else if datum.eq_ignore_ascii_case("NAD83") {
            shorts.push((key_ids::GeographicTypeGeoKey, 4269));
        } else if datum.eq_ignore_ascii_case("NAD27") {
            shorts.push((key_ids::GeographicTypeGeoKey, 4267));
        }
    } else if let Some(ellps) = def.ellps.as_deref() {
        if ellps.eq_ignore_ascii_case("WGS84") {
            shorts.push((key_ids::GeogEllipsoidGeoKey, 7030));
        } else if ellps.eq_ignore_ascii_case("GRS80") {
            shorts.push((key_ids::GeogEllipsoidGeoKey, 7019));
        } else if ellps.eq_ignore_ascii_case("clrk66") {
            shorts.push((key_ids::GeogEllipsoidGeoKey, 7008));
        }
    } else if let Some(a) = def.a {
        shorts.push((key_ids::GeogEllipsoidGeoKey, KV_USER_DEFINED));
        doubles.push((key_ids::GeogSemiMajorAxisGeoKey, a));
        let b = if let Some(b_val) = def.b {
            b_val
        } else if let Some(rf) = def.rf
            && rf > 0.0
        {
            a * (1.0 - 1.0 / rf)
        } else {
            a
        };
        doubles.push((key_ids::GeogSemiMinorAxisGeoKey, b));
    }

    if !is_longlat {
        shorts.push((key_ids::GTModelTypeGeoKey, 1));
        match proj {
            "utm" => {
                let zone = def.zone.ok_or_else(|| {
                    NormalizeError::InvalidArgument("+proj=utm requires +zone=".to_owned())
                })?;
                let lon_0 = -183.0 + 6.0 * f64::from(zone);
                let y_0 = if def.south { 10_000_000.0 } else { 0.0 };
                shorts.push((key_ids::ProjCoordTransGeoKey, 1));
                doubles.extend_from_slice(&[
                    (key_ids::ProjNatOriginLatGeoKey, 0.0),
                    (key_ids::ProjNatOriginLongGeoKey, lon_0),
                    (key_ids::ProjScaleAtNatOriginGeoKey, 0.9996),
                    (key_ids::ProjFalseEastingGeoKey, 500_000.0),
                    (key_ids::ProjFalseNorthingGeoKey, y_0),
                ]);
            }
            "tmerc" => {
                shorts.push((key_ids::ProjCoordTransGeoKey, 1));
                doubles.extend_from_slice(&[
                    (key_ids::ProjNatOriginLatGeoKey, def.lat_0.unwrap_or(0.0)),
                    (key_ids::ProjNatOriginLongGeoKey, def.lon_0.unwrap_or(0.0)),
                    (key_ids::ProjScaleAtNatOriginGeoKey, def.k_0.unwrap_or(1.0)),
                    (key_ids::ProjFalseEastingGeoKey, def.x_0.unwrap_or(0.0)),
                    (key_ids::ProjFalseNorthingGeoKey, def.y_0.unwrap_or(0.0)),
                ]);
            }
            "lcc" => {
                if let Some(lat_2) = def.lat_2
                    && !(def.lat_1 == def.lat_0 && def.lat_1 == Some(lat_2))
                {
                    shorts.push((key_ids::ProjCoordTransGeoKey, 8));
                    doubles.extend_from_slice(&[
                        (key_ids::ProjFalseOriginLatGeoKey, def.lat_0.unwrap_or(0.0)),
                        (key_ids::ProjFalseOriginLongGeoKey, def.lon_0.unwrap_or(0.0)),
                        (key_ids::ProjStdParallel1GeoKey, def.lat_1.unwrap_or(0.0)),
                        (key_ids::ProjStdParallel2GeoKey, lat_2),
                        (
                            key_ids::ProjFalseOriginEastingGeoKey,
                            def.x_0.unwrap_or(0.0),
                        ),
                        (
                            key_ids::ProjFalseOriginNorthingGeoKey,
                            def.y_0.unwrap_or(0.0),
                        ),
                    ]);
                } else {
                    shorts.push((key_ids::ProjCoordTransGeoKey, 9));
                    doubles.extend_from_slice(&[
                        (
                            key_ids::ProjNatOriginLatGeoKey,
                            def.lat_0.or(def.lat_1).unwrap_or(0.0),
                        ),
                        (key_ids::ProjNatOriginLongGeoKey, def.lon_0.unwrap_or(0.0)),
                        (key_ids::ProjScaleAtNatOriginGeoKey, def.k_0.unwrap_or(1.0)),
                        (key_ids::ProjFalseEastingGeoKey, def.x_0.unwrap_or(0.0)),
                        (key_ids::ProjFalseNorthingGeoKey, def.y_0.unwrap_or(0.0)),
                    ]);
                }
            }
            _ => unreachable!(),
        }

        if let Some(unit) = def.units.as_deref() {
            match unit {
                "m" => shorts.push((key_ids::ProjLinearUnitsGeoKey, 9001)),
                "ft" => shorts.push((key_ids::ProjLinearUnitsGeoKey, 9002)),
                "us-ft" => shorts.push((key_ids::ProjLinearUnitsGeoKey, 9003)),
                _ => {}
            }
        } else if let Some(to_meter) = def.to_meter {
            shorts.push((key_ids::ProjLinearUnitsGeoKey, KV_USER_DEFINED));
            doubles.push((key_ids::ProjLinearUnitSizeGeoKey, to_meter));
        }
    }

    for (key, val) in shorts {
        gtif.key_set_short(key, val)?;
    }
    for (key, val) in doubles {
        gtif.key_set_double(key, val)?;
    }
    Ok(())
}

fn to_proj_math_str(p4: &str) -> String {
    if let Some(rest) = p4.strip_prefix("+proj=latlong ") {
        format!("+proj=longlat {rest}")
    } else {
        p4.to_owned()
    }
}

/// Transform projected coordinates `(x, y)` in place into geographic `(lon, lat)` decimal degrees
/// (`GTIFProj4ToLatLong`).
pub fn gtif_proj4_to_latlong(
    defn: &GtifDefn,
    coords: &mut [(f64, f64)],
) -> Result<(), NormalizeError> {
    let p4 = gtif_get_proj4_defn(defn);
    if p4.is_empty() {
        return Err(NormalizeError::Unsupported(
            "definition has no PROJ.4 projection representation".to_owned(),
        ));
    }
    let converted = proj4_to_lonlat(&to_proj_math_str(&p4), coords)?;
    coords.copy_from_slice(&converted);
    Ok(())
}

/// Transform geographic `(lon, lat)` decimal degrees in place into projected `(x, y)`
/// coordinates (`GTIFProj4FromLatLong`).
pub fn gtif_proj4_from_latlong(
    defn: &GtifDefn,
    coords: &mut [(f64, f64)],
) -> Result<(), NormalizeError> {
    let p4 = gtif_get_proj4_defn(defn);
    if p4.is_empty() {
        return Err(NormalizeError::Unsupported(
            "definition has no PROJ.4 projection representation".to_owned(),
        ));
    }
    let converted = lonlat_to_proj4(&to_proj_math_str(&p4), coords)?;
    coords.copy_from_slice(&converted);
    Ok(())
}
