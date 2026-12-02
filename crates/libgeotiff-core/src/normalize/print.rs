// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Human-readable formatting of normalized `GeoTIFF` definitions
//! (`GTIFPrintDefn` / `GTIFPrintDefnEx`).

use core::fmt::Write as _;

use crate::GeoTiff;
use crate::dict::{KV_USER_DEFINED, format_g15, key_ids, key_name, value_name};
use proj_lite_rs::ProjContext;

use super::angle::gtif_dec_to_dms;
use super::defn::GtifDefn;
use super::info::{
    gtif_get_datum_info_ex, gtif_get_ellipsoid_info_ex, gtif_get_gcs_info_ex, gtif_get_pcs_info_ex,
    gtif_get_pm_info_ex, gtif_get_proj_trf_info_ex, gtif_get_uom_length_info_ex,
    with_default_context,
};

const KV_USER_DEFINED_I32: i32 = KV_USER_DEFINED as i32;

/// Format a normalized [`GtifDefn`] matching `libgeotiff 1.7.4` `GTIFPrintDefn`.
#[must_use]
pub fn gtif_print_defn(defn: &GtifDefn) -> String {
    with_default_context(|ctx| gtif_print_defn_with_context(None, defn, ctx))
}

/// Format a normalized [`GtifDefn`] with optional `GeoTiff` context matching `GTIFPrintDefnEx`.
#[must_use]
pub fn gtif_print_defn_ex(gtif: Option<&GeoTiff<'_>>, defn: &GtifDefn) -> String {
    with_default_context(|ctx| gtif_print_defn_with_context(gtif, defn, ctx))
}

/// Format a normalized [`GtifDefn`] using an explicit [`ProjContext`].
#[must_use]
pub fn gtif_print_defn_with_context(
    _gtif: Option<&GeoTiff<'_>>,
    defn: &GtifDefn,
    ctx: &ProjContext,
) -> String {
    let mut out = String::new();

    if !defn.defn_set {
        out.push_str("No GeoKeys found.\n");
        return out;
    }

    if defn.pcs != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.pcs, key_ids::ProjectedCSTypeGeoKey, |c| {
            gtif_get_pcs_info_ex(ctx, c).ok().map(|p| p.pcs_name)
        });
        let _ = writeln!(out, "PCS = {} ({name})", defn.pcs);
    }

    if defn.proj_code != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.proj_code, key_ids::ProjectionGeoKey, |c| {
            gtif_get_proj_trf_info_ex(ctx, c).ok().map(|t| t.proj_name)
        });
        let _ = writeln!(out, "Projection = {} ({name})", defn.proj_code);
    }

    if defn.ct_projection != KV_USER_DEFINED_I32 {
        let ct_name = value_name(key_ids::ProjCoordTransGeoKey, defn.ct_projection);
        let _ = writeln!(out, "Projection Method: {ct_name}");
    }

    for i in 0..defn.n_parms.min(defn.proj_parm_id.len()) {
        let pid = defn.proj_parm_id[i];
        if pid == 0 {
            continue;
        }
        let pname = key_name(pid);
        let val = defn.proj_parm[i];
        match pid {
            key_ids::ProjNatOriginLatGeoKey
            | key_ids::ProjStdParallel1GeoKey
            | key_ids::ProjStdParallel2GeoKey
            | key_ids::ProjFalseOriginLatGeoKey
            | key_ids::ProjCenterLatGeoKey
            | key_ids::ProjAzimuthAngleGeoKey
            | key_ids::ProjRectifiedGridAngleGeoKey => {
                let dms = gtif_dec_to_dms(val, "Lat", 2);
                let _ = writeln!(out, "   {pname}: {val:.6} ({dms})");
            }
            key_ids::ProjNatOriginLongGeoKey
            | key_ids::ProjFalseOriginLongGeoKey
            | key_ids::ProjCenterLongGeoKey
            | key_ids::ProjStraightVertPoleLongGeoKey => {
                let dms = gtif_dec_to_dms(val, "Long", 2);
                let _ = writeln!(out, "   {pname}: {val:.6} ({dms})");
            }
            key_ids::ProjFalseEastingGeoKey
            | key_ids::ProjFalseNorthingGeoKey
            | key_ids::ProjFalseOriginEastingGeoKey
            | key_ids::ProjFalseOriginNorthingGeoKey
            | key_ids::ProjCenterEastingGeoKey
            | key_ids::ProjCenterNorthingGeoKey => {
                let _ = writeln!(out, "   {pname}: {val:.6} m");
            }
            _ => {
                let _ = writeln!(out, "   {pname}: {val:.6}");
            }
        }
    }

    if defn.gcs != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.gcs, key_ids::GeographicTypeGeoKey, |c| {
            gtif_get_gcs_info_ex(ctx, c).ok().map(|g| g.gcs_name)
        });
        let _ = writeln!(out, "GCS: {}/{name}", defn.gcs);
    }

    if defn.datum != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.datum, key_ids::GeogGeodeticDatumGeoKey, |c| {
            gtif_get_datum_info_ex(ctx, c).ok().map(|d| d.datum_name)
        });
        let _ = writeln!(out, "Datum: {}/{name}", defn.datum);
    }

    if defn.ellipsoid != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.ellipsoid, key_ids::GeogEllipsoidGeoKey, |c| {
            gtif_get_ellipsoid_info_ex(ctx, c)
                .ok()
                .map(|e| e.ellipsoid_name)
        });
        let _ = writeln!(
            out,
            "Ellipsoid: {}/{name} ({:.2},{:.2})",
            defn.ellipsoid, defn.semi_major, defn.semi_minor
        );
    }

    if defn.pm != KV_USER_DEFINED_I32 {
        let name = name_or_dict(defn.pm, key_ids::GeogPrimeMeridianGeoKey, |c| {
            gtif_get_pm_info_ex(ctx, c).ok().map(|p| p.pm_name)
        });
        let dms = gtif_dec_to_dms(defn.pm_long_to_greenwich, "Long", 2);
        let _ = writeln!(
            out,
            "Prime Meridian: {}/{name} ({:.6}/{dms})",
            defn.pm, defn.pm_long_to_greenwich
        );
    }

    if defn.towgs84_count > 0 {
        out.push_str("TOWGS84: ");
        for i in 0..defn.towgs84_count.min(defn.towgs84.len()) {
            if i > 0 {
                out.push(',');
            }
            let v = if defn.towgs84[i] == 0.0 {
                0.0
            } else {
                defn.towgs84[i]
            };
            out.push_str(&format_g15(v));
        }
        out.push('\n');
    }

    if defn.uom_length == KV_USER_DEFINED_I32 {
        let _ = writeln!(
            out,
            "Projection Linear Units: User-Defined ({:.6}m)",
            defn.uom_length_in_meters
        );
    } else {
        let name = name_or_dict(defn.uom_length, key_ids::ProjLinearUnitsGeoKey, |c| {
            gtif_get_uom_length_info_ex(ctx, c).ok().map(|u| u.uom_name)
        });
        let _ = writeln!(
            out,
            "Projection Linear Units: {}/{name} ({:.6}m)",
            defn.uom_length, defn.uom_length_in_meters
        );
    }

    out
}

fn name_or_dict(code: i32, key: u16, lookup: impl FnOnce(u16) -> Option<String>) -> String {
    if let Ok(c) = u16::try_from(code)
        && let Some(name) = lookup(c)
    {
        return name;
    }
    value_name(key, code).into_owned()
}
