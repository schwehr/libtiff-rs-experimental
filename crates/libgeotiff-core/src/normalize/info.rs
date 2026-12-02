// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! EPSG / `proj.db` metadata lookups mirroring `libgeotiff`'s `GTIFGet*Info[_Ex]` APIs,
//! backed by `proj-lite-rs` (`proj.db` primary + zero-external-file built-in fallback).

use core::cell::OnceCell;

use proj_lite_rs::{
    PjCategory, ProjContext, ProjLiteError, ProjParamInfo, RAD_TO_DEG,
    proj_coordoperation_get_method_info, proj_coordoperation_get_param,
    proj_coordoperation_get_param_count, proj_create_from_database, proj_get_name,
    proj_uom_get_info_from_database,
};

use super::NormalizeError;

thread_local! {
    static DEFAULT_CONTEXT: OnceCell<ProjContext> = const { OnceCell::new() };
}

pub(crate) fn with_default_context<R>(f: impl FnOnce(&ProjContext) -> R) -> R {
    DEFAULT_CONTEXT.with(|cell| {
        let ctx = cell.get_or_init(ProjContext::new);
        f(ctx)
    })
}

/// Linear UOM descriptor returned by [`gtif_get_uom_length_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifUomLengthInfo {
    /// Unit EPSG code.
    pub uom_code: u16,
    /// Unit name.
    pub uom_name: String,
    /// Conversion factor to meters.
    pub in_meters: f64,
}

/// Angular UOM descriptor returned by [`gtif_get_uom_angle_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifUomAngleInfo {
    /// Unit EPSG code.
    pub uom_code: u16,
    /// Unit name.
    pub uom_name: String,
    /// Conversion factor to decimal degrees.
    pub in_degrees: f64,
}

/// Prime meridian descriptor returned by [`gtif_get_pm_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifPmInfo {
    /// Prime meridian EPSG code.
    pub pm_code: u16,
    /// Prime meridian name.
    pub pm_name: String,
    /// Longitude relative to Greenwich in decimal degrees.
    pub offset_deg: f64,
}

/// Ellipsoid descriptor returned by [`gtif_get_ellipsoid_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifEllipsoidInfo {
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major_m: f64,
    /// Semi-minor axis in meters.
    pub semi_minor_m: f64,
}

/// Geodetic datum descriptor returned by [`gtif_get_datum_info_ex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GtifDatumInfo {
    /// Datum EPSG code.
    pub datum_code: u16,
    /// Datum name.
    pub datum_name: String,
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
}

/// Geographic CRS descriptor returned by [`gtif_get_gcs_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifGcsInfo {
    /// Geographic CRS EPSG code.
    pub gcs_code: u16,
    /// Geographic CRS name.
    pub gcs_name: String,
    /// Geodetic datum EPSG code.
    pub datum_code: u16,
    /// Datum name.
    pub datum_name: String,
    /// Prime meridian EPSG code.
    pub pm_code: u16,
    /// Prime meridian name.
    pub pm_name: String,
    /// Prime meridian longitude relative to Greenwich in decimal degrees.
    pub pm_offset_deg: f64,
    /// Ellipsoid EPSG code.
    pub ellipsoid_code: u16,
    /// Ellipsoid name.
    pub ellipsoid_name: String,
    /// Semi-major axis in meters.
    pub semi_major_m: f64,
    /// Semi-minor axis in meters.
    pub semi_minor_m: f64,
    /// Angular UOM EPSG code.
    pub uom_angle_code: u16,
    /// Angular UOM conversion factor to decimal degrees.
    pub uom_angle_in_degrees: f64,
}

/// Projection coordinate operation descriptor returned by [`gtif_get_proj_trf_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifProjTrfInfo {
    /// EPSG conversion (`ProjTRF`) code.
    pub proj_trf_code: u16,
    /// Conversion name.
    pub proj_name: String,
    /// EPSG conversion method code (e.g. `9807`, `9822`, `1024`, `9815`) matching `GTIFGetProjTRFInfo`.
    pub proj_method: u16,
    /// Packed `libgeotiff 1.7.4` `[p0..p6]` parameters (angles in degrees, linear offsets in meters).
    pub parms: [f64; 7],
}

/// Projected CRS descriptor returned by [`gtif_get_pcs_info_ex`].
#[derive(Debug, Clone, PartialEq)]
pub struct GtifPcsInfo {
    /// Projected CRS EPSG code.
    pub pcs_code: u16,
    /// Projected CRS name.
    pub pcs_name: String,
    /// EPSG conversion (`ProjTRF`) code.
    pub proj_trf_code: u16,
    /// Linear UOM EPSG code.
    pub uom_length_code: u16,
    /// Linear UOM conversion factor to meters.
    pub uom_length_to_meter: f64,
    /// Base geographic CRS EPSG code.
    pub gcs_code: u16,
    /// UTM zone (`1..=60` north or `-60..=-1` south) if this PCS is UTM.
    pub zone: Option<i16>,
}

/// `GTIFGetUOMLengthInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_uom_length_info_ex(
    ctx: &ProjContext,
    uom_code: u16,
) -> Result<GtifUomLengthInfo, NormalizeError> {
    if uom_code == 0 || uom_code == 32767 {
        return Err(NormalizeError::NotFound(format!("UOM length {uom_code}")));
    }
    let code_str = uom_code.to_string();
    let u = proj_uom_get_info_from_database(ctx, "EPSG", &code_str)?;
    let in_meters = if matches!(uom_code, 9102 | 9122) {
        core::f64::consts::PI / 180.0
    } else {
        u.conv_factor
    };
    Ok(GtifUomLengthInfo {
        uom_code,
        uom_name: u.name,
        in_meters,
    })
}

/// `GTIFGetUOMLengthInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_uom_length_info(uom_code: u16) -> Result<GtifUomLengthInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_uom_length_info_ex(ctx, uom_code))
}

/// `GTIFGetUOMAngleInfoEx` equivalent backed by `ctx` (returns conversion factor in degrees).
pub fn gtif_get_uom_angle_info_ex(
    ctx: &ProjContext,
    uom_code: u16,
) -> Result<GtifUomAngleInfo, NormalizeError> {
    if uom_code == 0 || uom_code == 32767 {
        return Err(NormalizeError::NotFound(format!("UOM angle {uom_code}")));
    }
    if uom_code == 9110 {
        return Ok(GtifUomAngleInfo {
            uom_code: 9110,
            uom_name: "degree".to_owned(),
            in_degrees: 1.0,
        });
    }
    let u = proj_uom_get_info_from_database(ctx, "EPSG", &uom_code.to_string())?;
    let name = if matches!(uom_code, 9107 | 9108 | 9122) {
        "degree".to_owned()
    } else {
        u.name
    };
    let in_degrees = match uom_code {
        9101 => RAD_TO_DEG,
        9102 | 9107 | 9108 | 9122 => 1.0,
        9103 => 1.0 / 60.0,
        9104 => 1.0 / 3600.0,
        9105 | 9106 => 0.9,
        _ => u.conv_factor * RAD_TO_DEG,
    };
    Ok(GtifUomAngleInfo {
        uom_code,
        uom_name: name,
        in_degrees,
    })
}

/// `GTIFGetUOMAngleInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_uom_angle_info(uom_code: u16) -> Result<GtifUomAngleInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_uom_angle_info_ex(ctx, uom_code))
}

/// `GTIFGetPMInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_pm_info_ex(ctx: &ProjContext, pm_code: u16) -> Result<GtifPmInfo, NormalizeError> {
    if pm_code == 0 || pm_code == 32767 {
        return Err(NormalizeError::NotFound(format!("PM {pm_code}")));
    }
    let pm = proj_lite_rs::gtif_get_pm_info(ctx, pm_code)?;
    Ok(GtifPmInfo {
        pm_code: pm.pm_code,
        pm_name: pm.pm_name,
        offset_deg: pm.offset_deg,
    })
}

/// `GTIFGetPMInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_pm_info(pm_code: u16) -> Result<GtifPmInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_pm_info_ex(ctx, pm_code))
}

/// `GTIFGetEllipsoidInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_ellipsoid_info_ex(
    ctx: &ProjContext,
    ellipsoid_code: u16,
) -> Result<GtifEllipsoidInfo, NormalizeError> {
    if ellipsoid_code == 0 || ellipsoid_code == 32767 {
        return Err(NormalizeError::NotFound(format!(
            "ellipsoid {ellipsoid_code}"
        )));
    }
    let e = proj_lite_rs::gtif_get_ellipsoid_info(ctx, ellipsoid_code)?;
    Ok(GtifEllipsoidInfo {
        ellipsoid_code: e.ellipsoid_code,
        ellipsoid_name: e.ellipsoid_name,
        semi_major_m: e.semi_major_m,
        semi_minor_m: e.semi_minor_m,
    })
}

/// `GTIFGetEllipsoidInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_ellipsoid_info(ellipsoid_code: u16) -> Result<GtifEllipsoidInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_ellipsoid_info_ex(ctx, ellipsoid_code))
}

/// `GTIFGetDatumInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_datum_info_ex(
    ctx: &ProjContext,
    datum_code: u16,
) -> Result<GtifDatumInfo, NormalizeError> {
    if datum_code == 0 || datum_code == 32767 {
        return Err(NormalizeError::NotFound(format!("datum {datum_code}")));
    }
    let d = proj_lite_rs::gtif_get_datum_info(ctx, datum_code)?;
    Ok(GtifDatumInfo {
        datum_code: d.datum_code,
        datum_name: d.datum_name,
        ellipsoid_code: d.ellipsoid_code,
    })
}

/// `GTIFGetDatumInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_datum_info(datum_code: u16) -> Result<GtifDatumInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_datum_info_ex(ctx, datum_code))
}

/// `GTIFGetGCSInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_gcs_info_ex(
    ctx: &ProjContext,
    gcs_code: u16,
) -> Result<GtifGcsInfo, NormalizeError> {
    if gcs_code == 0 || gcs_code == 32767 {
        return Err(NormalizeError::NotFound(format!("GCS {gcs_code}")));
    }
    let g = proj_lite_rs::gtif_get_gcs_info(ctx, gcs_code)?;
    // libgeotiff 1.7.4 fast-path returns 9108 (Angular_DMS_Hemisphere) for the 4 core EPSG GCSs
    // (NAD27/NAD83/WGS72/WGS84) whereas proj.db stores 9122.
    let uom_angle_code = if matches!(gcs_code, 4267 | 4269 | 4322 | 4326) {
        9108
    } else {
        g.uom_angle_code
    };
    let uom_angle_in_degrees = gtif_get_uom_angle_info_ex(ctx, uom_angle_code)
        .map_or(g.uom_angle_to_rad * RAD_TO_DEG, |u| u.in_degrees);
    Ok(GtifGcsInfo {
        gcs_code: g.gcs_code,
        gcs_name: g.gcs_name,
        datum_code: g.datum_code,
        datum_name: g.datum_name,
        pm_code: g.pm_code,
        pm_name: g.pm_name,
        pm_offset_deg: g.pm_offset_deg,
        ellipsoid_code: g.ellipsoid_code,
        ellipsoid_name: g.ellipsoid_name,
        semi_major_m: g.semi_major_m,
        semi_minor_m: g.semi_minor_m,
        uom_angle_code,
        uom_angle_in_degrees,
    })
}

/// `GTIFGetGCSInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_gcs_info(gcs_code: u16) -> Result<GtifGcsInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_gcs_info_ex(ctx, gcs_code))
}

/// `GTIFGetProjTRFInfoEx` equivalent backed by `ctx`.
///
/// Returns the EPSG conversion method code in [`GtifProjTrfInfo::proj_method`] and packs
/// `[p0..p6]` in exact `libgeotiff 1.7.4` slot order (fixing `9822`, `9805`, `9813`, `9815`).
pub fn gtif_get_proj_trf_info_ex(
    ctx: &ProjContext,
    proj_trf_code: u16,
) -> Result<GtifProjTrfInfo, NormalizeError> {
    if proj_trf_code == 0 || proj_trf_code == 32767 {
        return Err(NormalizeError::NotFound(format!("ProjTRF {proj_trf_code}")));
    }
    let op = proj_create_from_database(
        ctx,
        "EPSG",
        &proj_trf_code.to_string(),
        PjCategory::CoordinateOperation,
        false,
    )?;
    let proj_name = proj_get_name(&op).unwrap_or_default().to_owned();
    let method_code = proj_coordoperation_get_method_info(ctx, &op)
        .ok()
        .and_then(|m| m.method_code.parse::<u16>().ok())
        .unwrap_or(0);
    let count = proj_coordoperation_get_param_count(ctx, &op);
    let mut params = Vec::with_capacity(count);
    for i in 0..count {
        if let Ok(p) = proj_coordoperation_get_param(ctx, &op, i) {
            params.push(p);
        }
    }
    if let Some(db) = ctx.database()
        && let Ok(Some(conv)) = db.get_conversion("EPSG", &proj_trf_code.to_string())
    {
        for p in &mut params {
            if let Some(raw_p) = conv.params.iter().find(|rp| rp.code == p.code)
                && raw_p.uom_auth_name.eq_ignore_ascii_case("EPSG")
                && raw_p.uom_code == "9110"
            {
                p.value = dms_9110_to_deg_exact(raw_p.value);
            }
        }
    }
    let parms = pack_libgeotiff_parms(method_code, &params);
    Ok(GtifProjTrfInfo {
        proj_trf_code,
        proj_name,
        proj_method: method_code,
        parms,
    })
}

fn dms_9110_to_deg_exact(dms: f64) -> f64 {
    let sign = if dms < 0.0 { -1.0 } else { 1.0 };
    let s = dms.abs().to_string();
    let (deg_s, frac_s) = s.split_once('.').unwrap_or((&s, ""));
    let deg: f64 = deg_s.parse().unwrap_or(0.0);
    let padded;
    let frac = if frac_s.len() < 4 {
        padded = format!("{frac_s:0<4}");
        padded.as_str()
    } else {
        frac_s
    };
    let min: f64 = frac[..2].parse().unwrap_or(0.0);
    let sec_whole = &frac[2..4];
    let sec_frac = &frac[4..];
    let sec: f64 = if sec_frac.is_empty() {
        sec_whole.parse().unwrap_or(0.0)
    } else {
        format!("{sec_whole}.{sec_frac}").parse().unwrap_or(0.0)
    };
    sign * (deg + min / 60.0 + sec / 3600.0)
}

/// `GTIFGetProjTRFInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_proj_trf_info(proj_trf_code: u16) -> Result<GtifProjTrfInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_proj_trf_info_ex(ctx, proj_trf_code))
}

/// Pack EPSG conversion parameters into `libgeotiff 1.7.4` `[f64; 7]` slots.
#[must_use]
pub fn pack_libgeotiff_parms(method_code: u16, params: &[ProjParamInfo]) -> [f64; 7] {
    let deg = |code: &str| -> f64 {
        params.iter().find(|p| p.code == code).map_or(0.0, |p| {
            if matches!(p.unit_code.as_str(), "9102" | "9122") {
                p.value
            } else {
                p.value * p.unit_conv_factor * RAD_TO_DEG
            }
        })
    };
    let meter = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(0.0, |p| p.value * p.unit_conv_factor)
    };
    let scale = |code: &str| -> f64 {
        params
            .iter()
            .find(|p| p.code == code)
            .map_or(1.0, |p| p.value * p.unit_conv_factor)
    };
    match method_code {
        // Transverse Mercator, Mercator 1SP, Popular Mercator, Pseudo-Mercator, LCC 1SP,
        // TMSO, Oblique Stereographic, Polar Stereographic variant A
        1024 | 1026 | 9801 | 9804 | 9807 | 9808 | 9809 | 9810 | 9841 => [
            deg("8801"),
            deg("8802"),
            0.0,
            0.0,
            scale("8805"),
            meter("8806"),
            meter("8807"),
        ],
        // Mercator variant B (2SP)
        9805 => [
            0.0,
            deg("8802"),
            deg("8823"),
            0.0,
            0.0,
            meter("8806"),
            meter("8807"),
        ],
        // LCC 2SP & LCC 2SP Belgium
        9802 | 9803 => [
            deg("8821"),
            deg("8822"),
            deg("8823"),
            deg("8824"),
            0.0,
            meter("8826"),
            meter("8827"),
        ],
        // Albers Equal Area (EPSG 9822): [SP1, SP2, LatFO, LonFO, 0, FE, FN]
        9822 => [
            deg("8823"),
            deg("8824"),
            deg("8821"),
            deg("8822"),
            0.0,
            meter("8826"),
            meter("8827"),
        ],
        // Polar Stereographic variant B
        9829 => [
            deg("8832"),
            deg("8833"),
            0.0,
            0.0,
            1.0,
            meter("8806"),
            meter("8807"),
        ],
        // Hotine Oblique Mercator variant A
        9812 => [
            deg("8811"),
            deg("8812"),
            deg("8813"),
            deg("8814"),
            scale("8815"),
            meter("8806"),
            meter("8807"),
        ],
        // Laborde Oblique Mercator
        9813 => [
            deg("8811"),
            deg("8812"),
            deg("8813"),
            0.0,
            scale("8815"),
            meter("8806"),
            meter("8807"),
        ],
        // Hotine Oblique Mercator variant B / Azimuth Center
        9815 => [
            deg("8811"),
            deg("8812"),
            deg("8813"),
            deg("8814"),
            scale("8815"),
            meter("8816"),
            meter("8817"),
        ],
        // Cassini-Soldner, LAEA, LAEA Spherical, American Polyconic, NZMG, Orthographic
        1027 | 9806 | 9811 | 9818 | 9820 | 9821 | 9840 => [
            deg("8801"),
            deg("8802"),
            0.0,
            0.0,
            0.0,
            meter("8806"),
            meter("8807"),
        ],
        // Equidistant Cylindrical (all EPSG variants)
        1028 | 1029 | 9823 | 9842 => [
            deg("8801"),
            deg("8802"),
            deg("8823"),
            0.0,
            0.0,
            meter("8806"),
            meter("8807"),
        ],
        // Cylindrical Equal Area (Spherical)
        9834 => [
            deg("8823"),
            deg("8802"),
            0.0,
            0.0,
            0.0,
            meter("8806"),
            meter("8807"),
        ],
        // Unrecognized by libgeotiff 1.7.4 (e.g. 9830, 9835, 1102, 1125): leave zeroes
        _ => [0.0; 7],
    }
}

fn pcs_row_uom(
    db: &proj_lite_rs::ProjDb,
    pcs_row: &proj_lite_rs::proj_db::DbProjectedCrs,
) -> (u16, f64) {
    if let (Some(ca), Some(cc)) = (&pcs_row.cs_auth_name, &pcs_row.cs_code)
        && let Ok(Some(cs)) = db.get_coordinate_system(ca, cc)
        && let Some(ax) = cs.axes.first()
        && let (Some(ua), Some(uc)) = (&ax.uom_auth_name, &ax.uom_code)
    {
        let code = uc.parse::<u16>().unwrap_or(9001);
        let cf = db
            .get_uom(ua, uc)
            .ok()
            .flatten()
            .and_then(|u| u.conv_factor)
            .unwrap_or(1.0);
        return (code, cf);
    }
    (9001, 1.0)
}

/// `GTIFGetPCSInfoEx` equivalent backed by `ctx`.
pub fn gtif_get_pcs_info_ex(
    ctx: &ProjContext,
    pcs_code: u16,
) -> Result<GtifPcsInfo, NormalizeError> {
    if pcs_code == 0 || pcs_code == 32767 {
        return Err(NormalizeError::NotFound(format!("PCS {pcs_code}")));
    }
    match proj_lite_rs::gtif_get_pcs_info(ctx, pcs_code) {
        Ok(p) => Ok(GtifPcsInfo {
            pcs_code: p.pcs_code,
            pcs_name: p.pcs_name,
            proj_trf_code: p.proj_trf_code,
            uom_length_code: p.uom_length_code,
            uom_length_to_meter: p.uom_length_to_meter,
            gcs_code: p.gcs_code,
            zone: p.zone,
        }),
        Err(err @ ProjLiteError::Unsupported(_)) => {
            // Query ProjDb metadata directly when a PCS uses a projection math method
            // unsupported for coordinate pipelines (e.g. Krovak 1041, LCC Michigan 1051).
            if let Some(db) = ctx.database()
                && let Ok(Some(pcs_row)) = db.get_projected_crs("EPSG", &pcs_code.to_string())
            {
                let (uom_length_code, uom_length_to_meter) = pcs_row_uom(db, &pcs_row);
                let proj_trf_code = pcs_row
                    .conversion_code
                    .as_deref()
                    .and_then(|c| c.parse::<u16>().ok())
                    .unwrap_or(0);
                let gcs_code = pcs_row.geodetic_crs_code.parse::<u16>().unwrap_or(4326);
                return Ok(GtifPcsInfo {
                    pcs_code,
                    pcs_name: pcs_row.name,
                    proj_trf_code,
                    uom_length_code,
                    uom_length_to_meter,
                    gcs_code,
                    zone: None,
                });
            }
            Err(err.into())
        }
        Err(err) => Err(err.into()),
    }
}

/// `GTIFGetPCSInfo` equivalent using the default [`ProjContext`].
pub fn gtif_get_pcs_info(pcs_code: u16) -> Result<GtifPcsInfo, NormalizeError> {
    with_default_context(|ctx| gtif_get_pcs_info_ex(ctx, pcs_code))
}
