// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `GeoTIFF` projection normalization (`GTIFGetDefn` / [`gtif_get_defn`]).
//!
//! Faithfully implements the `libgeotiff 1.7.3+` rule converting angular `GeoKey`
//! parameter units (`Proj*GeoKey`) to decimal degrees whenever `ProjCoordTransGeoKey`
//! is present.

use crate::dict::{KV_UNDEFINED, KV_USER_DEFINED, key_ids};
use crate::{GeoKeyValue, GeoTiff};
use proj_lite_rs::ProjContext;

use super::info::{
    gtif_get_datum_info_ex, gtif_get_ellipsoid_info_ex, gtif_get_gcs_info_ex, gtif_get_pcs_info_ex,
    gtif_get_pm_info_ex, gtif_get_proj_trf_info_ex, gtif_get_uom_angle_info_ex,
    gtif_get_uom_length_info_ex, with_default_context,
};
use super::mapsys::gtif_proj_to_map_sys;

const KV_USER_DEFINED_I32: i32 = KV_USER_DEFINED as i32;

/// `GeoTIFF` `GTModelTypeGeoKey` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ModelType {
    /// Projected 2D coordinate reference system (`ModelTypeProjected = 1`).
    Projected = 1,
    /// Geographic 2D latitude-longitude CRS (`ModelTypeGeographic = 2`).
    Geographic = 2,
    /// Geocentric 3D Cartesian CRS (`ModelTypeGeocentric = 3`).
    Geocentric = 3,
    /// User-defined or unset (`KvUserDefined = 32767`).
    UserDefined = 32767,
}

impl ModelType {
    /// Decode a numeric model type code into [`ModelType`].
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(Self::Projected),
            2 => Some(Self::Geographic),
            3 => Some(Self::Geocentric),
            32767 => Some(Self::UserDefined),
            _ => None,
        }
    }
}

/// Normalized `GeoTIFF` coordinate system definition matching `libgeotiff` `GTIFDefn`.
#[derive(Debug, Clone, PartialEq)]
pub struct GtifDefn {
    /// Model type (`1` Projected, `2` Geographic, `3` Geocentric, `32767` `UserDefined`).
    pub model: i32,
    /// Projected coordinate system EPSG code (`32767` if unset/user-defined).
    pub pcs: i32,
    /// Geographic coordinate system EPSG code (`32767` if unset/user-defined).
    pub gcs: i32,
    /// Linear unit EPSG code (`32767` if unset/user-defined).
    pub uom_length: i32,
    /// Linear unit scale factor to meters (`1.0` default).
    pub uom_length_in_meters: f64,
    /// Angular unit EPSG code (`32767` if unset/user-defined).
    pub uom_angle: i32,
    /// Angular unit scale factor to decimal degrees (`1.0` default).
    pub uom_angle_in_degrees: f64,
    /// Geodetic datum EPSG code (`32767` if unset/user-defined).
    pub datum: i32,
    /// Prime meridian EPSG code (`32767` if unset/user-defined).
    pub pm: i32,
    /// Prime meridian longitude relative to Greenwich in decimal degrees.
    pub pm_long_to_greenwich: f64,
    /// Reference ellipsoid EPSG code (`32767` if unset/user-defined).
    pub ellipsoid: i32,
    /// Ellipsoid semi-major axis in meters (`0.0` if unset).
    pub semi_major: f64,
    /// Ellipsoid semi-minor axis in meters (`0.0` if unset).
    pub semi_minor: f64,
    /// Number of valid elements in [`GtifDefn::towgs84`] (`0`, `3`, or `7`).
    pub towgs84_count: usize,
    /// Helmert transformation parameters from `GeogTOWGS84GeoKey`.
    pub towgs84: [f64; 7],
    /// EPSG conversion (`ProjectionGeoKey`) code (`32767` if unset/user-defined).
    pub proj_code: i32,
    /// EPSG conversion method code (`9807`, `9822`, `1024`, ..., or `32767` if unset).
    pub projection: i32,
    /// Normalized `GeoTIFF` `CT_*` coordinate transformation code (`1..=28`, `9815`, or `32767`).
    pub ct_projection: i32,
    /// Number of active parameter slots in [`GtifDefn::proj_parm`] (`0` or `7`).
    pub n_parms: usize,
    /// Normalized projection parameters (angles in decimal degrees, offsets in meters).
    pub proj_parm: [f64; 10],
    /// `GeoKey` ID identifying the meaning of each slot in [`GtifDefn::proj_parm`].
    pub proj_parm_id: [u16; 10],
    /// Map system code (`MAPSYS_UTM_NORTH`, `MAPSYS_UTM_SOUTH`, `MAPSYS_STATE_PLANE_*`, or `32767`).
    pub map_sys: i32,
    /// UTM or State Plane zone number (`0` when empty, `32767` when non-zoned).
    pub zone: i32,
    /// `true` if at least one `GeoKey` was present in the directory.
    pub defn_set: bool,
}

impl Default for GtifDefn {
    fn default() -> Self {
        Self {
            model: KV_USER_DEFINED_I32,
            pcs: KV_USER_DEFINED_I32,
            gcs: KV_USER_DEFINED_I32,
            uom_length: KV_USER_DEFINED_I32,
            uom_length_in_meters: 1.0,
            uom_angle: KV_USER_DEFINED_I32,
            uom_angle_in_degrees: 1.0,
            datum: KV_USER_DEFINED_I32,
            pm: KV_USER_DEFINED_I32,
            pm_long_to_greenwich: 0.0,
            ellipsoid: KV_USER_DEFINED_I32,
            semi_major: 0.0,
            semi_minor: 0.0,
            towgs84_count: 0,
            towgs84: [0.0; 7],
            proj_code: KV_USER_DEFINED_I32,
            projection: KV_USER_DEFINED_I32,
            ct_projection: KV_USER_DEFINED_I32,
            n_parms: 0,
            proj_parm: [0.0; 10],
            proj_parm_id: [0; 10],
            map_sys: KV_USER_DEFINED_I32,
            zone: 0,
            defn_set: false,
        }
    }
}

impl GtifDefn {
    /// Returns the typed [`ModelType`] variant if [`GtifDefn::model`] is standard.
    #[must_use]
    pub const fn model_type(&self) -> Option<ModelType> {
        ModelType::from_code(self.model)
    }
}

/// Normalize a `GeoTIFF` directory into [`GtifDefn`] using the default [`ProjContext`].
#[must_use]
pub fn gtif_get_defn(gtif: &GeoTiff<'_>) -> GtifDefn {
    with_default_context(|ctx| gtif_get_defn_with_context(gtif, ctx))
}

/// Normalize a `GeoTIFF` directory into [`GtifDefn`] using an explicit [`ProjContext`].
///
/// Matches `libgeotiff 1.7.4` `GTIFGetDefn`, including:
/// - Resolving `PCS`, `Projection`, `ProjCoordTrans`, `GCS`, `Datum`, `PM`, `Ellipsoid`,
///   linear/angular units, `MapSys`/`Zone`, and explicit `GeogTOWGS84GeoKey`.
/// - **libgeotiff 1.7.3+ rule**: whenever `ProjCoordTransGeoKey` is present, angular
///   projection parameter `GeoKeys` (`Proj*GeoKey`) are normalized from `UOMAngle` into
///   decimal degrees, and linear false easting/northing keys are normalized to meters.
#[must_use]
pub fn gtif_get_defn_with_context(gtif: &GeoTiff<'_>, ctx: &ProjContext) -> GtifDefn {
    if gtif.directory_info().1 == 0 {
        return GtifDefn::default();
    }

    let get_short = |key: u16| -> Option<u16> {
        match gtif.key_value(key) {
            Some(GeoKeyValue::Short(vals)) => vals.first().copied(),
            _ => None,
        }
    };
    let get_double = |key: u16| -> Option<f64> {
        match gtif.key_value(key) {
            Some(GeoKeyValue::Double(vals)) => vals.first().copied(),
            _ => None,
        }
    };
    let get_doubles = |key: u16| -> Option<&[f64]> {
        match gtif.key_value(key) {
            Some(GeoKeyValue::Double(vals)) => Some(vals.as_slice()),
            _ => None,
        }
    };

    let mut defn = GtifDefn {
        defn_set: true,
        zone: KV_USER_DEFINED_I32,
        ..GtifDefn::default()
    };

    // 1. Model type
    if let Some(m) = get_short(key_ids::GTModelTypeGeoKey)
        && m != KV_UNDEFINED
    {
        defn.model = i32::from(m);
    }

    // 2. PCS lookup (populates ProjCode, GCS, UOMLength)
    if let Some(pcs) = get_short(key_ids::ProjectedCSTypeGeoKey)
        && pcs != KV_UNDEFINED
        && pcs != KV_USER_DEFINED
    {
        defn.pcs = i32::from(pcs);
        if let Ok(pcs_info) = gtif_get_pcs_info_ex(ctx, pcs) {
            if pcs_info.proj_trf_code != 0 {
                defn.proj_code = i32::from(pcs_info.proj_trf_code);
            }
            defn.gcs = i32::from(pcs_info.gcs_code);
            defn.uom_length = i32::from(pcs_info.uom_length_code);
            defn.uom_length_in_meters = pcs_info.uom_length_to_meter;
        }
    }

    // 3. ProjectionGeoKey & MapSys/Zone resolution from ProjCode
    if let Some(proj) = get_short(key_ids::ProjectionGeoKey)
        && proj != KV_UNDEFINED
        && proj != KV_USER_DEFINED
    {
        defn.proj_code = i32::from(proj);
    }
    if defn.proj_code != KV_USER_DEFINED_I32 {
        let (ms, zone) = gtif_proj_to_map_sys(defn.proj_code);
        if ms != KV_USER_DEFINED_I32 {
            defn.map_sys = ms;
            defn.zone = zone;
        }
    }

    // 4. Lookup ProjTRF if proj_code resolved (sets Projection, default CTProjection & ProjParm)
    if defn.proj_code != KV_USER_DEFINED_I32
        && let Ok(proj_u16) = u16::try_from(defn.proj_code)
        && let Ok(trf) = gtif_get_proj_trf_info_ex(ctx, proj_u16)
    {
        defn.projection = i32::from(trf.proj_method);
        defn.ct_projection = epsg_method_to_ct(trf.proj_method);
        defn.proj_parm[..7].copy_from_slice(&trf.parms);
    }

    // 5. Linear units (ProjLinearUnitsGeoKey overrides PCS; GeogLinearUnitsGeoKey if unset)
    if let Some(ul) = get_short(key_ids::ProjLinearUnitsGeoKey)
        && ul != KV_UNDEFINED
    {
        defn.uom_length = i32::from(ul);
        if ul == KV_USER_DEFINED {
            defn.uom_length_in_meters = get_double(key_ids::ProjLinearUnitSizeGeoKey)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
        } else if let Ok(info) = gtif_get_uom_length_info_ex(ctx, ul) {
            defn.uom_length_in_meters = info.in_meters;
        }
    } else if defn.uom_length != KV_USER_DEFINED_I32
        && let Ok(ul) = u16::try_from(defn.uom_length)
        && let Ok(info) = gtif_get_uom_length_info_ex(ctx, ul)
    {
        defn.uom_length_in_meters = info.in_meters;
    } else if let Some(gl) = get_short(key_ids::GeogLinearUnitsGeoKey)
        && gl != KV_UNDEFINED
    {
        defn.uom_length = i32::from(gl);
        if gl != KV_USER_DEFINED
            && let Ok(info) = gtif_get_uom_length_info_ex(ctx, gl)
        {
            defn.uom_length_in_meters = info.in_meters;
        }
    }

    // 6. GeographicTypeGeoKey & GCS expansion
    if let Some(gcs) = get_short(key_ids::GeographicTypeGeoKey)
        && gcs != KV_UNDEFINED
        && gcs != KV_USER_DEFINED
    {
        defn.gcs = i32::from(gcs);
    }
    if defn.gcs != KV_USER_DEFINED_I32
        && let Ok(gcs_u16) = u16::try_from(defn.gcs)
        && let Ok(gcs_info) = gtif_get_gcs_info_ex(ctx, gcs_u16)
    {
        defn.datum = i32::from(gcs_info.datum_code);
        defn.pm = i32::from(gcs_info.pm_code);
        defn.pm_long_to_greenwich = gcs_info.pm_offset_deg;
        defn.ellipsoid = i32::from(gcs_info.ellipsoid_code);
        defn.semi_major = gcs_info.semi_major_m;
        defn.semi_minor = gcs_info.semi_minor_m;
        defn.uom_angle = i32::from(gcs_info.uom_angle_code);
        defn.uom_angle_in_degrees = gcs_info.uom_angle_in_degrees;
    }

    // 7. Angular unit override (note libgeotiff 1.7.4 ignores GeogAngularUnitSizeGeoKey)
    if let Some(ua) = get_short(key_ids::GeogAngularUnitsGeoKey)
        && ua != KV_UNDEFINED
    {
        defn.uom_angle = i32::from(ua);
        if ua == KV_USER_DEFINED {
            defn.uom_angle_in_degrees = 1.0;
        } else if let Ok(info) = gtif_get_uom_angle_info_ex(ctx, ua) {
            defn.uom_angle_in_degrees = info.in_degrees;
        }
    }

    // 8. Datum override
    if let Some(dat) = get_short(key_ids::GeogGeodeticDatumGeoKey)
        && dat != KV_UNDEFINED
        && dat != KV_USER_DEFINED
    {
        defn.datum = i32::from(dat);
        if let Ok(d_info) = gtif_get_datum_info_ex(ctx, dat) {
            defn.ellipsoid = i32::from(d_info.ellipsoid_code);
            if let Ok(e_info) = gtif_get_ellipsoid_info_ex(ctx, d_info.ellipsoid_code) {
                defn.semi_major = e_info.semi_major_m;
                defn.semi_minor = e_info.semi_minor_m;
            }
        }
    }

    // 9. Ellipsoid & explicit semi-axes / inverse flattening overrides
    if let Some(ell) = get_short(key_ids::GeogEllipsoidGeoKey)
        && ell != KV_UNDEFINED
    {
        defn.ellipsoid = i32::from(ell);
        if ell != KV_USER_DEFINED
            && let Ok(e_info) = gtif_get_ellipsoid_info_ex(ctx, ell)
        {
            defn.semi_major = e_info.semi_major_m;
            defn.semi_minor = e_info.semi_minor_m;
        }
    }
    if let Some(smaj) = get_double(key_ids::GeogSemiMajorAxisGeoKey) {
        defn.semi_major = smaj;
    }
    if let Some(smin) = get_double(key_ids::GeogSemiMinorAxisGeoKey) {
        defn.semi_minor = smin;
    } else if let Some(inv_f) = get_double(key_ids::GeogInvFlatteningGeoKey)
        && inv_f > 0.0
        && defn.semi_major > 0.0
    {
        defn.semi_minor = defn.semi_major * (1.0 - 1.0 / inv_f);
    }

    // 10. Prime meridian override
    if let Some(pm) = get_short(key_ids::GeogPrimeMeridianGeoKey)
        && pm != KV_UNDEFINED
    {
        defn.pm = i32::from(pm);
        if pm != KV_USER_DEFINED
            && let Ok(pm_info) = gtif_get_pm_info_ex(ctx, pm)
        {
            defn.pm_long_to_greenwich = pm_info.offset_deg;
        }
    }
    if defn.pm == KV_USER_DEFINED_I32
        && let Some(pm_lon) = get_double(key_ids::GeogPrimeMeridianLongGeoKey)
    {
        defn.pm_long_to_greenwich = pm_lon * defn.uom_angle_in_degrees;
    }

    // 11. Explicit GeogTOWGS84GeoKey
    if let Some(towgs) = get_doubles(key_ids::GeogTOWGS84GeoKey)
        && !towgs.is_empty()
    {
        let count = towgs.len().min(7);
        defn.towgs84[..count].copy_from_slice(&towgs[..count]);
        defn.towgs84_count = count;
    }

    // 12. Explicit ProjCoordTransGeoKey & GeoKey parameter extraction (libgeotiff 1.7.3+ rule)
    let explicit_ct = get_short(key_ids::ProjCoordTransGeoKey)
        .filter(|&ct| ct != KV_UNDEFINED && ct != KV_USER_DEFINED);
    if let Some(ct) = explicit_ct {
        defn.ct_projection = i32::from(ct);
        defn.proj_parm = [0.0; 10];
        let mut slots = ct_parm_id_slots(defn.ct_projection);
        let clear_scale = defn.ct_projection == 7
            && get_double(key_ids::ProjStdParallel1GeoKey).is_some()
            && get_double(key_ids::ProjScaleAtNatOriginGeoKey).is_none();
        if clear_scale {
            slots[4] = 0;
        }
        if defn.ct_projection == 7 && get_double(key_ids::ProjStdParallel1GeoKey).is_none() {
            slots[2] = 0;
        }
        defn.proj_parm_id[..7].copy_from_slice(&slots);
        defn.n_parms = if matches!(defn.ct_projection, 2 | 5 | 6 | 32767) || slots == [0; 7] {
            0
        } else {
            7
        };
        if defn.n_parms == 7 {
            populate_parms_from_geokeys(&mut defn, &get_double);
            if clear_scale {
                defn.proj_parm[4] = 0.0;
            }
        }
    } else if defn.projection != KV_USER_DEFINED_I32 {
        let mut slots = ct_parm_id_slots(defn.ct_projection);
        if matches!(defn.ct_projection, 18 | 22) {
            slots[4] = 0;
        } else if defn.ct_projection == 7 {
            if defn.projection == 9805 {
                slots[4] = 0;
            } else {
                slots[2] = 0;
            }
        }
        if defn.ct_projection == 26 {
            slots[0] = key_ids::ProjNatOriginLatGeoKey;
            slots[1] = key_ids::ProjNatOriginLongGeoKey;
        }
        defn.proj_parm_id[..7].copy_from_slice(&slots);
        defn.n_parms = 7;
    }

    defn
}

/// Map an EPSG conversion method code (`ProjTRF` `method_code`) to a `GeoTIFF` `CT_*` code.
#[must_use]
pub const fn epsg_method_to_ct(method_code: u16) -> i32 {
    match method_code {
        9807 => 1,
        9812 => 3,
        9813 => 4,
        9804 | 9805 | 9841 | 1024 | 1026 => 7,
        9802 | 9803 => 8,
        9801 => 9,
        9820 | 9821 | 1027 => 10,
        9822 => 11,
        9829 | 9810 => 15,
        9809 => 16,
        9823 | 9842 | 1028 | 1029 => 17,
        9806 => 18,
        9840 => 21,
        9818 => 22,
        9811 => 26,
        9808 => 27,
        9834 => 28,
        9816 => 32767,
        other => other as i32,
    }
}

const fn ct_parm_id_slots(ct: i32) -> [u16; 7] {
    match ct {
        1 | 9 | 16 | 18 | 22 | 27 => [
            key_ids::ProjNatOriginLatGeoKey,
            key_ids::ProjNatOriginLongGeoKey,
            0,
            0,
            key_ids::ProjScaleAtNatOriginGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        3 | 9815 => [
            key_ids::ProjCenterLatGeoKey,
            key_ids::ProjCenterLongGeoKey,
            key_ids::ProjAzimuthAngleGeoKey,
            key_ids::ProjRectifiedGridAngleGeoKey,
            key_ids::ProjScaleAtCenterGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        4 => [
            key_ids::ProjCenterLatGeoKey,
            key_ids::ProjCenterLongGeoKey,
            key_ids::ProjAzimuthAngleGeoKey,
            0,
            key_ids::ProjScaleAtCenterGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        7 => [
            key_ids::ProjNatOriginLatGeoKey,
            key_ids::ProjNatOriginLongGeoKey,
            key_ids::ProjStdParallel1GeoKey,
            0,
            key_ids::ProjScaleAtNatOriginGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        8 => [
            key_ids::ProjFalseOriginLatGeoKey,
            key_ids::ProjFalseOriginLongGeoKey,
            key_ids::ProjStdParallel1GeoKey,
            key_ids::ProjStdParallel2GeoKey,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        10 | 12 | 19 | 20 | 21 | 26 => [
            key_ids::ProjCenterLatGeoKey,
            key_ids::ProjCenterLongGeoKey,
            0,
            0,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        11 | 13 => [
            key_ids::ProjStdParallel1GeoKey,
            key_ids::ProjStdParallel2GeoKey,
            key_ids::ProjNatOriginLatGeoKey,
            key_ids::ProjNatOriginLongGeoKey,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        14 => [
            key_ids::ProjCenterLatGeoKey,
            key_ids::ProjCenterLongGeoKey,
            0,
            0,
            key_ids::ProjScaleAtNatOriginGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        15 => [
            key_ids::ProjNatOriginLatGeoKey,
            key_ids::ProjStraightVertPoleLongGeoKey,
            0,
            0,
            key_ids::ProjScaleAtNatOriginGeoKey,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        17 => [
            key_ids::ProjCenterLatGeoKey,
            key_ids::ProjCenterLongGeoKey,
            key_ids::ProjStdParallel1GeoKey,
            0,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        23..=25 => [
            0,
            key_ids::ProjCenterLongGeoKey,
            0,
            0,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        28 => [
            key_ids::ProjStdParallel1GeoKey,
            key_ids::ProjNatOriginLongGeoKey,
            0,
            0,
            0,
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseNorthingGeoKey,
        ],
        _ => [0; 7],
    }
}

fn first_key(get_double: &dyn Fn(u16) -> Option<f64>, keys: &[u16]) -> Option<f64> {
    keys.iter().find_map(|&k| get_double(k))
}

fn populate_parms_from_geokeys(defn: &mut GtifDefn, get_double: &dyn Fn(u16) -> Option<f64>) {
    let ang_to_deg = defn.uom_angle_in_degrees;
    let lin_to_m = defn.uom_length_in_meters;
    // libgeotiff 1.7.4 priority order for origin/false-easting/northing/scale keys,
    // combined with the 1.7.3+ rule normalizing all angular GeoKeys to decimal degrees.
    let nat_lat = first_key(
        get_double,
        &[
            key_ids::ProjNatOriginLatGeoKey,
            key_ids::ProjFalseOriginLatGeoKey,
            key_ids::ProjCenterLatGeoKey,
        ],
    )
    .unwrap_or(0.0)
        * ang_to_deg;
    let nat_lon = first_key(
        get_double,
        &[
            key_ids::ProjNatOriginLongGeoKey,
            key_ids::ProjFalseOriginLongGeoKey,
            key_ids::ProjCenterLongGeoKey,
        ],
    )
    .unwrap_or(0.0)
        * ang_to_deg;
    let sp1 = get_double(key_ids::ProjStdParallel1GeoKey).unwrap_or(0.0) * ang_to_deg;
    let sp2 = get_double(key_ids::ProjStdParallel2GeoKey).unwrap_or(0.0) * ang_to_deg;
    // ProjAzimuthAngleGeoKey is in GeogAzimuthUnits (default degrees), not GeogAngularUnits.
    let az = get_double(key_ids::ProjAzimuthAngleGeoKey).unwrap_or(0.0);
    let rect_grid =
        get_double(key_ids::ProjRectifiedGridAngleGeoKey).map_or(90.0, |v| v * ang_to_deg);
    let pole_lon = first_key(
        get_double,
        &[
            key_ids::ProjStraightVertPoleLongGeoKey,
            key_ids::ProjNatOriginLongGeoKey,
            key_ids::ProjCenterLongGeoKey,
        ],
    )
    .unwrap_or(0.0)
        * ang_to_deg;
    let scale = first_key(
        get_double,
        &[
            key_ids::ProjScaleAtNatOriginGeoKey,
            key_ids::ProjScaleAtCenterGeoKey,
        ],
    )
    .unwrap_or(1.0);
    let fe = first_key(
        get_double,
        &[
            key_ids::ProjFalseEastingGeoKey,
            key_ids::ProjFalseOriginEastingGeoKey,
            key_ids::ProjCenterEastingGeoKey,
        ],
    )
    .unwrap_or(0.0)
        * lin_to_m;
    let fn_ = first_key(
        get_double,
        &[
            key_ids::ProjFalseNorthingGeoKey,
            key_ids::ProjFalseOriginNorthingGeoKey,
            key_ids::ProjCenterNorthingGeoKey,
        ],
    )
    .unwrap_or(0.0)
        * lin_to_m;

    defn.proj_parm[5] = fe;
    defn.proj_parm[6] = fn_;
    match defn.ct_projection {
        1 | 9 | 14 | 16 | 18 | 22 | 27 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[4] = scale;
        }
        3 | 9815 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[2] = az;
            defn.proj_parm[3] = rect_grid;
            defn.proj_parm[4] = scale;
        }
        4 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[2] = az;
            defn.proj_parm[4] = scale;
        }
        7 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[2] = sp1;
            defn.proj_parm[4] = scale;
        }
        8 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[2] = sp1;
            defn.proj_parm[3] = sp2;
        }
        10 | 12 | 19 | 20 | 21 | 26 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
        }
        11 | 13 => {
            defn.proj_parm[0] = sp1;
            defn.proj_parm[1] = sp2;
            defn.proj_parm[2] = nat_lat;
            defn.proj_parm[3] = nat_lon;
        }
        15 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = pole_lon;
            defn.proj_parm[4] = scale;
        }
        17 => {
            defn.proj_parm[0] = nat_lat;
            defn.proj_parm[1] = nat_lon;
            defn.proj_parm[2] = sp1;
        }
        23..=25 => {
            defn.proj_parm[1] = nat_lon;
        }
        28 => {
            defn.proj_parm[0] = sp1;
            defn.proj_parm[1] = nat_lon;
        }
        _ => {}
    }
}
