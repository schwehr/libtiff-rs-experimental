// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust `GeoTIFF` projection normalization, `MapSys` mapping, angular parsing/DMS
//! formatting, `GTIFPrintDefn`, and `PROJ.4` coordinate transformation integration.

use core::fmt;

use proj_lite_rs::{ProjError, ProjLiteError};

use crate::GeoTiffError;

pub mod angle;
pub mod defn;
pub mod info;
pub mod mapsys;
pub mod print;
pub mod proj4;

pub use angle::{
    gtif_angle_string_to_dd, gtif_angle_string_to_dd_with_context, gtif_angle_to_dd,
    gtif_angle_to_dd_with_context, gtif_dec_to_dms,
};
pub use defn::{GtifDefn, ModelType, epsg_method_to_ct, gtif_get_defn, gtif_get_defn_with_context};
pub use info::{
    GtifDatumInfo, GtifEllipsoidInfo, GtifGcsInfo, GtifPcsInfo, GtifPmInfo, GtifProjTrfInfo,
    GtifUomAngleInfo, GtifUomLengthInfo, gtif_get_datum_info, gtif_get_datum_info_ex,
    gtif_get_ellipsoid_info, gtif_get_ellipsoid_info_ex, gtif_get_gcs_info, gtif_get_gcs_info_ex,
    gtif_get_pcs_info, gtif_get_pcs_info_ex, gtif_get_pm_info, gtif_get_pm_info_ex,
    gtif_get_proj_trf_info, gtif_get_proj_trf_info_ex, gtif_get_uom_angle_info,
    gtif_get_uom_angle_info_ex, gtif_get_uom_length_info, gtif_get_uom_length_info_ex,
};
pub use mapsys::{
    MAPSYS_STATE_PLANE_27, MAPSYS_STATE_PLANE_83, MAPSYS_UTM_NORTH, MAPSYS_UTM_SOUTH,
    gtif_map_sys_to_pcs, gtif_map_sys_to_proj, gtif_pcs_to_map_sys, gtif_proj_to_map_sys,
};
pub use print::{gtif_print_defn, gtif_print_defn_ex, gtif_print_defn_with_context};
pub use proj4::{
    gtif_get_proj4_defn, gtif_proj4_from_latlong, gtif_proj4_to_latlong, gtif_set_from_proj4,
};

/// Unified error type returned by `libgeotiff-core` normalization, `PROJ.4`, and metadata helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizeError {
    /// Requested authority code, unit, datum, ellipsoid, PM, or CRS was not found.
    NotFound(String),
    /// Invalid argument or malformed input definition.
    InvalidArgument(String),
    /// Operation, projection method, or conversion is unsupported.
    Unsupported(String),
    /// Underlying `proj-lite-rs` database or math error.
    Proj(String),
    /// Underlying `GeoTIFF` directory mutation error.
    GeoTiff(String),
}

impl fmt::Display for NormalizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::Proj(msg) => write!(f, "proj error: {msg}"),
            Self::GeoTiff(msg) => write!(f, "geotiff error: {msg}"),
        }
    }
}

impl std::error::Error for NormalizeError {}

impl From<ProjLiteError> for NormalizeError {
    fn from(err: ProjLiteError) -> Self {
        match err {
            ProjLiteError::NotFound(msg) => Self::NotFound(msg),
            ProjLiteError::InvalidArgument(msg) => Self::InvalidArgument(msg),
            ProjLiteError::Unsupported(msg) => Self::Unsupported(msg),
            other => Self::Proj(other.to_string()),
        }
    }
}

impl From<ProjError> for NormalizeError {
    fn from(err: ProjError) -> Self {
        match err {
            ProjError::UnsupportedMethod(msg) => Self::Unsupported(msg),
            ProjError::UnknownIdentifier(msg) => Self::NotFound(msg),
            ProjError::InvalidParameter(msg) | ProjError::ParseError(msg) => {
                Self::InvalidArgument(msg)
            }
            other => Self::Proj(other.to_string()),
        }
    }
}

impl From<GeoTiffError> for NormalizeError {
    fn from(err: GeoTiffError) -> Self {
        Self::GeoTiff(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_error_variants_display() {
        let errs = [
            NormalizeError::from(ProjLiteError::NotFound("a".to_owned())),
            NormalizeError::from(ProjLiteError::InvalidArgument("b".to_owned())),
            NormalizeError::from(ProjLiteError::Unsupported("c".to_owned())),
            NormalizeError::from(ProjLiteError::DatabaseUnavailable("d".to_owned())),
            NormalizeError::from(ProjLiteError::Math(ProjError::ParseError("p".to_owned()))),
            NormalizeError::from(ProjError::UnsupportedMethod("u".to_owned())),
            NormalizeError::from(ProjError::UnknownIdentifier("k".to_owned())),
            NormalizeError::from(ProjError::InvalidParameter("i".to_owned())),
            NormalizeError::from(ProjError::ParseError("p2".to_owned())),
            NormalizeError::from(ProjError::OutOfDomain("o".to_owned())),
            NormalizeError::from(GeoTiffError::KeyNotFound(1024)),
        ];
        for e in &errs {
            assert!(!e.to_string().is_empty());
        }
        assert_eq!(errs[0].to_string(), "not found: a");
        assert_eq!(errs[1].to_string(), "invalid argument: b");
        assert_eq!(errs[2].to_string(), "unsupported: c");
        assert!(errs[3].to_string().starts_with("proj error: "));
        assert!(errs[8].to_string().starts_with("invalid argument: "));
        assert!(errs[10].to_string().starts_with("geotiff error: "));
    }
}
