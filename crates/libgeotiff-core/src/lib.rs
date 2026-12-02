// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust `GeoTIFF` 1.0 and OGC `GeoTIFF` 1.1 core library:
//! - `XTIFF` tag definitions and extender hook chaining ([`xtiff`])
//! - `SimpleTags` in-memory tag storage ([`simple_tags`])
//! - [`GeoTiffHost`] abstraction and typed payloads ([`host`])
//! - `GeoKey` directory reader/writer ([`geokeys`])
//! - Raster <-> PCS affine & tiepoint coordinate transforms ([`trans`])
//! - Symbolic dictionaries, `GTIFPrint`, and `GTIFImport` ([`dict`])
//! - Projection normalization, `MapSys`, DMS formatting, and `PROJ.4` helpers ([`normalize`])

#![forbid(unsafe_code)]

pub mod dict;
pub mod geokeys;
pub mod host;
pub mod normalize;
pub mod simple_tags;
pub mod trans;
pub mod xtiff;

pub use dict::{
    BASE_GEO_KEY, END_GEO_KEY, EpsgDomain, EpsgNameResolver, GeoKeyEntry,
    GeoKeyValue as DictGeoKeyValue, GeoTiffImportError, GeoTiffMetadata, GeoTiffVersion,
    KV_UNDEFINED, KV_USER_DEFINED, PRIVATE_BASE_GEO_KEY, RESERVED_END_GEO_KEY, codes,
    epsg_domain_for_key, format_g15, gtif_import, gtif_import_lines, gtif_print, gtif_print_to,
    gtif_print_with_resolver, key_code, key_ids, key_name, key_name_ex, names, print_import,
    tag_code, tag_name, tiff_tags, type_code, type_name, value_code, value_name, value_name_ex,
};
pub use geokeys::{
    GEOTIFF_SPEC_1_0_KEY_REVISION, GEOTIFF_SPEC_1_0_MINOR_REVISION, GEOTIFF_SPEC_1_0_VERSION,
    GEOTIFF_SPEC_1_1_KEY_REVISION, GEOTIFF_SPEC_1_1_MINOR_REVISION, GEOTIFF_SPEC_1_1_VERSION,
    GV_CURRENT_VERSION, GeoKeyValue, GeoTiff, KeyEntry, KeyHeader, KeyInfo, MAX_KEY_INDEX,
    MAX_KEYS, MAX_VALUES,
};
pub use host::{
    CallbackHost, ErrorCallback, ErrorLevel, GEOTIFF_TIFF_TAGS, GTIFF_TYPE_SIZES, GeoTiffError,
    GeoTiffHost, MemoryTiffHost, TagData, TagType, TiffFileHost,
};
pub use normalize::{
    GtifDatumInfo, GtifDefn, GtifEllipsoidInfo, GtifGcsInfo, GtifPcsInfo, GtifPmInfo,
    GtifProjTrfInfo, GtifUomAngleInfo, GtifUomLengthInfo, MAPSYS_STATE_PLANE_27,
    MAPSYS_STATE_PLANE_83, MAPSYS_UTM_NORTH, MAPSYS_UTM_SOUTH, ModelType, NormalizeError,
    epsg_method_to_ct, gtif_angle_string_to_dd, gtif_angle_string_to_dd_with_context,
    gtif_angle_to_dd, gtif_angle_to_dd_with_context, gtif_dec_to_dms, gtif_get_datum_info,
    gtif_get_datum_info_ex, gtif_get_defn, gtif_get_defn_with_context, gtif_get_ellipsoid_info,
    gtif_get_ellipsoid_info_ex, gtif_get_gcs_info, gtif_get_gcs_info_ex, gtif_get_pcs_info,
    gtif_get_pcs_info_ex, gtif_get_pm_info, gtif_get_pm_info_ex, gtif_get_proj_trf_info,
    gtif_get_proj_trf_info_ex, gtif_get_proj4_defn, gtif_get_uom_angle_info,
    gtif_get_uom_angle_info_ex, gtif_get_uom_length_info, gtif_get_uom_length_info_ex,
    gtif_map_sys_to_pcs, gtif_map_sys_to_proj, gtif_pcs_to_map_sys, gtif_print_defn,
    gtif_print_defn_ex, gtif_print_defn_with_context, gtif_proj_to_map_sys,
    gtif_proj4_from_latlong, gtif_proj4_to_latlong, gtif_set_from_proj4,
};
pub use simple_tags::{SimpleTagKey, SimpleTagType, SimpleTagValue, SimpleTags};
pub use trans::{
    RasterType, TransformMethod, active_transform_method, image_to_pcs, image_to_pcs_3d,
    invert_4x4, pcs_to_image, pcs_to_image_3d, pcs_to_pixel_center, pixel_center_to_pcs,
    raster_type,
};
pub use xtiff::{
    PrintHookChain, TiffDirectoryTarget, TiffFieldType, XtiffExtender, XtiffFieldInfo,
    format_geotiff_directory, print_flags, tags, xtiff_field_info, xtiff_field_info_with_jpl,
};
