// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Apache-2.0 `GeoTIFF` 1.0 and OGC `GeoTIFF` 1.1 symbolic dictionaries,
//! `GTIFPrint` text formatter, and `GTIFImport` text parser.

pub mod codes;
pub mod names;
pub mod print_import;

pub use codes::{
    BASE_GEO_KEY, END_GEO_KEY, GeoTiffVersion, KV_UNDEFINED, KV_USER_DEFINED, PRIVATE_BASE_GEO_KEY,
    RESERVED_END_GEO_KEY, TagType, key_ids, tiff_tags,
};
pub use names::{
    EpsgDomain, EpsgNameResolver, epsg_domain_for_key, key_code, key_name, key_name_ex, tag_code,
    tag_name, type_code, type_name, value_code, value_name, value_name_ex,
};
pub use print_import::{
    GeoKeyEntry, GeoKeyValue, GeoTiffImportError, GeoTiffMetadata, format_g15, gtif_import,
    gtif_import_lines, gtif_print, gtif_print_to, gtif_print_with_resolver,
};
