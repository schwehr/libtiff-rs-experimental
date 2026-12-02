// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Host adapter bridging [`tiff::TiffFile`] with `libgeotiff-core` and `proj-lite-rs`.

use std::path::Path;

use libgeotiff_core::dict::{EpsgDomain, EpsgNameResolver, GeoKeyEntry, GeoTiffMetadata};
use libgeotiff_core::normalize::{gtif_get_uom_angle_info_ex, gtif_get_uom_length_info_ex};
pub use libgeotiff_core::{GEOTIFF_TIFF_TAGS, TiffFileHost};
use libgeotiff_core::{GeoKeyValue as KeysGeoKeyValue, GeoTiff, tags};
pub use libtiff_core as tiff;
use proj_lite_rs::{PjCategory, ProjContext, proj_create_from_database, proj_get_name};
use tiff::{TagValue, TiffFile};

use crate::{BoxedIo, Result};

/// Removes all `GeoTIFF`-specific tags (`33550..=34737`) from the active directory of `file`.
pub fn strip_geotiff_tags(file: &mut TiffFile<BoxedIo>) {
    for &tag in GEOTIFF_TIFF_TAGS {
        let _ = file.unset_field(tag);
    }
}

/// Extracts [`GeoTiffMetadata`] from the active directory of `file` for formatting or copying.
pub fn extract_metadata(file: &mut TiffFile<BoxedIo>) -> Result<GeoTiffMetadata> {
    let tiepoints = read_doubles_field(file, u32::from(tags::TIFFTAG_GEOTIEPOINTS));
    let pixel_scale = read_doubles_field(file, u32::from(tags::TIFFTAG_GEOPIXELSCALE));
    let transformation = read_doubles_field(file, u32::from(tags::TIFFTAG_GEOTRANSMATRIX));

    let gtif = GeoTiff::new(TiffFileHost(file))?;
    let ([version, key_revision, minor_revision], _) = gtif.directory_info();
    let mut keys = Vec::new();
    for (key, value) in gtif.keys() {
        let converted = match value {
            KeysGeoKeyValue::Short(v) => libgeotiff_core::dict::GeoKeyValue::Short(v.clone()),
            KeysGeoKeyValue::Double(v) => libgeotiff_core::dict::GeoKeyValue::Double(v.clone()),
            KeysGeoKeyValue::Ascii(b) => {
                libgeotiff_core::dict::GeoKeyValue::Ascii(String::from_utf8_lossy(b).into_owned())
            }
        };
        keys.push(GeoKeyEntry {
            key,
            value: converted,
        });
    }

    Ok(GeoTiffMetadata {
        version: libgeotiff_core::dict::GeoTiffVersion {
            version,
            key_revision,
            minor_revision,
        },
        tiepoints,
        pixel_scale,
        transformation,
        keys,
    })
}

/// Replaces all `GeoTIFF` tags and `GeoKeys` on the active directory of `file` with `meta`.
pub fn install_metadata(file: &mut TiffFile<BoxedIo>, meta: &GeoTiffMetadata) -> Result<()> {
    strip_geotiff_tags(file);

    for (tag, vals) in [
        (tags::TIFFTAG_GEOPIXELSCALE, &meta.pixel_scale),
        (tags::TIFFTAG_GEOTIEPOINTS, &meta.tiepoints),
        (tags::TIFFTAG_GEOTRANSMATRIX, &meta.transformation),
    ] {
        if let Some(doubles) = vals {
            file.set_field(u32::from(tag), TagValue::Doubles(doubles.clone()))?;
        }
    }

    let mut gtif = GeoTiff::new(TiffFileHost(file))?;
    gtif.set_version_numbers(
        meta.version.version,
        meta.version.key_revision,
        meta.version.minor_revision,
    )?;
    for entry in &meta.keys {
        match &entry.value {
            libgeotiff_core::dict::GeoKeyValue::Short(v) => gtif.key_set_shorts(entry.key, v)?,
            libgeotiff_core::dict::GeoKeyValue::Double(v) => gtif.key_set_doubles(entry.key, v)?,
            libgeotiff_core::dict::GeoKeyValue::Ascii(s) => gtif.key_set_ascii(entry.key, s)?,
            libgeotiff_core::dict::GeoKeyValue::Other { .. } => {}
        }
    }
    gtif.write_keys()?;
    Ok(())
}

/// Constructs a [`ProjContext`] honoring an optional `-t <dir>` override directory.
pub fn proj_context_from_dir(dir: Option<&Path>) -> Result<ProjContext> {
    match dir {
        Some(path) => {
            if !path.is_dir() {
                return Err(crate::CliError::Usage(format!(
                    "EPSG/PROJ directory '{}' does not exist or is not a directory",
                    path.display()
                )));
            }
            ProjContext::with_search_paths([path]).map_err(|e| {
                crate::CliError::Usage(format!("failed to initialize PROJ data dir: {e}"))
            })
        }
        None => Ok(ProjContext::new()),
    }
}

/// [`EpsgNameResolver`] implementation backed by [`ProjContext`].
pub struct ProjEpsgResolver<'a>(pub &'a ProjContext);

impl EpsgNameResolver for ProjEpsgResolver<'_> {
    fn resolve_epsg_name(&self, domain: EpsgDomain, code: i32) -> Option<String> {
        let code_u16 = u16::try_from(code).ok()?;
        let code_str = code.to_string();
        match domain {
            EpsgDomain::Crs => {
                proj_create_from_database(self.0, "EPSG", &code_str, PjCategory::Crs, false)
                    .ok()
                    .and_then(|obj| proj_get_name(&obj).map(str::to_owned))
            }
            EpsgDomain::Datum => proj_create_from_database(
                self.0,
                "EPSG",
                &code_str,
                PjCategory::GeodeticReferenceFrame,
                false,
            )
            .ok()
            .and_then(|obj| proj_get_name(&obj).map(str::to_owned))
            .or_else(|| {
                proj_create_from_database(
                    self.0,
                    "EPSG",
                    &code_str,
                    PjCategory::VerticalReferenceFrame,
                    false,
                )
                .ok()
                .and_then(|obj| proj_get_name(&obj).map(str::to_owned))
            }),
            EpsgDomain::PrimeMeridian => proj_create_from_database(
                self.0,
                "EPSG",
                &code_str,
                PjCategory::PrimeMeridian,
                false,
            )
            .ok()
            .and_then(|obj| proj_get_name(&obj).map(str::to_owned)),
            EpsgDomain::Ellipsoid => {
                proj_create_from_database(self.0, "EPSG", &code_str, PjCategory::Ellipsoid, false)
                    .ok()
                    .and_then(|obj| proj_get_name(&obj).map(str::to_owned))
            }
            EpsgDomain::CoordinateOperation => proj_create_from_database(
                self.0,
                "EPSG",
                &code_str,
                PjCategory::CoordinateOperation,
                false,
            )
            .ok()
            .and_then(|obj| proj_get_name(&obj).map(str::to_owned)),
            EpsgDomain::UnitOfMeasure => {
                if let Ok(u) = gtif_get_uom_length_info_ex(self.0, code_u16) {
                    Some(u.uom_name)
                } else {
                    gtif_get_uom_angle_info_ex(self.0, code_u16)
                        .ok()
                        .map(|u| u.uom_name)
                }
            }
        }
    }
}

fn read_doubles_field(file: &TiffFile<BoxedIo>, tag: u32) -> Option<Vec<f64>> {
    file.get_field(tag).and_then(|v| v.to_f64_lossy_vec())
}
