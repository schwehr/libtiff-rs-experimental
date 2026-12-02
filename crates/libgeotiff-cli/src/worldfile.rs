// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ESRI `.tfw` worldfile parsing, formatting, extraction, and `GeoTIFF` injection.
//!
//! Uses the standard ESRI 6-parameter pixel-center affine convention mapping
//! 0-based pixel centers `(c, r)` (where `c = 0, r = 0` corresponds to `GeoTIFF`
//! image coordinate `(0.5, 0.5)` for `PixelIsArea` or `(0.0, 0.0)` for
//! `PixelIsPoint`) to PCS coordinates:
//!
//! ```text
//! X = dx    * c + rot_x * r + x0
//! Y = rot_y * c + dy    * r + y0
//! ```

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use libgeotiff_core::{GeoTiff, GeoTiffHost, TagData, pixel_center_to_pcs, raster_type, tags};

use crate::{CliError, Result};

const SINGULAR_EPS: f64 = 1.0e-18;

/// Six-parameter ESRI `.tfw` worldfile affine transform using center-of-upper-left-pixel origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldFile {
    /// Line 1 (`A`): X-axis pixel scale (`dX / dcol`).
    pub dx: f64,
    /// Line 2 (`D`): Y change per column step (`dY / dcol`).
    pub rot_y: f64,
    /// Line 3 (`B`): X change per row step (`dX / drow`).
    pub rot_x: f64,
    /// Line 4 (`E`): Y-axis pixel scale (`dY / drow`, typically negative for north-up rasters).
    pub dy: f64,
    /// Line 5 (`C`): X coordinate of the center of the upper-left pixel `(0.5, 0.5)`.
    pub x0: f64,
    /// Line 6 (`F`): Y coordinate of the center of the upper-left pixel `(0.5, 0.5)`.
    pub y0: f64,
}

impl WorldFile {
    /// Constructs a validated [`WorldFile`], rejecting non-finite or singular transforms.
    pub fn new(dx: f64, rot_x: f64, rot_y: f64, dy: f64, x0: f64, y0: f64) -> Result<Self> {
        let wf = Self {
            dx,
            rot_y,
            rot_x,
            dy,
            x0,
            y0,
        };
        wf.validate()?;
        Ok(wf)
    }

    /// Parses ESRI `.tfw` text containing 6 numeric lines/tokens (`A, D, B, E, C, F`).
    pub fn parse_str(text: &str) -> Result<Self> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        if tokens.len() != 6 {
            return Err(CliError::WorldFile(format!(
                "expected 6 numeric parameters in worldfile, found {}",
                tokens.len()
            )));
        }
        let mut vals = [0.0_f64; 6];
        for (idx, tok) in tokens.iter().enumerate() {
            let parsed = tok.parse::<f64>().map_err(|e| {
                CliError::WorldFile(format!(
                    "invalid floating-point value at worldfile line {}: '{tok}' ({e})",
                    idx + 1
                ))
            })?;
            if !parsed.is_finite() {
                return Err(CliError::WorldFile(format!(
                    "non-finite value at worldfile line {}: '{tok}'",
                    idx + 1
                )));
            }
            vals[idx] = parsed;
        }
        // Standard ESRI .tfw line order: [0]=dx, [1]=rot_y, [2]=rot_x, [3]=dy, [4]=x0, [5]=y0.
        Self::new(vals[0], vals[2], vals[1], vals[3], vals[4], vals[5])
    }

    /// Reads and parses a `.tfw` worldfile from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let contents = crate::read_bounded_text_file(path).map_err(|e| {
            CliError::WorldFile(format!(
                "failed to read worldfile '{}': {e}",
                path.display()
            ))
        })?;
        Self::parse_str(&contents)
    }

    /// Verifies finiteness and a non-singular 2x2 Jacobian determinant.
    pub fn validate(&self) -> Result<()> {
        let params = [self.dx, self.rot_y, self.rot_x, self.dy, self.x0, self.y0];
        if params.iter().any(|v| !v.is_finite()) {
            return Err(CliError::WorldFile(
                "worldfile parameters must all be finite".to_owned(),
            ));
        }
        let det = self.dx * self.dy - self.rot_x * self.rot_y;
        if !det.is_finite() || det.abs() <= SINGULAR_EPS {
            return Err(CliError::WorldFile(format!(
                "degenerate worldfile affine transform (determinant {det})"
            )));
        }
        Ok(())
    }

    /// Extracts an ESRI worldfile from an existing [`GeoTiffHost`] respecting `GTRasterTypeGeoKey`
    /// (`(0.5, 0.5)` for `PixelIsArea`, `(0.0, 0.0)` for `PixelIsPoint`) via `pixel_center_to_pcs`.
    pub fn from_host(host: &mut dyn GeoTiffHost) -> Result<Self> {
        let mut gtif = GeoTiff::new(host)?;
        let (x0, y0) = pixel_center_to_pcs(&mut gtif, 0.0, 0.0)?;
        let (x_col, y_col) = pixel_center_to_pcs(&mut gtif, 1.0, 0.0)?;
        let (x_row, y_row) = pixel_center_to_pcs(&mut gtif, 0.0, 1.0)?;
        Self::new(x_col - x0, x_row - x0, y_col - y0, y_row - y0, x0, y0)
    }

    /// Formats the 6 parameters in canonical `libgeotiff` `WriteTFWFile` precision (`%24.10f`).
    #[must_use]
    pub fn format_tfw(&self) -> String {
        let mut out = String::with_capacity(160);
        for v in [self.dx, self.rot_y, self.rot_x, self.dy, self.x0, self.y0] {
            let clean = if v == 0.0 { 0.0 } else { v };
            let _ = writeln!(out, "{clean:24.10}");
        }
        out
    }

    /// Writes this worldfile in `.tfw` format to `path`.
    pub fn write_file(&self, path: &Path) -> Result<()> {
        fs::write(path, self.format_tfw())?;
        Ok(())
    }

    /// Returns `true` when the transform is north-up orthogonal (`rot_x == 0`, `rot_y == 0`,
    /// `dx > 0`, `dy < 0`) representable directly via `ModelPixelScaleTag` + `ModelTiepointTag`.
    #[must_use]
    pub fn is_orthogonal_north_up(&self) -> bool {
        self.rot_x == 0.0 && self.rot_y == 0.0 && self.dx > 0.0 && self.dy < 0.0
    }

    /// Injects this worldfile into `host`, respecting `GTRasterTypeGeoKey` (`0.5` offset for
    /// `PixelIsArea`, `0.0` for `PixelIsPoint`):
    /// - Orthogonal north-up transforms write `ModelPixelScaleTag (33550)` + `ModelTiepointTag (33922)`
    ///   with upper-left tiepoint `(0, 0)` adjusted from pixel center `(x0, y0)`, removing any stale
    ///   `ModelTransformationTag (34264)`.
    /// - Rotated, sheared, or non-north-up transforms write 4x4 `ModelTransformationTag (34264)`,
    ///   removing stale `ModelPixelScaleTag (33550)` and `ModelTiepointTag (33922)`.
    pub fn apply_to_host(&self, host: &mut dyn GeoTiffHost) -> Result<()> {
        self.validate()?;
        let shift = {
            let mut gtif = GeoTiff::new(&mut *host)?;
            raster_type(&mut gtif).center_offset()
        };
        if self.is_orthogonal_north_up() {
            let scale_y = -self.dy;
            let tie_x = self.x0 - shift * self.dx;
            let tie_y = self.y0 - shift * self.dy;
            if !scale_y.is_finite() || !tie_x.is_finite() || !tie_y.is_finite() {
                return Err(CliError::WorldFile(
                    "worldfile tiepoint calculation overflowed".to_owned(),
                ));
            }
            let _ = host.remove_tag(tags::TIFFTAG_INTERGRAPH_MATRIX)?;
            let _ = host.remove_tag(tags::TIFFTAG_GEOTRANSMATRIX)?;
            let scale = [self.dx, scale_y, 0.0];
            let tiepoint = [0.0, 0.0, 0.0, tie_x, tie_y, 0.0];
            for (tag, vals) in [
                (tags::TIFFTAG_GEOPIXELSCALE, scale.as_slice()),
                (tags::TIFFTAG_GEOTIEPOINTS, tiepoint.as_slice()),
            ] {
                host.set_tag(tag, TagData::Double(vals.to_vec()))?;
            }
        } else {
            let tx = self.x0 - shift * (self.dx + self.rot_x);
            let ty = self.y0 - shift * (self.rot_y + self.dy);
            if !tx.is_finite() || !ty.is_finite() {
                return Err(CliError::WorldFile(
                    "worldfile affine matrix calculation overflowed".to_owned(),
                ));
            }
            let _ = host.remove_tag(tags::TIFFTAG_INTERGRAPH_MATRIX)?;
            for tag in [tags::TIFFTAG_GEOPIXELSCALE, tags::TIFFTAG_GEOTIEPOINTS] {
                let _ = host.remove_tag(tag)?;
            }
            let matrix = [
                self.dx, self.rot_x, 0.0, tx, self.rot_y, self.dy, 0.0, ty, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ];
            host.set_tag(
                tags::TIFFTAG_GEOTRANSMATRIX,
                TagData::Double(matrix.to_vec()),
            )?;
        }
        Ok(())
    }
}
