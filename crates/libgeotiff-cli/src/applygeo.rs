// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Implementation of `applygeo`: injects an ESRI `.tfw` worldfile or a `listgeo`
//! metadata file (`Geotiff_Information:`) into an existing TIFF/`GeoTIFF` file
//! while preserving pixel data and unrelated TIFF tags.

use std::io::Write;
use std::path::PathBuf;

use libgeotiff_core::gtif_import;

use crate::host::tiff::{FileIo, IfdReadOptions, TiffFile};

use crate::host::{TiffFileHost, install_metadata};
use crate::worldfile::WorldFile;
use crate::{BoxedIo, CliError, Result};

/// Usage summary displayed on `-h`/`--help` or argument errors.
pub const USAGE: &str = "\
Usage: applygeo [-h|--help] <worldfile.tfw | metadata.geo> <file.tif>

Injects ESRI .tfw affine georeferencing (or a listgeo Geotiff_Information
metadata file) into an existing TIFF/GeoTIFF file in place while preserving
all pixel data and unrelated TIFF tags.
";

/// Parsed command-line arguments for `applygeo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyGeoArgs {
    /// Path to input `.tfw` worldfile or `.geo` metadata text file.
    pub source_file: PathBuf,
    /// Path to target TIFF/`GeoTIFF` file updated in place.
    pub tiff_file: PathBuf,
    /// True when `-h`/`--help` was requested.
    pub show_help: bool,
}

/// Parses `applygeo` CLI arguments (without binary argv[0]).
pub fn parse_args(args: &[String]) -> Result<ApplyGeoArgs> {
    let mut positional = Vec::new();
    for arg in args {
        if arg == "-h" || arg == "--help" {
            return Ok(ApplyGeoArgs {
                source_file: PathBuf::new(),
                tiff_file: PathBuf::new(),
                show_help: true,
            });
        }
        if arg.starts_with('-') && arg != "-" {
            return Err(CliError::Usage(format!(
                "applygeo: unknown option '{arg}'\n{USAGE}"
            )));
        }
        positional.push(PathBuf::from(arg));
    }

    if positional.len() != 2 {
        return Err(CliError::Usage(format!(
            "applygeo: expected 2 arguments (<world_or_meta_file> <file.tif>), got {}\n{USAGE}",
            positional.len()
        )));
    }

    Ok(ApplyGeoArgs {
        source_file: positional.remove(0),
        tiff_file: positional.remove(0),
        show_help: false,
    })
}

/// Applies `.tfw` or `.geo` metadata text directly to an openable [`BoxedIo`] TIFF stream.
pub fn apply_text_to_io(text: &str, io: BoxedIo) -> Result<()> {
    let is_geo_metadata = text.trim_start().starts_with("Geotiff_Information:");
    let mut tif = TiffFile::open_with_options(
        io,
        "r+",
        crate::cli_open_options(),
        IfdReadOptions::default(),
    )?;

    if is_geo_metadata {
        let meta = gtif_import(text)?;
        install_metadata(&mut tif, &meta)?;
    } else {
        let wf = WorldFile::parse_str(text)?;
        let mut host = TiffFileHost(&mut tif);
        wf.apply_to_host(&mut host)?;
    }

    let _ = tif.rewrite_directory()?;
    let _ = tif.close()?;
    Ok(())
}

/// Applies either a `.tfw` worldfile or `Geotiff_Information:` `.geo` text file to `tiff_path`.
pub fn apply_file_to_tiff(
    source_path: &std::path::Path,
    tiff_path: &std::path::Path,
) -> Result<()> {
    let text = crate::read_bounded_text_file(source_path).map_err(|e| {
        CliError::WorldFile(format!("failed to read '{}': {e}", source_path.display()))
    })?;
    let io = FileIo::open_rw(tiff_path)?;
    apply_text_to_io(&text, BoxedIo::new(io))
}

/// Runs `applygeo` with CLI arguments (excluding argv[0]), writing help to `out`.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<()> {
    let parsed = parse_args(args)?;
    if parsed.show_help {
        out.write_all(USAGE.as_bytes())?;
        return Ok(());
    }
    apply_file_to_tiff(&parsed.source_file, &parsed.tiff_file)
}
