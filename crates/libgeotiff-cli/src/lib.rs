// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust CLI utilities and testable library backends mirroring
//! `libgeotiff`'s `listgeo`, `applygeo`, and `geotifcp` tools (`S2-T13`).

#![forbid(unsafe_code)]

use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use crate::host::tiff::{self, OpenOptions, TiffIo};

pub mod applygeo;
pub mod geotifcp;
pub mod host;
pub mod listgeo;
pub mod worldfile;

/// Default memory limit in MiB (`256 MiB`) matching `libtiff-cli` tools.
pub(crate) const DEFAULT_MEM_LIMIT_MIB: u64 = 256;

/// Default single and cumulative memory allocation cap in bytes (`256 MiB`).
pub(crate) const DEFAULT_CLI_MAX_MEM_BYTES: u64 = DEFAULT_MEM_LIMIT_MIB * 1024 * 1024;

/// Maximum `.tfw` / `.geo` metadata text file size (`16 MiB`) permitted before pre-read rejection.
pub(crate) const MAX_METADATA_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Returns default bounded [`OpenOptions`] (`256 MiB` single & cumulative limits) for CLI tools.
#[must_use]
pub(crate) fn cli_open_options() -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(DEFAULT_CLI_MAX_MEM_BYTES),
        max_cumulated_mem_alloc: Some(DEFAULT_CLI_MAX_MEM_BYTES),
        max_compression_ratio: None,
        strip_chop: OpenOptions::default().strip_chop,
    }
}

/// Reads a UTF-8 metadata/worldfile text file after verifying its length does not exceed
/// [`MAX_METADATA_FILE_BYTES`].
pub(crate) fn read_bounded_text_file(path: &Path) -> std::io::Result<String> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_METADATA_FILE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "metadata file '{}' exceeds {MAX_METADATA_FILE_BYTES}-byte limit ({} bytes)",
                path.display(),
                meta.len()
            ),
        ));
    }
    fs::read_to_string(path)
}

/// Type-erased [`TiffIo`] stream wrapper avoiding duplicate generic monomorphizations
/// while allowing deterministic `FaultyIo` and `MemIo` injection alongside [`tiff::FileIo`].
pub struct BoxedIo(Box<dyn TiffIo>);

impl BoxedIo {
    /// Wraps any [`TiffIo`] backend in a heap-allocated trait object.
    #[must_use]
    pub fn new(inner: impl TiffIo + 'static) -> Self {
        Self(Box::new(inner))
    }
}

impl TiffIo for BoxedIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> tiff::Result<()> {
        self.0.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> tiff::Result<()> {
        self.0.write_at(offset, buf)
    }

    fn len(&self) -> tiff::Result<u64> {
        self.0.len()
    }

    fn truncate(&mut self, len: u64) -> tiff::Result<()> {
        self.0.truncate(len)
    }

    fn flush(&mut self) -> tiff::Result<()> {
        self.0.flush()
    }
}

/// Result alias returned by `libgeotiff-cli` operations.
pub type Result<T> = std::result::Result<T, CliError>;

/// Unified error type returned by `listgeo`, `applygeo`, `geotifcp`, and helpers.
#[derive(Debug)]
pub enum CliError {
    /// Invalid CLI flag, missing argument, or conflicting options.
    Usage(String),
    /// Standard I/O error.
    Io(std::io::Error),
    /// Underlying TIFF container or codec error from [`tiff`].
    Tiff(tiff::TiffError),
    /// Underlying `GeoTIFF` key or transform error from `libgeotiff-core`.
    GeoTiff(libgeotiff_core::GeoTiffError),
    /// `listgeo` text metadata import error from `libgeotiff-core`.
    Import(libgeotiff_core::GeoTiffImportError),
    /// `PROJ.4` or normalization error from `libgeotiff-core`.
    Normalize(libgeotiff_core::NormalizeError),
    /// Malformed or non-invertible ESRI `.tfw` worldfile.
    WorldFile(String),
    /// Unsupported or invalid compression specification.
    Codec(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => f.write_str(msg),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Tiff(err) => write!(f, "TIFF error: {err}"),
            Self::GeoTiff(err) => write!(f, "GeoTIFF error: {err}"),
            Self::Import(err) => write!(f, "metadata import error: {err}"),
            Self::Normalize(err) => write!(f, "normalization error: {err}"),
            Self::WorldFile(msg) => write!(f, "worldfile error: {msg}"),
            Self::Codec(msg) => write!(f, "codec error: {msg}"),
        }
    }
}

impl std::error::Error for CliError {}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<tiff::TiffError> for CliError {
    fn from(err: tiff::TiffError) -> Self {
        Self::Tiff(err)
    }
}

impl From<libgeotiff_core::GeoTiffError> for CliError {
    fn from(err: libgeotiff_core::GeoTiffError) -> Self {
        Self::GeoTiff(err)
    }
}

impl From<libgeotiff_core::GeoTiffImportError> for CliError {
    fn from(err: libgeotiff_core::GeoTiffImportError) -> Self {
        Self::Import(err)
    }
}

impl From<libgeotiff_core::NormalizeError> for CliError {
    fn from(err: libgeotiff_core::NormalizeError) -> Self {
        Self::Normalize(err)
    }
}

/// Executes a CLI entry point using `args`, routing stdout to `out` and diagnostics to `err`.
#[must_use]
pub fn run_cli_with_io<I, S>(
    args: I,
    out: &mut dyn Write,
    err: &mut dyn Write,
    entry: fn(&[String], &mut dyn Write) -> Result<()>,
) -> ExitCode
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let collected: Vec<String> = args.into_iter().map(Into::into).collect();
    match entry(&collected, out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            ExitCode::FAILURE
        }
    }
}
