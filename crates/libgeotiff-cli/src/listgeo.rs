// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Implementation of `listgeo`: inspects `GeoTIFF` keys, tags, normalized
//! projections, `PROJ.4` strings, corner coordinates, and `.tfw` worldfiles.

use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};

use libgeotiff_core::dict::{gtif_import, gtif_print_with_resolver, key_ids};
use libgeotiff_core::normalize::{
    gtif_dec_to_dms, gtif_get_defn_with_context, gtif_get_proj4_defn, gtif_print_defn_with_context,
    gtif_proj4_to_latlong,
};
use libgeotiff_core::{
    GeoTiff, RasterType, SimpleTags, TransformMethod, active_transform_method, image_to_pcs,
    pcs_to_image, raster_type,
};

use crate::host::tiff::{FileIo, IfdReadOptions, TiffFile, tag_ids};

use crate::host::{ProjEpsgResolver, TiffFileHost, extract_metadata, proj_context_from_dir};
use crate::worldfile::WorldFile;
use crate::{BoxedIo, CliError, Result};

/// Usage summary displayed on `-h`/`--help` or argument errors.
pub const USAGE: &str = "\
Usage: listgeo [options] [-st_test | <file.tif>]

Options:
  -d           Report lat/long corner coordinates in decimal degrees instead of DMS
  -tfw         Generate an ESRI .tfw worldfile alongside <file.tif>
  -proj4       Report the PROJ.4 definition string
  -no_norm     Skip normalized coordinate system and corner report
  -st_test     Run SimpleTags self-test and dump output (no input file required)
  -t <dir>     Override EPSG/PROJ data search directory
  -dir <n>     Inspect only 0-based IFD directory <n>
  -h, --help   Display this usage message
";

/// Parsed CLI options for `listgeo`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct ListGeoOptions {
    /// Report corner lat/long in decimal degrees (`-d`) instead of DMS.
    pub decimal_degrees: bool,
    /// Write ESRI `.tfw` worldfile (`-tfw`).
    pub write_tfw: bool,
    /// Print `PROJ.4 Definition:` line (`-proj4`).
    pub print_proj4: bool,
    /// Skip normalization report and corners (`-no_norm`).
    pub no_norm: bool,
    /// Execute `SimpleTags` test fixture (`-st_test`).
    pub st_test: bool,
    /// Override EPSG/PROJ database directory (`-t <dir>`).
    pub epsg_dir: Option<PathBuf>,
    /// Optional 0-based IFD directory index (`-dir <n>`).
    pub directory: Option<u32>,
    /// Input TIFF file path (`None` only with `-st_test` or `-h`).
    pub input_file: Option<PathBuf>,
    /// True when `-h`/`--help` was requested.
    pub show_help: bool,
}

/// Parses `listgeo` CLI arguments (without binary argv[0]).
pub fn parse_args(args: &[String]) -> Result<ListGeoOptions> {
    let mut opts = ListGeoOptions::default();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-d" => opts.decimal_degrees = true,
            "-tfw" => opts.write_tfw = true,
            "-proj4" => opts.print_proj4 = true,
            "-no_norm" => opts.no_norm = true,
            "-st_test" => opts.st_test = true,
            "-t" => {
                idx += 1;
                let Some(dir) = args.get(idx) else {
                    return Err(CliError::Usage(format!(
                        "listgeo: -t requires a directory argument\n{USAGE}"
                    )));
                };
                opts.epsg_dir = Some(PathBuf::from(dir));
            }
            "-dir" | "--dir" => {
                idx += 1;
                let Some(dir_str) = args.get(idx) else {
                    return Err(CliError::Usage(format!(
                        "listgeo: {arg} requires a non-negative directory index\n{USAGE}"
                    )));
                };
                let dir_idx = dir_str.parse::<u32>().map_err(|e| {
                    CliError::Usage(format!(
                        "listgeo: invalid directory index '{dir_str}': {e}\n{USAGE}"
                    ))
                })?;
                opts.directory = Some(dir_idx);
            }
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!(
                    "listgeo: unknown option '{other}'\n{USAGE}"
                )));
            }
            path => {
                if opts.input_file.is_some() {
                    return Err(CliError::Usage(format!(
                        "listgeo: unexpected extra argument '{path}'\n{USAGE}"
                    )));
                }
                opts.input_file = Some(PathBuf::from(path));
            }
        }
        idx += 1;
    }

    if !opts.st_test && opts.input_file.is_none() {
        return Err(CliError::Usage(format!(
            "listgeo: missing input TIFF file\n{USAGE}"
        )));
    }
    if opts.st_test && opts.input_file.is_some() {
        return Err(CliError::Usage(format!(
            "listgeo: -st_test does not take an input TIFF file\n{USAGE}"
        )));
    }
    if opts.st_test && opts.write_tfw {
        return Err(CliError::Usage(format!(
            "listgeo: -tfw cannot be used with -st_test\n{USAGE}"
        )));
    }

    Ok(opts)
}

/// Computes the `.tfw` output path corresponding to `tiff_path`.
#[must_use]
pub fn worldfile_path_for(tiff_path: &Path) -> PathBuf {
    let mut out = tiff_path.to_path_buf();
    if out.extension().is_some() {
        out.set_extension("tfw");
    } else {
        let mut os = out.into_os_string();
        os.push(".tfw");
        out = PathBuf::from(os);
    }
    out
}

/// Executes the `SimpleTags` path self-test (`-st_test`) and returns its formatted report.
pub fn run_simple_tags_test(opts: &ListGeoOptions) -> Result<String> {
    let ctx = proj_context_from_dir(opts.epsg_dir.as_deref())?;
    let resolver = ProjEpsgResolver(&ctx);

    let mut st = SimpleTags::create();
    {
        let mut gtif = GeoTiff::new(&mut st).expect("SimpleTags init");
        gtif.set_version_1_1().expect("SimpleTags version");
        for &(k, v) in &[
            (key_ids::GTModelTypeGeoKey, 1),
            (key_ids::GTRasterTypeGeoKey, 1),
            (key_ids::ProjectedCSTypeGeoKey, 32632),
        ] {
            gtif.key_set_short(k, v).expect("SimpleTags short key");
        }
        gtif.key_set_ascii(key_ids::GTCitationGeoKey, "SimpleTags Self-Test UTM 32N")
            .expect("SimpleTags ascii key");
        gtif.key_set_doubles(key_ids::GeogTOWGS84GeoKey, &[0.0, 0.0, 0.0])
            .expect("SimpleTags double key");
        gtif.write_keys().expect("SimpleTags write_keys");
    }
    let st_doubles = [
        (
            libgeotiff_core::tags::TIFFTAG_GEOPIXELSCALE,
            [10.0, 10.0, 0.0].as_slice(),
        ),
        (
            libgeotiff_core::tags::TIFFTAG_GEOTIEPOINTS,
            [0.0, 0.0, 0.0, 500_000.0, 5_000_000.0, 0.0].as_slice(),
        ),
    ];
    for (tag, vals) in st_doubles {
        st.set_doubles(tag, vals).expect("SimpleTags set_doubles");
    }

    let gtif_reloaded = GeoTiff::new(&mut st).expect("SimpleTags reload");
    let meta = extract_metadata_from_gtif(&gtif_reloaded);
    let printed = gtif_print_with_resolver(&meta, Some(&resolver));
    let imported = gtif_import(&printed).expect("SimpleTags round-trip import");
    debug_assert_eq!(imported.keys, meta.keys);

    let mut out = String::new();
    out.push_str("SimpleTags self-test passed.\n");
    out.push_str(&printed);
    if !opts.no_norm {
        let defn = gtif_get_defn_with_context(&gtif_reloaded, &ctx);
        out.push_str(&gtif_print_defn_with_context(
            Some(&gtif_reloaded),
            &defn,
            &ctx,
        ));
        if opts.print_proj4 {
            let p4 = gtif_get_proj4_defn(&defn);
            let _ = writeln!(out, "PROJ.4 Definition: {p4}");
        }
    }
    Ok(out)
}

/// Formats `listgeo` output (and optionally writes `.tfw`) for an open [`TiffFile`].
pub fn inspect_tiff_file(
    file: &mut TiffFile<BoxedIo>,
    opts: &ListGeoOptions,
    tiff_path: Option<&Path>,
) -> Result<String> {
    let ctx = proj_context_from_dir(opts.epsg_dir.as_deref())?;
    let resolver = ProjEpsgResolver(&ctx);

    let total_dirs = file.number_of_directories()?;
    let target_dirs: Vec<u32> = match opts.directory {
        Some(dir) => vec![dir],
        None => (0..total_dirs).collect(),
    };

    let mut out = String::new();
    let multi = target_dirs.len() > 1;
    let mut tfw_written = false;

    for dir_idx in target_dirs {
        if !file.set_directory(dir_idx)? {
            return Err(CliError::Usage(format!(
                "listgeo: requested directory {dir_idx} out of range (total {total_dirs})"
            )));
        }
        if multi {
            let _ = writeln!(out, "Directory {dir_idx}:");
        }

        let meta = extract_metadata(file)?;
        out.push_str(&gtif_print_with_resolver(&meta, Some(&resolver)));

        if opts.write_tfw
            && !tfw_written
            && let Some(path) = tiff_path
        {
            let mut host = TiffFileHost(file);
            if matches!(
                active_transform_method(&mut host),
                Ok(TransformMethod::ModelTransformation(_)
                    | TransformMethod::PixelScaleAndTiepoint { .. }
                    | TransformMethod::MultiTiepointAffine { .. })
            ) {
                let wf = WorldFile::from_host(&mut host)?;
                wf.write_file(&worldfile_path_for(path))?;
                tfw_written = true;
            } else if !multi || opts.directory.is_some() {
                return Err(CliError::GeoTiff(
                    libgeotiff_core::GeoTiffError::MissingGeoreference,
                ));
            }
        }

        if !opts.no_norm {
            let width = file
                .get_field(tag_ids::IMAGEWIDTH)
                .and_then(|v| v.first_u64())
                .unwrap_or(0);
            let height = file
                .get_field(tag_ids::IMAGELENGTH)
                .and_then(|v| v.first_u64())
                .unwrap_or(0);
            let mut gtif = GeoTiff::new(TiffFileHost(file))?;
            let defn = gtif_get_defn_with_context(&gtif, &ctx);
            out.push_str(&gtif_print_defn_with_context(Some(&gtif), &defn, &ctx));
            if opts.print_proj4 {
                let p4 = gtif_get_proj4_defn(&defn);
                if !p4.is_empty() {
                    let _ = writeln!(out, "PROJ.4 Definition: {p4}");
                }
            }
            if let Some(w) = u32::try_from(width).ok().filter(|&v| v > 0)
                && let Some(h) = u32::try_from(height).ok().filter(|&v| v > 0)
                && let Some(corners) = format_corners(&mut gtif, &defn, w, h, opts.decimal_degrees)
            {
                out.push_str(&corners);
            }
        }
    }

    if opts.write_tfw && !tfw_written {
        return Err(CliError::GeoTiff(
            libgeotiff_core::GeoTiffError::MissingGeoreference,
        ));
    }

    Ok(out)
}

/// Runs `listgeo` from parsed CLI args (excluding argv[0]), writing output to `out`.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<()> {
    let opts = parse_args(args)?;
    if opts.show_help {
        out.write_all(USAGE.as_bytes())?;
        return Ok(());
    }
    if opts.st_test {
        let report = run_simple_tags_test(&opts)?;
        out.write_all(report.as_bytes())?;
        return Ok(());
    }

    let path = opts
        .input_file
        .as_deref()
        .expect("parse_args requires input_file unless -h or -st_test");
    let io = FileIo::open(path)?;
    let mut tif = TiffFile::open_with_options(
        BoxedIo::new(io),
        "r",
        crate::cli_open_options(),
        IfdReadOptions::default(),
    )?;
    let report = inspect_tiff_file(&mut tif, &opts, Some(path))?;
    out.write_all(report.as_bytes())?;
    Ok(())
}

fn extract_metadata_from_gtif(gtif: &GeoTiff<'_>) -> libgeotiff_core::dict::GeoTiffMetadata {
    let ([version, key_revision, minor_revision], _) = gtif.directory_info();
    let mut keys = Vec::new();
    for (key, value) in gtif.keys() {
        let converted = match value {
            libgeotiff_core::GeoKeyValue::Short(v) => {
                libgeotiff_core::dict::GeoKeyValue::Short(v.clone())
            }
            libgeotiff_core::GeoKeyValue::Double(v) => {
                libgeotiff_core::dict::GeoKeyValue::Double(v.clone())
            }
            libgeotiff_core::GeoKeyValue::Ascii(b) => {
                libgeotiff_core::dict::GeoKeyValue::Ascii(String::from_utf8_lossy(b).into_owned())
            }
        };
        keys.push(libgeotiff_core::dict::GeoKeyEntry {
            key,
            value: converted,
        });
    }
    libgeotiff_core::dict::GeoTiffMetadata {
        version: libgeotiff_core::dict::GeoTiffVersion {
            version,
            key_revision,
            minor_revision,
        },
        tiepoints: Some(vec![0.0, 0.0, 0.0, 500_000.0, 5_000_000.0, 0.0]),
        pixel_scale: Some(vec![10.0, 10.0, 0.0]),
        transformation: None,
        keys,
    }
}

fn format_corners(
    gtif: &mut GeoTiff<'_>,
    defn: &libgeotiff_core::normalize::GtifDefn,
    width: u32,
    height: u32,
    decimal_degrees: bool,
) -> Option<String> {
    let shift = match raster_type(gtif) {
        RasterType::PixelIsArea => 0.0,
        RasterType::PixelIsPoint => -0.5,
    };
    let w = f64::from(width);
    let h = f64::from(height);
    let corner_defs = [
        ("Upper Left", shift, shift),
        ("Lower Left", shift, shift + h),
        ("Upper Right", shift + w, shift),
        ("Lower Right", shift + w, shift + h),
        ("Center", shift + w * 0.5, shift + h * 0.5),
    ];

    let host = gtif.host_mut();
    let method = active_transform_method(host).ok()?;
    if matches!(method, TransformMethod::MultiTiepointAffine { .. }) {
        return None;
    }

    let mut pcs_coords = Vec::with_capacity(corner_defs.len());
    for &(_, ix, iy) in &corner_defs {
        pcs_coords.push(image_to_pcs(host, ix, iy).ok()?);
    }
    pcs_to_image(host, pcs_coords[0].0, pcs_coords[0].1).ok()?;

    let latlong = if defn.model == 2 {
        Some(pcs_coords.clone())
    } else if defn.defn_set {
        let mut ll = pcs_coords.clone();
        gtif_proj4_to_latlong(defn, &mut ll).ok().map(|()| ll)
    } else {
        None
    };

    let mut out = String::from("\nCorner Coordinates:\n");
    for (idx, &(label, _, _)) in corner_defs.iter().enumerate() {
        let (x, y) = pcs_coords[idx];
        let _ = write!(out, "{label:<11} ({x:11.3},{y:11.3})");
        if let Some(ref ll) = latlong {
            let (lon, lat) = ll[idx];
            if decimal_degrees {
                let _ = write!(out, "  ({lon:.7}, {lat:.7})");
            } else {
                let lon_dms = gtif_dec_to_dms(lon, "Long", 2);
                let lat_dms = gtif_dec_to_dms(lat, "Lat", 2);
                let _ = write!(out, "  ({lon_dms}, {lat_dms})");
            }
        }
        out.push('\n');
    }
    Some(out)
}
