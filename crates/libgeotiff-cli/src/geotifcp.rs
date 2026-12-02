// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Implementation of `geotifcp`: full `GeoTIFF` copy and re-encode utility
//! supporting metadata import (`-g`), `PROJ.4` assignment (`-4`), worldfile
//! attachment (`-e`), compression (`-c`), planar layout (`-p`), tiling
//! (`-t`/`-w`/`-l`), strip sizing (`-r`), and `BigTIFF` output (`-8`).

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libgeotiff_core::GeoTiff;
use libgeotiff_core::dict::{GeoTiffMetadata, gtif_import};
use libgeotiff_core::normalize::gtif_set_from_proj4;

use crate::host::tiff::{
    AllocTracker, ByteOrder, CodecOptionValue, ContainerFormat, FieldDomain, FileIo, HeaderKind,
    IfdReadOptions, OwnedAllocReservation, Photometric, PlanarConfig, TagValue, TiffError,
    TiffFile, compression, tag_ids,
};

use crate::host::{GEOTIFF_TIFF_TAGS, TiffFileHost, extract_metadata, install_metadata};
use crate::worldfile::WorldFile;
use crate::{BoxedIo, CliError, Result};

/// Usage summary displayed on `-h`/`--help` or argument errors.
pub const USAGE: &str = "\
Usage: geotifcp [options] <input.tif> <output.tif>

Options:
  -g <file>             Install GeoTIFF metadata text file (GTIFImport format)
  -4 <proj4>            Set GeoKeys from a PROJ.4 definition string
  -e <worldfile>        Attach ESRI .tfw affine georeferencing
  -c <scheme[:opts]>    Compression: none, packbits, lzw[:1|2|3],
                        zip|deflate[:1|2|3][:p#][:s#], rle, rlew,
                        g3[:1d|2d|fill], g4, lzma[:1|2|3][:p#],
                        zstd[:1|2|3][:p#], webp[:lossless][:p#],
                        jpeg[:r|rgb|raw|#], lerc[:#][:p#][:s#], jbig,
                        pixarlog[:q], sgilog, sgilog24
  -p <contig|separate>  Planar configuration
  -t [<w> <h>]          Write tiled output (default 256x256 or source/specified size)
  -w <width>            Tile width in pixels (implies -t)
  -l <length>           Tile length in pixels (implies -t)
  -s                    Write stripped output
  -r <rows>             Rows per strip (implies -s)
  -8                    Create BigTIFF output file
  -L                    Write little-endian output byte order
  -B                    Write big-endian output byte order
  -h, --help            Display this usage message
";

const DEFAULT_TILE_DIM: u32 = 256;

/// Parsed compression selection from `-c`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressionSpec {
    /// TIFF compression scheme constant (`tiff::compression::*`).
    pub scheme: u16,
    /// Optional predictor override (`1`, `2`, `3`).
    pub predictor: Option<u16>,
    /// Optional CCITT Group 3 options bitmask (`292`).
    pub group3_options: Option<u32>,
    /// Optional `ZipQuality` / `LZMAPreset` / `ZstdLevel` / `WebPLevel` / `LercVersion` / `PixarLogQuality`.
    pub level: Option<i32>,
    /// Optional `DeflateSubCodec` (`0=zlib`, `1=libdeflate`) or `LercAddCompression` (`0..=2`).
    pub subcodec: Option<i32>,
    /// Optional `JpegQuality` (`1..=100`).
    pub jpeg_quality: Option<i32>,
    /// Optional `JpegColorMode` (`0=raw`, `1=rgb`).
    pub jpeg_color_mode: Option<i32>,
    /// Optional `LercMaxZError`.
    pub lerc_max_z_error: Option<f64>,
    /// Optional `WebPLossless` (`0` or `1`).
    pub webp_lossless: Option<i32>,
}

impl CompressionSpec {
    /// Constructs a [`CompressionSpec`] with no codec sub-options.
    #[must_use]
    pub const fn simple(scheme: u16) -> Self {
        Self {
            scheme,
            predictor: None,
            group3_options: None,
            level: None,
            subcodec: None,
            jpeg_quality: None,
            jpeg_color_mode: None,
            lerc_max_z_error: None,
            webp_lossless: None,
        }
    }
}

/// Output storage geometry override.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutOverride {
    /// Preserve input file's stripped vs tiled layout.
    Preserve,
    /// Force tiled output with optional `(tile_width, tile_length)`.
    Tiled {
        /// Optional tile width override.
        width: Option<u32>,
        /// Optional tile length override.
        height: Option<u32>,
    },
    /// Force stripped output with optional `RowsPerStrip`.
    Stripped {
        /// Optional rows-per-strip override.
        rows_per_strip: Option<u32>,
    },
}

/// Parsed CLI options for `geotifcp`.
#[derive(Debug, Clone, PartialEq)]
pub struct GeotifcpOptions {
    /// Optional `listgeo` metadata file (`-g`).
    pub geo_file: Option<PathBuf>,
    /// Optional `PROJ.4` definition string (`-4`).
    pub proj4: Option<String>,
    /// Optional ESRI `.tfw` worldfile (`-e`).
    pub worldfile: Option<PathBuf>,
    /// Optional compression specification (`-c`).
    pub compression: Option<CompressionSpec>,
    /// Optional planar configuration override (`-p`).
    pub planar_config: Option<PlanarConfig>,
    /// Strip vs tile layout override (`-t`, `-w`, `-l`, `-s`, `-r`).
    pub layout: LayoutOverride,
    /// Write `BigTIFF` output (`-8`).
    pub bigtiff: bool,
    /// Optional byte-order override (`-L` or `-B`).
    pub byte_order: Option<ByteOrder>,
    /// Source TIFF input path.
    pub input_file: PathBuf,
    /// Destination TIFF output path.
    pub output_file: PathBuf,
    /// True when `-h`/`--help` was requested.
    pub show_help: bool,
}

impl Default for GeotifcpOptions {
    fn default() -> Self {
        Self {
            geo_file: None,
            proj4: None,
            worldfile: None,
            compression: None,
            planar_config: None,
            layout: LayoutOverride::Preserve,
            bigtiff: false,
            byte_order: None,
            input_file: PathBuf::new(),
            output_file: PathBuf::new(),
            show_help: false,
        }
    }
}

fn parse_predictor_opt(opt: &str, ctx: &str) -> Result<u16> {
    match opt {
        "1" => Ok(1),
        "2" => Ok(2),
        "3" => Ok(3),
        _ => Err(CliError::Codec(format!(
            "unsupported {ctx} predictor option ':{opt}' (expected :1, :2, or :3)"
        ))),
    }
}

fn parse_compression_option(head: &str, opt: &str, spec: &mut CompressionSpec) -> Result<()> {
    match spec.scheme {
        compression::LZW => {
            spec.predictor = Some(parse_predictor_opt(opt, "lzw")?);
        }
        compression::ADOBE_DEFLATE | compression::LZMA | compression::ZSTD => {
            if let Some(p) = opt.strip_prefix('p') {
                let lvl = p
                    .parse::<i32>()
                    .map_err(|_| CliError::Codec(format!("invalid {head} preset ':{opt}'")))?;
                spec.level = Some(lvl);
            } else if spec.scheme == compression::ADOBE_DEFLATE
                && let Some(s) = opt.strip_prefix('s')
            {
                let sub = s
                    .parse::<i32>()
                    .map_err(|_| CliError::Codec(format!("invalid zip subcodec ':{opt}'")))?;
                spec.subcodec = Some(sub);
            } else {
                spec.predictor = Some(parse_predictor_opt(opt, head)?);
            }
        }
        compression::WEBP => {
            if let Some(p) = opt.strip_prefix('p') {
                let lvl = p
                    .parse::<i32>()
                    .map_err(|_| CliError::Codec(format!("invalid webp preset ':{opt}'")))?;
                spec.level = Some(lvl);
            } else if opt == "lossless" {
                spec.webp_lossless = Some(1);
            } else {
                return Err(CliError::Codec(format!(
                    "unsupported WebP option ':{opt}' (expected :lossless or :p<0..=100>)"
                )));
            }
        }
        compression::CCITT_FAX3 => {
            let bits = spec.group3_options.get_or_insert(0);
            match opt {
                "1d" => *bits &= !1,
                "2d" => *bits |= 1,
                "fill" => *bits |= 4,
                _ => {
                    return Err(CliError::Codec(format!(
                        "unsupported Group 3 option ':{opt}' (expected :1d, :2d, or :fill)"
                    )));
                }
            }
        }
        compression::JPEG => match opt {
            "r" | "rgb" => spec.jpeg_color_mode = Some(1),
            "raw" => spec.jpeg_color_mode = Some(0),
            _ => {
                if let Ok(q) = opt.parse::<i32>()
                    && (1..=100).contains(&q)
                {
                    spec.jpeg_quality = Some(q);
                } else {
                    return Err(CliError::Codec(format!(
                        "unsupported JPEG option ':{opt}' (expected :r, :rgb, :raw, or 1..=100)"
                    )));
                }
            }
        },
        compression::LERC => {
            if let Some(p) = opt.strip_prefix('p') {
                let lvl = p
                    .parse::<i32>()
                    .map_err(|_| CliError::Codec(format!("invalid lerc preset ':{opt}'")))?;
                spec.level = Some(lvl);
            } else if let Some(s) = opt.strip_prefix('s') {
                let sub = s
                    .parse::<i32>()
                    .map_err(|_| CliError::Codec(format!("invalid lerc subcodec ':{opt}'")))?;
                spec.subcodec = Some(sub);
            } else if let Ok(err) = opt.parse::<f64>()
                && err.is_finite()
                && err >= 0.0
            {
                spec.lerc_max_z_error = Some(err);
            } else {
                return Err(CliError::Codec(format!(
                    "invalid lerc option ':{opt}' (expected :p#, :s#, or finite max_z_error >= 0)"
                )));
            }
        }
        compression::PIXARLOG => {
            if let Ok(q) = opt.parse::<i32>()
                && (1..=9).contains(&q)
            {
                spec.level = Some(q);
            } else {
                return Err(CliError::Codec(format!(
                    "unsupported PixarLog option ':{opt}' (expected quality 1..=9)"
                )));
            }
        }
        _ => {
            return Err(CliError::Codec(format!(
                "compression '{head}' does not accept option ':{opt}'"
            )));
        }
    }
    Ok(())
}

/// Parses a `-c <scheme[:opts]>` compression specification.
pub fn parse_compression_spec(raw: &str) -> Result<CompressionSpec> {
    let mut parts = raw.split(':');
    let head = parts.next().unwrap_or_default().to_ascii_lowercase();
    let opts: Vec<String> = parts.map(str::to_ascii_lowercase).collect();

    let scheme = match head.as_str() {
        "none" => compression::NONE,
        "packbits" => compression::PACKBITS,
        "lzw" => compression::LZW,
        "zip" | "deflate" => compression::ADOBE_DEFLATE,
        "rle" | "ccittrle" => compression::CCITT_RLE,
        "rlew" | "ccittrlew" => compression::CCITT_RLEW,
        "g3" | "ccittfax3" | "fax3" => compression::CCITT_FAX3,
        "g4" | "ccittfax4" | "fax4" => compression::CCITT_FAX4,
        "lzma" => compression::LZMA,
        "zstd" => compression::ZSTD,
        "webp" => compression::WEBP,
        "jpeg" => compression::JPEG,
        "lerc" => compression::LERC,
        "jbig" => compression::JBIG,
        "pixarlog" => compression::PIXARLOG,
        "sgilog" => compression::SGILOG,
        "sgilog24" => compression::SGILOG24,
        _ => {
            return Err(CliError::Codec(format!(
                "unknown compression specification '{raw}'"
            )));
        }
    };

    let mut spec = CompressionSpec::simple(scheme);
    for opt in opts {
        if opt.is_empty() {
            continue;
        }
        parse_compression_option(&head, &opt, &mut spec)?;
    }

    Ok(spec)
}

fn expand_short_flags(args: &[String], bool_flags: &str, value_flags: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut after_double_dash = false;
    let mut expect_value = false;

    for arg in args {
        if after_double_dash || expect_value {
            out.push(arg.clone());
            expect_value = false;
            continue;
        }
        if arg == "--" {
            out.push(arg.clone());
            after_double_dash = true;
            continue;
        }
        let Some(rest) = arg.strip_prefix('-') else {
            out.push(arg.clone());
            continue;
        };
        if rest.is_empty() || rest.starts_with('-') {
            out.push(arg.clone());
            continue;
        }
        for (idx, ch) in rest.char_indices() {
            if value_flags.contains(ch) {
                out.push(format!("-{ch}"));
                let tail = &rest[idx + ch.len_utf8()..];
                if tail.is_empty() {
                    expect_value = true;
                } else {
                    out.push(tail.to_owned());
                }
                break;
            }
            if bool_flags.contains(ch) {
                out.push(format!("-{ch}"));
            } else {
                if idx == 0 {
                    out.push(arg.clone());
                } else {
                    out.push(format!("-{}", &rest[idx..]));
                }
                break;
            }
        }
    }
    out
}

fn take_value<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| CliError::Usage(format!("geotifcp: {flag} requires an argument\n{USAGE}")))
}

fn parse_pos_u32(text: &str, flag: &str) -> Result<u32> {
    let Ok(val) = text.parse::<u32>() else {
        return Err(CliError::Usage(format!(
            "geotifcp: invalid {flag} value '{text}'\n{USAGE}"
        )));
    };
    if val == 0 {
        return Err(CliError::Usage(format!(
            "geotifcp: {flag} must be a positive integer\n{USAGE}"
        )));
    }
    Ok(val)
}

/// Parses `geotifcp` CLI arguments (without binary argv[0]).
pub fn parse_args(args: &[String]) -> Result<GeotifcpOptions> {
    let mut opts = GeotifcpOptions::default();
    let expanded = expand_short_flags(args, "hts8LB", "g4ecpwlr");
    let mut positional = Vec::new();
    let mut idx = 0usize;

    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            positional.extend(expanded[idx + 1..].iter().map(PathBuf::from));
            break;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-g" => opts.geo_file = Some(PathBuf::from(take_value(&expanded, &mut idx, "-g")?)),
            "-4" => opts.proj4 = Some(take_value(&expanded, &mut idx, "-4")?.to_owned()),
            "-e" => opts.worldfile = Some(PathBuf::from(take_value(&expanded, &mut idx, "-e")?)),
            "-c" => {
                opts.compression = Some(parse_compression_spec(take_value(
                    &expanded, &mut idx, "-c",
                )?)?);
            }
            "-p" => {
                let val = take_value(&expanded, &mut idx, "-p")?.to_ascii_lowercase();
                opts.planar_config = Some(match val.as_str() {
                    "contig" => PlanarConfig::Contig,
                    "separate" => PlanarConfig::Separate,
                    _ => {
                        return Err(CliError::Usage(format!(
                            "geotifcp: invalid -p planar config '{val}' (expected contig or separate)\n{USAGE}"
                        )));
                    }
                });
            }
            "-t" => {
                let cur_dims = match opts.layout {
                    LayoutOverride::Stripped { .. } => {
                        return Err(CliError::Usage(format!(
                            "geotifcp: cannot combine tiled (-t) with stripped (-s/-r)\n{USAGE}"
                        )));
                    }
                    LayoutOverride::Tiled { width, height } => (width, height),
                    LayoutOverride::Preserve => (None, None),
                };
                // Support both `-t <w> <h> <in> <out>` and bare `-t ... <in> <out>`.
                let remaining = expanded.len().saturating_sub(idx + 1);
                if remaining >= 4
                    && let (Ok(w), Ok(h)) = (
                        expanded[idx + 1].parse::<u32>(),
                        expanded[idx + 2].parse::<u32>(),
                    )
                {
                    if w == 0 || h == 0 {
                        return Err(CliError::Usage(format!(
                            "geotifcp: -t dimensions must be positive\n{USAGE}"
                        )));
                    }
                    opts.layout = LayoutOverride::Tiled {
                        width: Some(w),
                        height: Some(h),
                    };
                    idx += 2;
                } else {
                    opts.layout = LayoutOverride::Tiled {
                        width: cur_dims.0,
                        height: cur_dims.1,
                    };
                }
            }
            "-w" => {
                let w = parse_pos_u32(take_value(&expanded, &mut idx, "-w")?, "-w")?;
                match opts.layout {
                    LayoutOverride::Stripped { .. } => {
                        return Err(CliError::Usage(format!(
                            "geotifcp: cannot combine -w with stripped (-s/-r)\n{USAGE}"
                        )));
                    }
                    LayoutOverride::Tiled { height, .. } => {
                        opts.layout = LayoutOverride::Tiled {
                            width: Some(w),
                            height,
                        };
                    }
                    LayoutOverride::Preserve => {
                        opts.layout = LayoutOverride::Tiled {
                            width: Some(w),
                            height: None,
                        };
                    }
                }
            }
            "-l" => {
                let h = parse_pos_u32(take_value(&expanded, &mut idx, "-l")?, "-l")?;
                match opts.layout {
                    LayoutOverride::Stripped { .. } => {
                        return Err(CliError::Usage(format!(
                            "geotifcp: cannot combine -l with stripped (-s/-r)\n{USAGE}"
                        )));
                    }
                    LayoutOverride::Tiled { width, .. } => {
                        opts.layout = LayoutOverride::Tiled {
                            width,
                            height: Some(h),
                        };
                    }
                    LayoutOverride::Preserve => {
                        opts.layout = LayoutOverride::Tiled {
                            width: None,
                            height: Some(h),
                        };
                    }
                }
            }
            "-s" => match opts.layout {
                LayoutOverride::Tiled { .. } => {
                    return Err(CliError::Usage(format!(
                        "geotifcp: cannot combine -s with tiled (-t/-w/-l)\n{USAGE}"
                    )));
                }
                LayoutOverride::Stripped { .. } => {}
                LayoutOverride::Preserve => {
                    opts.layout = LayoutOverride::Stripped {
                        rows_per_strip: None,
                    };
                }
            },
            "-r" => {
                let rps = parse_pos_u32(take_value(&expanded, &mut idx, "-r")?, "-r")?;
                match opts.layout {
                    LayoutOverride::Tiled { .. } => {
                        return Err(CliError::Usage(format!(
                            "geotifcp: cannot combine -r with tiled (-t/-w/-l)\n{USAGE}"
                        )));
                    }
                    LayoutOverride::Stripped { .. } | LayoutOverride::Preserve => {
                        opts.layout = LayoutOverride::Stripped {
                            rows_per_strip: Some(rps),
                        };
                    }
                }
            }
            "-8" => opts.bigtiff = true,
            "-L" => opts.byte_order = Some(ByteOrder::Little),
            "-B" => opts.byte_order = Some(ByteOrder::Big),
            other if other.starts_with('-') => {
                return Err(CliError::Usage(format!(
                    "geotifcp: unknown option '{other}'\n{USAGE}"
                )));
            }
            path => positional.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if positional.len() != 2 {
        return Err(CliError::Usage(format!(
            "geotifcp: expected 2 positional arguments (<input.tif> <output.tif>), got {}\n{USAGE}",
            positional.len()
        )));
    }
    opts.input_file = positional.remove(0);
    opts.output_file = positional.remove(0);
    Ok(opts)
}

/// Copies and optionally re-encodes `src_io` into `dst_io` according to `opts`.
pub fn execute_with_io(opts: &GeotifcpOptions, src_io: BoxedIo, dst_io: BoxedIo) -> Result<()> {
    let imported_meta = match opts.geo_file.as_deref() {
        Some(path) => {
            let text = crate::read_bounded_text_file(path)?;
            Some(gtif_import(&text)?)
        }
        None => None,
    };
    let parsed_worldfile = opts
        .worldfile
        .as_deref()
        .map(WorldFile::from_file)
        .transpose()?;

    let open_opts = crate::cli_open_options();
    let mut src =
        TiffFile::open_with_options(src_io, "r", open_opts.clone(), IfdReadOptions::default())?;
    let total_dirs = src.number_of_directories()?;
    if total_dirs == 0 {
        return Err(CliError::Usage(format!(
            "geotifcp: input file '{}' contains no TIFF directories",
            opts.input_file.display()
        )));
    }

    let out_byte_order = opts.byte_order.unwrap_or_else(|| src.format().byte_order);
    let out_format = ContainerFormat {
        byte_order: out_byte_order,
        kind: if opts.bigtiff {
            HeaderKind::BigTiff
        } else {
            HeaderKind::Classic
        },
    };
    let mut dst = TiffFile::create(dst_io, out_format, open_opts)?;

    for dir_idx in 0..total_dirs {
        let _ = src.set_directory(dir_idx)?;
        let (meta_arg, p4_arg, wf_arg) = if dir_idx == 0 {
            (
                imported_meta.as_ref(),
                opts.proj4.as_deref(),
                parsed_worldfile.as_ref(),
            )
        } else {
            (None, None, None)
        };
        copy_single_directory(&mut src, &mut dst, opts, meta_arg, p4_arg, wf_arg)?;
        let _ = dst.write_directory()?;
    }

    let _ = dst.close()?;
    Ok(())
}

#[cfg(unix)]
fn paths_alias(input: &Path, output: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    matches!(
        (fs::metadata(input), fs::metadata(output)),
        (Ok(in_meta), Ok(out_meta))
            if in_meta.dev() == out_meta.dev() && in_meta.ino() == out_meta.ino()
    )
}

#[cfg(not(unix))]
fn paths_alias(input: &Path, output: &Path) -> bool {
    matches!(
        (fs::canonicalize(input), fs::canonicalize(output)),
        (Ok(in_canon), Ok(out_canon)) if in_canon == out_canon
    )
}

/// Copies and optionally re-encodes `opts.input_file` into `opts.output_file`.
pub fn execute(opts: &GeotifcpOptions) -> Result<()> {
    if paths_alias(&opts.input_file, &opts.output_file) {
        return Err(CliError::Usage(format!(
            "geotifcp: input and output paths refer to the same file '{}'",
            opts.output_file.display()
        )));
    }
    let src_io = BoxedIo::new(FileIo::open(&opts.input_file)?);
    let dst_io = BoxedIo::new(FileIo::create(&opts.output_file)?);
    execute_with_io(opts, src_io, dst_io)
}

/// Runs `geotifcp` with CLI args (excluding argv[0]), writing usage to `out`.
pub fn run(args: &[String], out: &mut dyn Write) -> Result<()> {
    let opts = parse_args(args)?;
    if opts.show_help {
        out.write_all(USAGE.as_bytes())?;
        return Ok(());
    }
    execute(&opts)
}

fn is_skipped_copy_tag(tag: u32) -> bool {
    if GEOTIFF_TIFF_TAGS.contains(&tag) {
        return true;
    }
    matches!(
        tag,
        tag_ids::STRIPOFFSETS
            | tag_ids::STRIPBYTECOUNTS
            | tag_ids::TILEOFFSETS
            | tag_ids::TILEBYTECOUNTS
            | tag_ids::ROWSPERSTRIP
            | tag_ids::TILEWIDTH
            | tag_ids::TILELENGTH
            | tag_ids::COMPRESSION
            | tag_ids::PLANARCONFIG
            | tag_ids::PREDICTOR
            | tag_ids::GROUP3OPTIONS
            | tag_ids::GROUP4OPTIONS
            | tag_ids::FREEOFFSETS
            | tag_ids::FREEBYTECOUNTS
            | tag_ids::JPEGTABLES
            | tag_ids::LERC_PARAMETERS
            | tag_ids::SUBIFD
            | tag_ids::EXIFIFD
            | tag_ids::GPSIFD
            | tag_ids::INTEROPERABILITYIFD
    )
}

fn req_u32_field(file: &TiffFile<BoxedIo>, tag: u32, name: &str) -> Result<u32> {
    file.get_field(tag)
        .and_then(|v| v.first_u64())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| CliError::Usage(format!("TIFF directory missing or invalid {name}")))
}

fn opt_pos_u32_field(file: &TiffFile<BoxedIo>, tag: u32) -> Option<u32> {
    file.get_field(tag)
        .and_then(|v| v.first_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
}

fn to_usize(val: u32) -> usize {
    usize::try_from(val).expect("u32 fits usize")
}

fn copy_single_directory(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    opts: &GeotifcpOptions,
    imported_meta: Option<&GeoTiffMetadata>,
    proj4: Option<&str>,
    worldfile: Option<&WorldFile>,
) -> Result<()> {
    let width = req_u32_field(src, tag_ids::IMAGEWIDTH, "ImageWidth")?;
    let height = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
    let spp =
        u16::try_from(opt_pos_u32_field(src, tag_ids::SAMPLESPERPIXEL).unwrap_or(1)).unwrap_or(1);

    let bps_vec = read_bps_vec(src, spp);
    let src_planar = match opt_pos_u32_field(src, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let dst_planar = opts.planar_config.unwrap_or(src_planar);

    // 1. Copy core layout tags in safe dependency order before sample-counted tags.
    let mut ordered_tags = vec![
        (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
        (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
        (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp])),
        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps_vec[0]])),
        (
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![dst_planar as u16]),
        ),
    ];

    // 2. Collect all other Main-domain tags excluding managed strile/compression/GeoTIFF/SubIFD tags.
    let mut main_tags = BTreeSet::new();
    for field in src.field_registry().all_fields() {
        if field.domain == FieldDomain::Main && field.tag < 65536 {
            let _ = main_tags.insert(field.tag);
        }
    }
    for tag in main_tags {
        if is_skipped_copy_tag(tag)
            || matches!(
                tag,
                tag_ids::IMAGEWIDTH
                    | tag_ids::IMAGELENGTH
                    | tag_ids::SAMPLESPERPIXEL
                    | tag_ids::BITSPERSAMPLE
            )
        {
            continue;
        }
        if let Some(val) = src.get_field(tag) {
            ordered_tags.push((tag, val.into_owned()));
        }
    }

    // 3. Configure destination compression & codec options.
    let src_comp = u16::try_from(
        opt_pos_u32_field(src, tag_ids::COMPRESSION).unwrap_or(u32::from(compression::NONE)),
    )
    .unwrap_or(compression::NONE);
    let comp_spec = if let Some(spec) = opts.compression {
        spec
    } else {
        let mut spec = CompressionSpec::simple(src_comp);
        if matches!(
            src_comp,
            compression::LZW
                | compression::ADOBE_DEFLATE
                | compression::DEFLATE
                | compression::PIXARLOG
                | compression::LZMA
                | compression::ZSTD
        ) {
            spec.predictor =
                opt_pos_u32_field(src, tag_ids::PREDICTOR).and_then(|v| u16::try_from(v).ok());
        }
        if src_comp == compression::CCITT_FAX3 {
            spec.group3_options = opt_pos_u32_field(src, tag_ids::GROUP3OPTIONS);
        }
        spec
    };
    if !dst.is_codec_configured(comp_spec.scheme) {
        return Err(CliError::Codec(format!(
            "compression scheme {} is not configured in tiff-raster-io",
            comp_spec.scheme
        )));
    }
    ordered_tags.push((
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![comp_spec.scheme]),
    ));
    if let Some(pred) = comp_spec.predictor {
        ordered_tags.push((tag_ids::PREDICTOR, TagValue::Shorts(vec![pred])));
    }
    if comp_spec.scheme == compression::CCITT_FAX3
        && let Some(g3) = comp_spec.group3_options
    {
        ordered_tags.push((tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![g3])));
    }

    // 4. Configure stripped vs tiled geometry on destination.
    let dst_layout = resolve_dst_layout(src, dst, opts.layout);
    match dst_layout {
        ResolvedLayout::Tiled {
            width: tw,
            height: th,
        } => {
            ordered_tags.push((tag_ids::TILEWIDTH, TagValue::Longs(vec![tw])));
            ordered_tags.push((tag_ids::TILELENGTH, TagValue::Longs(vec![th])));
        }
        ResolvedLayout::Stripped { rows_per_strip } => {
            ordered_tags.push((tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rows_per_strip])));
        }
    }

    for (tag, val) in ordered_tags {
        dst.set_field(tag, val)?;
    }

    apply_codec_options(dst, &comp_spec)?;

    // 5. Install requested (or preserved source) GeoTIFF metadata BEFORE writing any raster bytes.
    if let Some(meta) = imported_meta {
        install_metadata(dst, meta)?;
    } else if GEOTIFF_TIFF_TAGS.iter().any(|&tag| src.has_field(tag)) {
        let src_meta = extract_metadata(src)?;
        install_metadata(dst, &src_meta)?;
    }
    if let Some(p4) = proj4 {
        let mut gtif = GeoTiff::new(TiffFileHost(dst))?;
        gtif_set_from_proj4(&mut gtif, p4)?;
        gtif.write_keys()?;
    }
    if let Some(wf) = worldfile {
        let mut host = TiffFileHost(dst);
        wf.apply_to_host(&mut host)?;
    }

    // 6. Copy / re-encode raster pixels across strip/tile and contig/separate boundaries.
    copy_raster_pixels(
        src, dst, width, height, spp, &bps_vec, src_planar, dst_planar, dst_layout,
    )
}

fn apply_codec_options(dst: &mut TiffFile<BoxedIo>, spec: &CompressionSpec) -> Result<()> {
    let mut opts: Vec<(u32, CodecOptionValue)> = Vec::new();
    match spec.scheme {
        compression::ADOBE_DEFLATE | compression::DEFLATE => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::ZIPQUALITY, CodecOptionValue::I32(lvl)));
            }
            if let Some(sub) = spec.subcodec {
                opts.push((tag_ids::DEFLATE_SUBCODEC, CodecOptionValue::I32(sub)));
            }
        }
        compression::LZMA => {
            if let Some(lvl) = spec.level {
                let preset = u32::try_from(lvl).map_err(|_| {
                    CliError::Codec(format!("lzma preset {lvl} must be non-negative"))
                })?;
                opts.push((tag_ids::LZMAPRESET, CodecOptionValue::U32(preset)));
            }
        }
        compression::ZSTD => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::ZSTD_LEVEL, CodecOptionValue::I32(lvl)));
            }
        }
        compression::WEBP => {
            if let Some(lvl) = spec.level {
                opts.push((tag_ids::WEBP_LEVEL, CodecOptionValue::I32(lvl)));
            }
            if let Some(lossless) = spec.webp_lossless {
                opts.push((tag_ids::WEBP_LOSSLESS, CodecOptionValue::I32(lossless)));
            }
        }
        compression::JPEG => {
            if let Some(q) = spec.jpeg_quality {
                opts.push((tag_ids::JPEGQUALITY, CodecOptionValue::I32(q)));
            }
            if let Some(cm) = spec.jpeg_color_mode {
                opts.push((tag_ids::JPEGCOLORMODE, CodecOptionValue::I32(cm)));
            }
        }
        compression::LERC => {
            if let Some(sub) = spec.subcodec {
                let add = u32::try_from(sub).map_err(|_| {
                    CliError::Codec(format!("lerc add-compression {sub} must be non-negative"))
                })?;
                opts.push((tag_ids::LERC_ADD_COMPRESSION, CodecOptionValue::U32(add)));
            }
            if let Some(lvl) = spec.level {
                let tag = if spec.subcodec == Some(2) {
                    tag_ids::ZSTD_LEVEL
                } else {
                    tag_ids::ZIPQUALITY
                };
                opts.push((tag, CodecOptionValue::I32(lvl)));
            }
            if let Some(err) = spec.lerc_max_z_error {
                opts.push((tag_ids::LERC_MAXZERROR, CodecOptionValue::F64(err)));
            }
        }
        compression::PIXARLOG => {
            if let Some(q) = spec.level {
                opts.push((tag_ids::PIXARLOGQUALITY, CodecOptionValue::I32(q)));
            }
        }
        _ => {}
    }
    for (tag, val) in opts {
        dst.set_codec_option(tag, val)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedLayout {
    Tiled { width: u32, height: u32 },
    Stripped { rows_per_strip: u32 },
}

fn resolve_dst_layout(
    src: &TiffFile<BoxedIo>,
    dst: &TiffFile<BoxedIo>,
    override_layout: LayoutOverride,
) -> ResolvedLayout {
    let src_tw = opt_pos_u32_field(src, tag_ids::TILEWIDTH).unwrap_or(DEFAULT_TILE_DIM);
    let src_th = opt_pos_u32_field(src, tag_ids::TILELENGTH).unwrap_or(DEFAULT_TILE_DIM);
    let src_rps = opt_pos_u32_field(src, tag_ids::ROWSPERSTRIP);
    let default_rps = src_rps.unwrap_or_else(|| dst.default_strip_size(0).unwrap_or(1));

    match override_layout {
        LayoutOverride::Tiled { width, height } => ResolvedLayout::Tiled {
            width: width.unwrap_or(if src.is_tiled() {
                src_tw
            } else {
                DEFAULT_TILE_DIM
            }),
            height: height.unwrap_or(if src.is_tiled() {
                src_th
            } else {
                DEFAULT_TILE_DIM
            }),
        },
        LayoutOverride::Stripped { rows_per_strip } => ResolvedLayout::Stripped {
            rows_per_strip: rows_per_strip.unwrap_or(default_rps),
        },
        LayoutOverride::Preserve => {
            if src.is_tiled() {
                ResolvedLayout::Tiled {
                    width: src_tw,
                    height: src_th,
                }
            } else {
                ResolvedLayout::Stripped {
                    rows_per_strip: default_rps,
                }
            }
        }
    }
}

fn read_bps_vec(src: &TiffFile<BoxedIo>, spp: u16) -> Vec<u16> {
    let spp_usize = usize::from(spp);
    match src.get_field(tag_ids::BITSPERSAMPLE).as_deref() {
        Some(TagValue::Shorts(vals)) => {
            if vals.len() == spp_usize {
                vals.clone()
            } else {
                vec![vals.first().copied().unwrap_or(1); spp_usize]
            }
        }
        _ => vec![1; spp_usize],
    }
}

#[derive(Debug)]
struct TrackedVec {
    data: Vec<u8>,
    _res: Option<OwnedAllocReservation>,
}

impl TrackedVec {
    #[cfg(test)]
    const fn untracked(data: Vec<u8>) -> Self {
        Self { data, _res: None }
    }
}

impl Deref for TrackedVec {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl DerefMut for TrackedVec {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

fn effective_cli_tracker(file: &TiffFile<BoxedIo>) -> Arc<AllocTracker> {
    let tracker = file.tracker_arc();
    if tracker.is_capped() {
        tracker
    } else {
        Arc::new(AllocTracker::new(&crate::cli_open_options()))
    }
}

fn try_alloc_zeroed(len: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    if data.try_reserve_exact(len).is_err() {
        let bytes = u64::try_from(len).unwrap_or(u64::MAX);
        return Err(CliError::Tiff(TiffError::AllocationLimitExceeded {
            requested: bytes,
            limit: 0,
        }));
    }
    data.resize(len, 0u8);
    Ok(data)
}

fn alloc_tracked_bytes(tracker: &Arc<AllocTracker>, len: usize) -> Result<TrackedVec> {
    let bytes_u64 = u64::try_from(len).unwrap_or(u64::MAX);
    let res = tracker.try_alloc_owned(bytes_u64)?;
    let data = try_alloc_zeroed(len)?;
    Ok(TrackedVec {
        data,
        _res: Some(res),
    })
}

fn checked_mul_msg(a: usize, b: usize, msg: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| CliError::Usage(msg.to_owned()))
}

fn is_subsampled_ycbcr(file: &TiffFile<BoxedIo>) -> bool {
    if file
        .get_field(tag_ids::PHOTOMETRIC)
        .and_then(|v| v.first_u64())
        != Some(u64::from(Photometric::YCbCr as u16))
    {
        return false;
    }
    !matches!(
        file.get_field_defaulted(tag_ids::YCBCRSUBSAMPLING)
            .as_deref(),
        Some(TagValue::Shorts(v)) if v.as_slice() == [1, 1]
    )
}

#[allow(clippy::too_many_arguments)]
fn copy_raster_pixels(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    spp: u16,
    bps: &[u16],
    src_planar: PlanarConfig,
    dst_planar: PlanarConfig,
    dst_layout: ResolvedLayout,
) -> Result<()> {
    let src_tiled = src.is_tiled();
    let tracker = effective_cli_tracker(src);
    if !src_tiled
        && matches!(dst_layout, ResolvedLayout::Stripped { .. })
        && src_planar == dst_planar
        && !is_subsampled_ycbcr(src)
        && let (Ok(src_row_bytes), Ok(dst_row_bytes)) = (src.vstrip_size(1), dst.vstrip_size(1))
        && src_row_bytes == dst_row_bytes
    {
        let planes = if src_planar == PlanarConfig::Separate {
            spp
        } else {
            1
        };
        let mut buf = alloc_tracked_bytes(&tracker, src_row_bytes)?;
        for plane in 0..planes {
            for row in 0..height {
                let _ = src.read_scanline(&mut buf, row, plane)?;
                dst.write_scanline(&buf, row, plane)?;
            }
        }
        return Ok(());
    }
    if !src_tiled
        && matches!(dst_layout, ResolvedLayout::Stripped { .. })
        && src_planar == dst_planar
        && is_subsampled_ycbcr(src)
        && let (Ok(src_ns), Ok(dst_ns), Ok(src_ss), Ok(dst_ss)) = (
            src.number_of_strips(),
            dst.number_of_strips(),
            src.strip_size(),
            dst.strip_size(),
        )
        && src_ns > 0
        && src_ns == dst_ns
        && src_ss > 0
        && src_ss == dst_ss
    {
        let mut strip_buf = alloc_tracked_bytes(&tracker, src_ss)?;
        for strip in 0..src_ns {
            let got = src.read_encoded_strip(strip, &mut strip_buf)?;
            let use_len = got.min(strip_buf.len());
            let _ = dst.write_encoded_strip(strip, &strip_buf[..use_len])?;
        }
        return Ok(());
    }

    if src_tiled
        && let ResolvedLayout::Tiled {
            width: dst_tw,
            height: dst_th,
        } = dst_layout
        && src_planar == dst_planar
        && opt_pos_u32_field(src, tag_ids::TILEWIDTH) == Some(dst_tw)
        && opt_pos_u32_field(src, tag_ids::TILELENGTH) == Some(dst_th)
        && let (Ok(src_tb), Ok(dst_tb), Ok(src_ntiles), Ok(dst_ntiles)) = (
            src.tile_size(),
            dst.tile_size(),
            src.number_of_tiles(),
            dst.number_of_tiles(),
        )
        && src_tb > 0
        && src_tb == dst_tb
        && src_ntiles > 0
        && src_ntiles == dst_ntiles
    {
        let mut tile_buf = alloc_tracked_bytes(&tracker, src_tb)?;
        for tile in 0..src_ntiles {
            let _ = src.read_encoded_tile(tile, &mut tile_buf)?;
            let _ = dst.write_encoded_tile(tile, &tile_buf)?;
        }
        return Ok(());
    }

    let mut plane_buffers =
        read_all_planes_tracked(src, width, height, spp, bps, src_planar, &tracker)?;
    if src_planar != dst_planar && spp > 1 {
        plane_buffers = convert_planar_buffers_tracked(
            &plane_buffers,
            width,
            height,
            bps,
            dst_planar,
            &tracker,
        )?;
    }
    write_all_planes_tracked(
        dst,
        &plane_buffers,
        width,
        height,
        spp,
        bps,
        dst_planar,
        dst_layout,
        &tracker,
    )
}

fn plane_bits_per_pixel_checked(bps: &[u16], planar: PlanarConfig, plane: u16) -> Result<usize> {
    match planar {
        PlanarConfig::Contig => Ok(bps.iter().copied().map(usize::from).sum()),
        PlanarConfig::Separate => bps
            .get(usize::from(plane))
            .copied()
            .map(usize::from)
            .ok_or_else(|| CliError::Usage("plane index exceeds BitsPerSample length".to_owned())),
    }
}

fn tile_slice_span_checked(x: u32, valid_cols: u32, bpp_plane: usize) -> Result<(usize, usize)> {
    let bit_off = checked_mul_msg(to_usize(x), bpp_plane, "tile bit offset overflows usize")?;
    let valid_bits = checked_mul_msg(to_usize(valid_cols), bpp_plane, "tile span overflows usize")?;
    Ok((bit_off / 8, valid_bits.div_ceil(8)))
}

fn tile_row_range(
    base_row: u32,
    row_off: u32,
    stride: usize,
    x_byte: usize,
    valid_bytes: usize,
) -> Option<std::ops::Range<usize>> {
    let row = to_usize(base_row) + to_usize(row_off);
    let start = row.checked_mul(stride)?.checked_add(x_byte)?;
    let end = start.checked_add(valid_bytes)?;
    Some(start..end)
}

#[allow(clippy::too_many_arguments)]
fn copy_tile_rows_checked(
    src: &[u8],
    src_stride: usize,
    src_y: u32,
    src_x_byte: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dst_y: u32,
    dst_x_byte: usize,
    copy_rows: u32,
    valid_bytes: usize,
) -> Result<()> {
    for r in 0..copy_rows {
        let (Some(src_range), Some(dst_range)) = (
            tile_row_range(src_y, r, src_stride, src_x_byte, valid_bytes),
            tile_row_range(dst_y, r, dst_stride, dst_x_byte, valid_bytes),
        ) else {
            return Err(CliError::Usage(
                "tile row offset overflows usize".to_owned(),
            ));
        };
        let (Some(src_slice), Some(dst_slice)) = (src.get(src_range), dst.get_mut(dst_range))
        else {
            return Err(CliError::Usage(
                "tile row slice exceeds buffer bounds".to_owned(),
            ));
        };
        dst_slice.copy_from_slice(src_slice);
    }
    Ok(())
}

type PlaneBuffers = (Vec<TrackedVec>, Vec<usize>);

fn read_all_planes_tracked(
    src: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    spp: u16,
    bps: &[u16],
    planar: PlanarConfig,
    tracker: &Arc<AllocTracker>,
) -> Result<PlaneBuffers> {
    if is_subsampled_ycbcr(src) {
        return Err(CliError::Usage(
            "reformatting layout or planar configuration on subsampled YCbCr (Photometric=6) is unsupported"
                .to_owned(),
        ));
    }
    let num_planes = if planar == PlanarConfig::Separate {
        spp
    } else {
        1
    };
    let h_usize = to_usize(height);
    let mut planes = Vec::with_capacity(usize::from(num_planes));
    let mut row_bytes_list = Vec::with_capacity(usize::from(num_planes));

    if src.is_tiled() {
        let tw = req_u32_field(src, tag_ids::TILEWIDTH, "TileWidth")?;
        let th = req_u32_field(src, tag_ids::TILELENGTH, "TileLength")?;
        let src_tile_row_bytes = src.tile_row_size()?;
        let src_tile_bytes = src.tile_size()?;
        let mut tile_buf = alloc_tracked_bytes(tracker, src_tile_bytes)?;

        for plane in 0..num_planes {
            let bpp_plane = plane_bits_per_pixel_checked(bps, planar, plane)?;
            let valid_full_row_bytes =
                checked_mul_msg(to_usize(width), bpp_plane, "row byte width overflows usize")?
                    .div_ceil(8);
            let plane_bytes = checked_mul_msg(
                h_usize,
                valid_full_row_bytes,
                "raster plane buffer size overflows usize",
            )?;
            let mut out = alloc_tracked_bytes(tracker, plane_bytes)?;
            let mut y = 0u32;
            while y < height {
                let copy_rows = (height - y).min(th);
                let mut x = 0u32;
                while x < width {
                    let valid_cols = (width - x).min(tw);
                    let tile = src.compute_tile(x, y, 0, plane)?;
                    let _ = src.read_encoded_tile(tile, &mut tile_buf)?;
                    let (dst_x_byte, valid_bytes) =
                        tile_slice_span_checked(x, valid_cols, bpp_plane)?;
                    copy_tile_rows_checked(
                        &tile_buf,
                        src_tile_row_bytes,
                        0,
                        0,
                        &mut out,
                        valid_full_row_bytes,
                        y,
                        dst_x_byte,
                        copy_rows,
                        valid_bytes,
                    )?;
                    x = x.saturating_add(tw);
                }
                y = y.saturating_add(th);
            }
            planes.push(out);
            row_bytes_list.push(valid_full_row_bytes);
        }
    } else {
        let row_bytes = src.vstrip_size(1)?;
        for plane in 0..num_planes {
            let plane_bytes = checked_mul_msg(
                h_usize,
                row_bytes,
                "raster plane buffer size overflows usize",
            )?;
            let mut out = alloc_tracked_bytes(tracker, plane_bytes)?;
            for row in 0..height {
                let start = to_usize(row) * row_bytes;
                let end = start + row_bytes;
                let _ = src.read_scanline(&mut out[start..end], row, plane)?;
            }
            planes.push(out);
            row_bytes_list.push(row_bytes);
        }
    }

    Ok((planes, row_bytes_list))
}

fn validate_plane_span(
    plane: &[u8],
    w: usize,
    h: usize,
    pixel_bytes: usize,
    src_stride: usize,
) -> Result<()> {
    let expected_stride = checked_mul_msg(w, pixel_bytes, "row stride overflows usize")?;
    let needed = checked_mul_msg(h, src_stride, "plane byte size overflows usize")?;
    if src_stride < expected_stride || plane.len() < needed {
        return Err(CliError::Usage(
            "source raster plane buffer is smaller than expected dimensions".to_owned(),
        ));
    }
    Ok(())
}

fn convert_planar_buffers_tracked(
    src_data: &PlaneBuffers,
    width: u32,
    height: u32,
    bps: &[u16],
    dst_planar: PlanarConfig,
    tracker: &Arc<AllocTracker>,
) -> Result<PlaneBuffers> {
    if bps.iter().any(|&b| !b.is_multiple_of(8)) {
        return Err(CliError::Usage(
            "changing PlanarConfig requires byte-aligned BitsPerSample (multiple of 8)".to_owned(),
        ));
    }
    let sample_bytes: Vec<usize> = bps.iter().map(|&b| usize::from(b / 8)).collect();
    let pixel_bytes: usize = sample_bytes.iter().copied().sum();
    let w = to_usize(width);
    let h = to_usize(height);

    match dst_planar {
        PlanarConfig::Separate => {
            let (Some(contig), Some(&src_stride)) = (src_data.0.first(), src_data.1.first()) else {
                return Err(CliError::Usage("missing contiguous plane data".to_owned()));
            };
            validate_plane_span(contig, w, h, pixel_bytes, src_stride)?;
            let mut out_planes = Vec::with_capacity(sample_bytes.len());
            let mut out_strides = Vec::with_capacity(sample_bytes.len());
            let mut sample_offset = 0usize;
            for &sb in &sample_bytes {
                let dst_stride = w * sb;
                let plane_bytes = h * dst_stride;
                let mut plane_buf = alloc_tracked_bytes(tracker, plane_bytes)?;
                for y in 0..h {
                    let row_src = &contig[y * src_stride..];
                    let row_dst = &mut plane_buf[y * dst_stride..];
                    for x in 0..w {
                        let s_off = x * pixel_bytes + sample_offset;
                        let d_off = x * sb;
                        row_dst[d_off..d_off + sb].copy_from_slice(&row_src[s_off..s_off + sb]);
                    }
                }
                sample_offset += sb;
                out_planes.push(plane_buf);
                out_strides.push(dst_stride);
            }
            Ok((out_planes, out_strides))
        }
        PlanarConfig::Contig => {
            if src_data.0.len() < sample_bytes.len() || src_data.1.len() < sample_bytes.len() {
                return Err(CliError::Usage(
                    "separate plane count does not match SamplesPerPixel".to_owned(),
                ));
            }
            for (s_idx, &sb) in sample_bytes.iter().enumerate() {
                validate_plane_span(&src_data.0[s_idx], w, h, sb, src_data.1[s_idx])?;
            }
            let dst_stride = checked_mul_msg(w, pixel_bytes, "contiguous stride overflows usize")?;
            let contig_bytes =
                checked_mul_msg(h, dst_stride, "contiguous buffer size overflows usize")?;
            let mut contig = alloc_tracked_bytes(tracker, contig_bytes)?;
            let mut sample_offset = 0usize;
            for (s_idx, &sb) in sample_bytes.iter().enumerate() {
                let plane_buf = &src_data.0[s_idx];
                let src_stride = src_data.1[s_idx];
                for y in 0..h {
                    let row_src = &plane_buf[y * src_stride..];
                    let row_dst = &mut contig[y * dst_stride..];
                    for x in 0..w {
                        let s_off = x * sb;
                        let d_off = x * pixel_bytes + sample_offset;
                        row_dst[d_off..d_off + sb].copy_from_slice(&row_src[s_off..s_off + sb]);
                    }
                }
                sample_offset += sb;
            }
            Ok((vec![contig], vec![dst_stride]))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_all_planes_tracked(
    dst: &mut TiffFile<BoxedIo>,
    data: &PlaneBuffers,
    width: u32,
    height: u32,
    spp: u16,
    bps: &[u16],
    planar: PlanarConfig,
    dst_layout: ResolvedLayout,
    tracker: &Arc<AllocTracker>,
) -> Result<()> {
    if is_subsampled_ycbcr(dst) {
        return Err(CliError::Usage(
            "reformatting layout or planar configuration on subsampled YCbCr (Photometric=6) is unsupported"
                .to_owned(),
        ));
    }
    let num_planes = if planar == PlanarConfig::Separate {
        spp
    } else {
        1
    };

    if let ResolvedLayout::Tiled {
        width: tw,
        height: th,
    } = dst_layout
    {
        let dst_tile_row_bytes = dst.tile_row_size()?;
        let dst_tile_bytes = dst.tile_size()?;
        let mut tile_buf = alloc_tracked_bytes(tracker, dst_tile_bytes)?;

        for plane in 0..num_planes {
            let p_idx = usize::from(plane);
            let plane_buf = &data.0[p_idx];
            let src_stride = data.1[p_idx];
            let bpp_plane = plane_bits_per_pixel_checked(bps, planar, plane)?;

            let mut y = 0u32;
            while y < height {
                let copy_rows = (height - y).min(th);
                let mut x = 0u32;
                while x < width {
                    let valid_cols = (width - x).min(tw);
                    tile_buf.fill(0);
                    let (src_x_byte, valid_bytes) =
                        tile_slice_span_checked(x, valid_cols, bpp_plane)?;
                    copy_tile_rows_checked(
                        plane_buf,
                        src_stride,
                        y,
                        src_x_byte,
                        &mut tile_buf,
                        dst_tile_row_bytes,
                        0,
                        0,
                        copy_rows,
                        valid_bytes,
                    )?;

                    let tile = dst.compute_tile(x, y, 0, plane)?;
                    let _ = dst.write_encoded_tile(tile, &tile_buf)?;
                    x = x.saturating_add(tw);
                }
                y = y.saturating_add(th);
            }
        }
    } else {
        let dst_row_bytes = dst.vstrip_size(1)?;
        for plane in 0..num_planes {
            let p_idx = usize::from(plane);
            let plane_buf = &data.0[p_idx];
            let src_stride = data.1[p_idx];
            let copy_len = dst_row_bytes.min(src_stride);
            let mut row_scratch = alloc_tracked_bytes(tracker, dst_row_bytes)?;
            for row in 0..height {
                let Some(src_slice) = to_usize(row)
                    .checked_mul(src_stride)
                    .and_then(|off| off.checked_add(copy_len).map(|end| off..end))
                    .and_then(|r| plane_buf.get(r))
                else {
                    return Err(CliError::Usage(
                        "scanline slice exceeds plane buffer bounds".to_owned(),
                    ));
                };
                row_scratch.fill(0);
                row_scratch[..copy_len].copy_from_slice(src_slice);
                dst.write_scanline(&row_scratch, row, plane)?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use libgeotiff_core::dict::GeoTiffVersion;

    use super::*;
    use crate::host::tiff::{MemIo, OpenOptions, TiffIo};

    fn make_mem_tiff() -> TiffFile<BoxedIo> {
        TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .expect("create mem tiff")
    }

    fn make_src_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut src = make_mem_tiff();
        src.set_field_u32(tag_ids::IMAGEWIDTH, w).unwrap();
        src.set_field_u32(tag_ids::IMAGELENGTH, h).unwrap();
        src.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
        src.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        src.set_field_u32(tag_ids::ROWSPERSTRIP, h).unwrap();
        let row = vec![0x5Au8; usize::try_from(w).unwrap()];
        for r in 0..h {
            src.write_scanline(&row, r, 0).unwrap();
        }
        let io = src.close().unwrap();
        let len = usize::try_from(io.len().unwrap()).unwrap();
        let mut bytes = vec![0u8; len];
        io.read_at(0, &mut bytes).unwrap();
        bytes
    }

    fn read_all_planes(
        src: &mut TiffFile<BoxedIo>,
        width: u32,
        height: u32,
        spp: u16,
        bps: &[u16],
        planar: PlanarConfig,
    ) -> Result<PlaneBuffers> {
        let tracker = effective_cli_tracker(src);
        read_all_planes_tracked(src, width, height, spp, bps, planar, &tracker)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_all_planes(
        dst: &mut TiffFile<BoxedIo>,
        data: &(Vec<Vec<u8>>, Vec<usize>),
        width: u32,
        height: u32,
        spp: u16,
        bps: &[u16],
        planar: PlanarConfig,
        dst_layout: ResolvedLayout,
    ) -> Result<()> {
        let tracker = effective_cli_tracker(dst);
        let tracked = (
            data.0
                .iter()
                .map(|v| TrackedVec::untracked(v.clone()))
                .collect(),
            data.1.clone(),
        );
        write_all_planes_tracked(
            dst, &tracked, width, height, spp, bps, planar, dst_layout, &tracker,
        )
    }

    fn assert_err<T>(res: Result<T>) {
        let err = res.err().expect("expected Err");
        assert!(!err.to_string().is_empty());
    }

    #[test]
    fn req_u32_field_and_copy_error_branches() {
        let mut empty = make_mem_tiff();
        assert_err(req_u32_field(&empty, tag_ids::IMAGEWIDTH, "ImageWidth"));

        // Exercise normal copy_single_directory / read_all_planes / write_all_planes paths in unit crate too.
        let src_bytes = make_src_bytes(4, 2);
        let norm_opts = GeotifcpOptions {
            compression: Some(CompressionSpec {
                predictor: Some(2),
                ..CompressionSpec::simple(compression::LZW)
            }),
            layout: LayoutOverride::Tiled {
                width: Some(16),
                height: Some(16),
            },
            ..Default::default()
        };
        execute_with_io(
            &norm_opts,
            BoxedIo::new(MemIo::read_only(src_bytes.clone())),
            BoxedIo::new(MemIo::new()),
        )
        .unwrap();

        // Separate + extra Main tag + Fax3 + LZW predictor preserve branches
        let mut sep_src = make_mem_tiff();
        sep_src.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        sep_src.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        sep_src.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
        sep_src.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        sep_src
            .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
            .unwrap();
        sep_src
            .set_field(tag_ids::ARTIST, TagValue::Ascii("test".into()))
            .unwrap();
        sep_src.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        for p in 0..3u16 {
            for r in 0..2u32 {
                sep_src.write_scanline(&[7u8; 8], r, p).unwrap();
            }
        }
        let sep_io = sep_src.close().unwrap();
        let sep_len = usize::try_from(sep_io.len().unwrap()).unwrap();
        let mut sep_bytes = vec![0u8; sep_len];
        sep_io.read_at(0, &mut sep_bytes).unwrap();
        let mut sep_r =
            TiffFile::open(BoxedIo::new(MemIo::read_only(sep_bytes.clone())), "r").unwrap();
        let mut sep_dst = make_mem_tiff();
        let g3_opts = GeotifcpOptions {
            compression: Some(CompressionSpec {
                group3_options: Some(1),
                ..CompressionSpec::simple(compression::CCITT_FAX3)
            }),
            ..Default::default()
        };
        // Separate 3-sample 8-bit Fax3 fails encode cleanly.
        assert!(
            copy_single_directory(&mut sep_r, &mut sep_dst, &g3_opts, None, None, None).is_err()
        );

        // Preserve-compression LZW+Predictor + Separate->Separate copy_single_directory
        let mut lzw_src = make_mem_tiff();
        lzw_src.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        lzw_src.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        lzw_src.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
        lzw_src.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        lzw_src
            .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
            .unwrap();
        lzw_src
            .set_field_u16(tag_ids::COMPRESSION, compression::LZW)
            .unwrap();
        lzw_src.set_field_u16(tag_ids::PREDICTOR, 2).unwrap();
        lzw_src.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        for p in 0..3u16 {
            for r in 0..2u32 {
                lzw_src.write_scanline(&[3u8; 4], r, p).unwrap();
            }
        }
        let lzw_io = lzw_src.close().unwrap();
        let lzw_len = usize::try_from(lzw_io.len().unwrap()).unwrap();
        let mut lzw_bytes = vec![0u8; lzw_len];
        lzw_io.read_at(0, &mut lzw_bytes).unwrap();
        let mut lzw_r = TiffFile::open(BoxedIo::new(MemIo::read_only(lzw_bytes)), "r").unwrap();
        let mut lzw_dst = make_mem_tiff();
        let lzw_tile_opts = GeotifcpOptions {
            layout: LayoutOverride::Tiled {
                width: Some(16),
                height: Some(16),
            },
            ..Default::default()
        };
        copy_single_directory(&mut lzw_r, &mut lzw_dst, &lzw_tile_opts, None, None, None).unwrap();

        // Unsupported codec branch in copy_single_directory
        let mut src_for_tiled =
            TiffFile::open(BoxedIo::new(MemIo::read_only(src_bytes.clone())), "r").unwrap();
        let bad_codec_opts = GeotifcpOptions {
            compression: Some(CompressionSpec::simple(59999)),
            ..Default::default()
        };
        assert_err(copy_single_directory(
            &mut src_for_tiled,
            &mut make_mem_tiff(),
            &bad_codec_opts,
            None,
            None,
            None,
        ));

        let mut dst_for_tiled = TiffFile::create(
            BoxedIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        copy_single_directory(
            &mut src_for_tiled,
            &mut dst_for_tiled,
            &norm_opts,
            Some(&GeoTiffMetadata {
                version: GeoTiffVersion {
                    version: 1,
                    key_revision: 1,
                    minor_revision: 0,
                },
                tiepoints: None,
                pixel_scale: None,
                transformation: None,
                keys: Vec::new(),
            }),
            Some("+proj=longlat +datum=WGS84"),
            Some(&WorldFile {
                dx: 1.0,
                rot_y: 0.0,
                rot_x: 0.0,
                dy: -1.0,
                x0: 0.0,
                y0: 0.0,
            }),
        )
        .unwrap();
        let _ = dst_for_tiled.write_directory().unwrap();
        let tiled_io = dst_for_tiled.close().unwrap();
        let tiled_len = usize::try_from(tiled_io.len().unwrap()).unwrap();
        let mut tiled_bytes = vec![0u8; tiled_len];
        tiled_io.read_at(0, &mut tiled_bytes).unwrap();
        let strip_opts = GeotifcpOptions {
            layout: LayoutOverride::Stripped {
                rows_per_strip: Some(2),
            },
            compression: Some(CompressionSpec {
                level: Some(5),
                ..CompressionSpec::simple(compression::PIXARLOG)
            }),
            ..Default::default()
        };
        execute_with_io(
            &strip_opts,
            BoxedIo::new(MemIo::read_only(tiled_bytes)),
            BoxedIo::new(MemIo::new()),
        )
        .unwrap();

        let mut dst = make_mem_tiff();
        let opts = GeotifcpOptions::default();
        assert_err(copy_single_directory(
            &mut empty, &mut dst, &opts, None, None, None,
        ));
        empty.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        assert_err(copy_single_directory(
            &mut empty, &mut dst, &opts, None, None, None,
        ));

        let src_bytes = make_src_bytes(4, 2);

        // Invalid tile dimension fails dst.set_field
        let bad_tile_opts = GeotifcpOptions {
            layout: LayoutOverride::Tiled {
                width: Some(7),
                height: Some(7),
            },
            ..Default::default()
        };
        assert_err(execute_with_io(
            &bad_tile_opts,
            BoxedIo::new(MemIo::read_only(src_bytes.clone())),
            BoxedIo::new(MemIo::new()),
        ));

        // Out-of-range PixarLog quality fails set_codec_option
        let bad_pixar_opts = GeotifcpOptions {
            compression: Some(CompressionSpec {
                level: Some(99),
                ..CompressionSpec::simple(compression::PIXARLOG)
            }),
            ..Default::default()
        };
        assert_err(execute_with_io(
            &bad_pixar_opts,
            BoxedIo::new(MemIo::read_only(src_bytes.clone())),
            BoxedIo::new(MemIo::new()),
        ));

        // Negative LZMA preset / LERC add-compression fail apply_codec_options cleanly
        let bad_lzma_opts = GeotifcpOptions {
            compression: Some(CompressionSpec {
                level: Some(-1),
                ..CompressionSpec::simple(compression::LZMA)
            }),
            ..Default::default()
        };
        assert_err(execute_with_io(
            &bad_lzma_opts,
            BoxedIo::new(MemIo::read_only(src_bytes.clone())),
            BoxedIo::new(MemIo::new()),
        ));
        let bad_lerc_opts = GeotifcpOptions {
            compression: Some(CompressionSpec {
                subcodec: Some(-1),
                ..CompressionSpec::simple(compression::LERC)
            }),
            ..Default::default()
        };
        assert_err(execute_with_io(
            &bad_lerc_opts,
            BoxedIo::new(MemIo::read_only(src_bytes.clone())),
            BoxedIo::new(MemIo::new()),
        ));

        // Invalid GeoTIFF metadata version fails install_metadata
        let mut src_ok = TiffFile::open(BoxedIo::new(MemIo::read_only(src_bytes)), "r").unwrap();
        let bad_meta = GeoTiffMetadata {
            version: GeoTiffVersion {
                version: 99,
                key_revision: 1,
                minor_revision: 0,
            },
            tiepoints: None,
            pixel_scale: None,
            transformation: None,
            keys: Vec::new(),
        };
        assert_err(copy_single_directory(
            &mut src_ok,
            &mut make_mem_tiff(),
            &opts,
            Some(&bad_meta),
            None,
            None,
        ));

        // Malformed GeoKeyDirectory tag fails GeoTiff::new
        let mut bad_gtif_dst = make_mem_tiff();
        bad_gtif_dst
            .set_field(34735, TagValue::Shorts(vec![1, 1, 0, 99]))
            .unwrap();
        assert_err(copy_single_directory(
            &mut src_ok,
            &mut bad_gtif_dst,
            &opts,
            None,
            Some("+proj=longlat +datum=WGS84"),
            None,
        ));

        // Corrupt GeoKeyDirectory tag in src fails extract_metadata when preserving GeoTIFF metadata
        let mut bad_gtif_src = make_mem_tiff();
        bad_gtif_src.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        bad_gtif_src.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        bad_gtif_src
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        bad_gtif_src
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        bad_gtif_src
            .set_field(34735, TagValue::Shorts(vec![99, 1, 0, 0]))
            .unwrap();
        assert_err(copy_single_directory(
            &mut bad_gtif_src,
            &mut make_mem_tiff(),
            &opts,
            None,
            None,
            None,
        ));

        // Singular worldfile fails apply_to_host
        let bad_wf = WorldFile {
            dx: 0.0,
            rot_y: 0.0,
            rot_x: 0.0,
            dy: 0.0,
            x0: 0.0,
            y0: 0.0,
        };
        assert_err(copy_single_directory(
            &mut src_ok,
            &mut make_mem_tiff(),
            &opts,
            None,
            None,
            Some(&bad_wf),
        ));
    }

    #[test]
    fn read_and_write_all_planes_error_branches() {
        // Allocator / checked arithmetic / OOB slice guard unit checks
        assert_err(try_alloc_zeroed(usize::MAX));
        assert_err(checked_mul_msg(usize::MAX, 2, "mul overflow"));
        assert_err(plane_bits_per_pixel_checked(
            &[8],
            PlanarConfig::Separate,
            1,
        ));
        assert_err(tile_slice_span_checked(u32::MAX, 1, usize::MAX));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            u32::MAX,
            0,
            &mut [0u8; 4],
            4,
            0,
            0,
            2,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            0,
            0,
            &mut [0u8; 4],
            4,
            u32::MAX,
            0,
            2,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            usize::MAX,
            0,
            0,
            &mut [0u8; 4],
            4,
            0,
            0,
            2,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            0,
            usize::MAX,
            &mut [0u8; 4],
            4,
            0,
            0,
            1,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            0,
            0,
            &mut [0u8; 4],
            usize::MAX,
            0,
            0,
            2,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            0,
            0,
            &mut [0u8; 4],
            4,
            0,
            usize::MAX,
            1,
            4,
        ));
        assert_err(copy_tile_rows_checked(
            &[0u8; 4],
            4,
            0,
            0,
            &mut [0u8; 4],
            4,
            0,
            0,
            1,
            8,
        ));
        assert_err(validate_plane_span(&[0u8; 4], 4, 2, 1, 2));
        assert_err(validate_plane_span(&[0u8; 4], usize::MAX, 2, 2, 2));
        assert_err(validate_plane_span(&[0u8; 4], 1, usize::MAX, 1, 2));
        assert!(tile_row_range(1, 0, usize::MAX, 0, 1).is_none());
        assert!(tile_row_range(0, 0, 1, usize::MAX, 1).is_none());
        assert!(tile_row_range(0, 0, 1, 1, usize::MAX).is_none());
        let tracker = Arc::new(AllocTracker::new(&crate::cli_open_options()));
        assert_err(alloc_tracked_bytes(&tracker, usize::MAX));
        let tiny_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(3),
            max_cumulated_mem_alloc: Some(3),
            ..Default::default()
        }));
        assert_err(convert_planar_buffers_tracked(
            &(Vec::new(), Vec::new()),
            4,
            2,
            &[8, 8],
            PlanarConfig::Separate,
            &tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(vec![TrackedVec::untracked(vec![0u8; 2])], vec![4]),
            4,
            2,
            &[8, 8],
            PlanarConfig::Separate,
            &tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(vec![TrackedVec::untracked(vec![0u8; 16])], vec![8]),
            4,
            2,
            &[8, 8],
            PlanarConfig::Separate,
            &tiny_tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(vec![TrackedVec::untracked(vec![0u8; 8])], vec![4]),
            u32::MAX,
            u32::MAX,
            &[8, 8],
            PlanarConfig::Separate,
            &tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(vec![TrackedVec::untracked(vec![0u8; 8])], vec![4]),
            4,
            2,
            &[8, 8],
            PlanarConfig::Contig,
            &tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(
                vec![
                    TrackedVec::untracked(vec![0u8; 2]),
                    TrackedVec::untracked(vec![0u8; 8]),
                ],
                vec![4, 4],
            ),
            4,
            2,
            &[8, 8],
            PlanarConfig::Contig,
            &tracker,
        ));
        assert_err(convert_planar_buffers_tracked(
            &(
                vec![
                    TrackedVec::untracked(vec![0u8; 8]),
                    TrackedVec::untracked(vec![0u8; 8]),
                ],
                vec![4, 4],
            ),
            4,
            2,
            &[8, 8],
            PlanarConfig::Contig,
            &tiny_tracker,
        ));
        assert_err(read_all_planes_tracked(
            &mut make_mem_tiff(),
            4,
            u32::MAX,
            1,
            &[8],
            PlanarConfig::Contig,
            &tiny_tracker,
        ));
        let mut tiny_strip_src = make_mem_tiff();
        tiny_strip_src
            .set_field_u32(tag_ids::IMAGEWIDTH, 4)
            .unwrap();
        tiny_strip_src
            .set_field_u32(tag_ids::IMAGELENGTH, 4)
            .unwrap();
        tiny_strip_src
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        tiny_strip_src
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        tiny_strip_src
            .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        tiny_strip_src
            .set_field_u32(tag_ids::ROWSPERSTRIP, 4)
            .unwrap();
        assert_err(read_all_planes_tracked(
            &mut tiny_strip_src,
            4,
            u32::MAX,
            1,
            &[8],
            PlanarConfig::Contig,
            &tiny_tracker,
        ));
        let mut tiny_tile_src = make_mem_tiff();
        tiny_tile_src
            .set_field_u32(tag_ids::IMAGEWIDTH, 16)
            .unwrap();
        tiny_tile_src
            .set_field_u32(tag_ids::IMAGELENGTH, 16)
            .unwrap();
        tiny_tile_src
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 2)
            .unwrap();
        tiny_tile_src
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        tiny_tile_src
            .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        tiny_tile_src
            .set_field_u16(tag_ids::PLANARCONFIG, 2)
            .unwrap();
        tiny_tile_src.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        tiny_tile_src
            .set_field_u32(tag_ids::TILELENGTH, 16)
            .unwrap();
        assert_err(read_all_planes_tracked(
            &mut tiny_tile_src,
            16,
            16,
            2,
            &[8],
            PlanarConfig::Separate,
            &tracker,
        ));
        assert_err(read_all_planes_tracked(
            &mut tiny_tile_src,
            16,
            16,
            2,
            &[8, 8],
            PlanarConfig::Separate,
            &tiny_tracker,
        ));
        let mut valid_tile_src = make_mem_tiff();
        valid_tile_src
            .set_field_u32(tag_ids::IMAGEWIDTH, 16)
            .unwrap();
        valid_tile_src
            .set_field_u32(tag_ids::IMAGELENGTH, 16)
            .unwrap();
        valid_tile_src
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        valid_tile_src
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        valid_tile_src
            .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
            .unwrap();
        valid_tile_src
            .set_field_u32(tag_ids::TILEWIDTH, 16)
            .unwrap();
        valid_tile_src
            .set_field_u32(tag_ids::TILELENGTH, 16)
            .unwrap();
        assert_err(read_all_planes_tracked(
            &mut valid_tile_src,
            u32::MAX,
            16,
            1,
            &[u16::MAX],
            PlanarConfig::Contig,
            &tracker,
        ));
        assert_err(read_all_planes_tracked(
            &mut valid_tile_src,
            1_000_000_000,
            u32::MAX,
            1,
            &[u16::MAX],
            PlanarConfig::Contig,
            &tracker,
        ));
        assert_err(write_all_planes_tracked(
            &mut tiny_tile_src,
            &(vec![TrackedVec::untracked(vec![0u8; 4])], vec![4]),
            16,
            16,
            2,
            &[8],
            PlanarConfig::Separate,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
            &tracker,
        ));
        assert_err(write_all_planes_tracked(
            &mut valid_tile_src,
            &(vec![TrackedVec::untracked(vec![0u8; 4])], vec![4]),
            u32::MAX,
            16,
            1,
            &[u16::MAX],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
            &tracker,
        ));
        assert_err(write_all_planes_tracked(
            &mut valid_tile_src,
            &(vec![TrackedVec::untracked(vec![0u8; 4])], vec![16]),
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
            &tracker,
        ));
        assert_err(write_all_planes_tracked(
            &mut tiny_strip_src,
            &(vec![TrackedVec::untracked(vec![0u8; 16])], vec![4]),
            4,
            4,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Stripped { rows_per_strip: 4 },
            &tiny_tracker,
        ));

        // Subsampled YCbCr rejected cleanly in read_all_planes / write_all_planes
        let mut ycbcr_tile = make_mem_tiff();
        ycbcr_tile.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        ycbcr_tile.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        ycbcr_tile
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 3)
            .unwrap();
        ycbcr_tile.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        ycbcr_tile
            .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::YCbCr as u16)
            .unwrap();
        ycbcr_tile
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![1, 1]))
            .unwrap();
        assert!(!is_subsampled_ycbcr(&ycbcr_tile));
        ycbcr_tile
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
            .unwrap();
        ycbcr_tile.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        ycbcr_tile.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        assert_err(read_all_planes(
            &mut ycbcr_tile,
            16,
            16,
            3,
            &[8, 8, 8],
            PlanarConfig::Contig,
        ));
        assert_err(write_all_planes(
            &mut ycbcr_tile,
            &(vec![vec![0u8; 16 * 16 * 3]], vec![48]),
            16,
            16,
            3,
            &[8, 8, 8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
        ));

        // Invalid SGILOG geometry fails vstrip_size(1) on stripped handle
        let mut bad_sgilog_strip = make_mem_tiff();
        bad_sgilog_strip
            .set_field_u32(tag_ids::IMAGEWIDTH, 4)
            .unwrap();
        bad_sgilog_strip
            .set_field_u32(tag_ids::IMAGELENGTH, 4)
            .unwrap();
        bad_sgilog_strip
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        bad_sgilog_strip
            .set_field_u16(tag_ids::COMPRESSION, compression::SGILOG)
            .unwrap();
        assert_err(read_all_planes(
            &mut bad_sgilog_strip,
            4,
            4,
            1,
            &[8],
            PlanarConfig::Contig,
        ));
        let dummy_data = (vec![vec![0u8; 16]], vec![4usize]);
        assert_err(write_all_planes(
            &mut bad_sgilog_strip,
            &dummy_data,
            4,
            4,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Stripped { rows_per_strip: 1 },
        ));
        let mut short_dst = make_mem_tiff();
        short_dst.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        short_dst.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        short_dst
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        short_dst.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        short_dst.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        assert_err(write_all_planes(
            &mut short_dst,
            &(vec![vec![0u8; 2]], vec![4usize]),
            4,
            2,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Stripped { rows_per_strip: 2 },
        ));

        // Tiled with TileLength set, TileWidth missing
        let mut missing_tw = make_mem_tiff();
        missing_tw.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        assert_err(read_all_planes(
            &mut missing_tw,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));

        // Tiled with TileWidth set, TileLength missing
        let mut missing_tl = make_mem_tiff();
        missing_tl.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        assert_err(read_all_planes(
            &mut missing_tl,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));

        // Invalid SGILOG geometry fails tile_row_size
        let mut bad_sgilog_tile = make_mem_tiff();
        bad_sgilog_tile
            .set_field_u32(tag_ids::TILEWIDTH, 16)
            .unwrap();
        bad_sgilog_tile
            .set_field_u32(tag_ids::TILELENGTH, 16)
            .unwrap();
        bad_sgilog_tile
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        bad_sgilog_tile
            .set_field_u16(tag_ids::COMPRESSION, compression::SGILOG)
            .unwrap();
        assert_err(read_all_planes(
            &mut bad_sgilog_tile,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));
        assert_err(write_all_planes(
            &mut bad_sgilog_tile,
            &dummy_data,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
        ));

        // Overflow in tile_size (tile_row_size succeeds, tile_size overflows)
        let mut overflow_tile_sz = make_mem_tiff();
        overflow_tile_sz
            .set_field_u32(tag_ids::TILEWIDTH, 16)
            .unwrap();
        overflow_tile_sz
            .set_field_u32(tag_ids::TILELENGTH, 0x7fff_fff0)
            .unwrap();
        overflow_tile_sz
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, u16::MAX)
            .unwrap();
        overflow_tile_sz
            .set_field_u16(tag_ids::BITSPERSAMPLE, u16::MAX)
            .unwrap();
        assert_err(read_all_planes(
            &mut overflow_tile_sz,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));
        assert_err(write_all_planes(
            &mut overflow_tile_sz,
            &dummy_data,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 0x7fff_fff0,
            },
        ));

        // Read/write encoded tile & scanline errors
        let mut ro_bytes_src = make_mem_tiff();
        ro_bytes_src.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        ro_bytes_src
            .set_field_u32(tag_ids::IMAGELENGTH, 16)
            .unwrap();
        ro_bytes_src
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        ro_bytes_src
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        ro_bytes_src.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        ro_bytes_src.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        ro_bytes_src.write_encoded_tile(0, &[0u8; 256]).unwrap();
        let ro_io = ro_bytes_src.close().unwrap();
        let ro_len = usize::try_from(ro_io.len().unwrap()).unwrap();
        let mut ro_bytes = vec![0u8; ro_len];
        ro_io.read_at(0, &mut ro_bytes).unwrap();
        let mut ro_tiled = TiffFile::open(BoxedIo::new(MemIo::read_only(ro_bytes)), "r").unwrap();
        let tiled16_data = (vec![vec![0u8; 16 * 16]], vec![16usize]);
        assert_err(write_all_planes(
            &mut ro_tiled,
            &tiled16_data,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
        ));

        let mut ro_strip =
            TiffFile::open(BoxedIo::new(MemIo::read_only(make_src_bytes(4, 2))), "r").unwrap();
        assert_err(write_all_planes(
            &mut ro_strip,
            &(vec![vec![0u8; 8]], vec![4usize]),
            4,
            2,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Stripped { rows_per_strip: 2 },
        ));

        let mut small_tiled = make_mem_tiff();
        small_tiled.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
        small_tiled.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        small_tiled
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        small_tiled
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        small_tiled.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
        small_tiled.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
        // Unwritten tile fails read_encoded_tile
        assert_err(read_all_planes(
            &mut small_tiled,
            16,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));
        let big_data = (vec![vec![0u8; 32 * 16]], vec![32usize]);
        assert_err(write_all_planes(
            &mut small_tiled,
            &big_data,
            32,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
            ResolvedLayout::Tiled {
                width: 16,
                height: 16,
            },
        ));
        small_tiled.write_encoded_tile(0, &[0u8; 256]).unwrap();
        assert_err(read_all_planes(
            &mut small_tiled,
            32,
            16,
            1,
            &[8],
            PlanarConfig::Contig,
        ));

        // Unwritten strip fails read_scanline
        let mut small_strip = make_mem_tiff();
        small_strip.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
        small_strip.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
        small_strip
            .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
            .unwrap();
        small_strip
            .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
            .unwrap();
        small_strip.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
        assert_err(read_all_planes(
            &mut small_strip,
            4,
            2,
            1,
            &[8],
            PlanarConfig::Contig,
        ));
    }
}
