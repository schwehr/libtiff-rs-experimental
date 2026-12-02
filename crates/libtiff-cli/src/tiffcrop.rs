// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffcrop`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::common::{
    AllocTracker, BoxedIo, ByteOrder, CompressionSpec, FillOrder, LayoutSpec, PlanarConfig,
    RasterBuffer, Rational, TagValue, TiffFile, TrackedVec, alloc_budgeted_cli_vec,
    build_write_mode, checked_plane_layout, compression_from_src, convert_planar_tracked,
    copy_and_configure_directory, create_tiff_file, expand_short_flags, is_subsampled_ycbcr,
    make_open_options, open_tiff_file, opt_u16_field, parse_compression_spec, parse_mib_limit,
    read_raster_buffer, req_u32_field, resolve_layout, tag_ids, tiff_err, write_raster_buffer,
};

const VERSION_TEXT: &str = "\
Library Release: LIBTIFF, Version 4.7.2 (libtiff-rs)
Tiffcp code: pure-Rust rewrite
Tiffcrop additions: pure-Rust rewrite
";

const USAGE: &str = "\
LIBTIFF, Version 4.7.2 (libtiff-rs)
Copy, crop, convert, extract, and/or process TIFF files

usage: tiffcrop [options] source1 ... sourceN destination
where options are:
 -h       Print this syntax listing
 -v       Print tiffcrop version identifier
 -a       Append to output instead of overwriting
 -B       Force Big-Endian byte order
 -L       Force Little-Endian byte order
 -8       Write BigTIFF output
 -4       Write ClassicTIFF output
 -M       Suppress memory-mapped files
 -C       Suppress strip chopping
 -d #     Initial 1-based directory index
 -p contig|separate  Planar configuration
 -s       Write output in strips
 -t       Write output in tiles
 -i       Ignore read errors
 -k size  Memory limit in MiB (0 disables)
 -r #     Rows per strip
 -w #     Tile width
 -l #     Tile length
 -f lsb2msb|msb2lsb  FillOrder
 -c codec[:opts]     Compression
 -N odd|even|#,#-#,#|last  Page selection (1-based)
 -E t|l|r|b          Reference edge
 -U in|cm|px         Units for -m/-X/-Y/-z
 -m top,left,bottom,right  Margins
 -X #     Crop width
 -Y #     Crop height
 -Z #:#,...          Zones
 -z x1,y1,x2,y2:...  1-based inclusive crop regions
 -e c|d|i|m|s        Export mode
 -F horiz|vert|both  Mirror horizontally/vertically
 -R 90|180|270       Rotate clockwise degrees
 -I black|white|data|both  Invert photometric/data
 -H #     Set horizontal resolution
 -V #     Set vertical resolution
 -S cols:rows        Divide into grid sections
 -P list|<page>      Page size list or grid framing
";

/// Internal edge selector for combining cropped regions.
#[doc(hidden)]
#[derive(Clone, Copy, Default)]
pub enum Edge {
    /// Top edge.
    #[default]
    Top,
    /// Left edge.
    Left,
    /// Right edge.
    Right,
    /// Bottom edge.
    Bottom,
}

#[derive(Clone, Copy, Default)]
enum Units {
    #[default]
    Pixels,
    Inches,
    Centimeters,
}

#[derive(Clone, Copy, Default)]
enum ExportMode {
    #[default]
    Combined,
    Divided,
    Image,
    Multiple,
    Separated,
}

#[derive(Clone, Copy)]
enum InvertMode {
    Black,
    White,
    Data,
    Both,
}

/// Internal rectangular crop box.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct CropBox {
    /// Left column in pixels.
    pub x0: u32,
    /// Top row in pixels.
    pub y0: u32,
    /// Width in pixels.
    pub w: u32,
    /// Height in pixels.
    pub h: u32,
}

#[allow(clippy::struct_excessive_bools)]
struct CropOptions {
    show_help: bool,
    show_version: bool,
    append: bool,
    bigtiff: bool,
    byte_order: Option<ByteOrder>,
    disable_mmap: bool,
    strip_chop: bool,
    dir_1based: Option<u32>,
    planar: Option<PlanarConfig>,
    layout: LayoutSpec,
    ignore_errors: bool,
    max_mem_bytes: Option<u64>,
    fill_order: Option<FillOrder>,
    compression: Option<CompressionSpec>,
    page_spec: Option<String>,
    edge: Edge,
    units: Units,
    margins: Option<[f64; 4]>,
    crop_x: Option<f64>,
    crop_y: Option<f64>,
    zones: Vec<(u32, u32)>,
    regions: Vec<[f64; 4]>,
    export_mode: ExportMode,
    flip_h: bool,
    flip_v: bool,
    rotate_deg: u16,
    invert: Option<InvertMode>,
    h_res: Option<f64>,
    v_res: Option<f64>,
    sections: Option<(u32, u32)>,
    inputs: Vec<PathBuf>,
    output: PathBuf,
}

fn parse_args(args: &[String]) -> Result<CropOptions, String> {
    let mut opts = CropOptions {
        show_help: false,
        show_version: false,
        append: false,
        bigtiff: false,
        byte_order: None,
        disable_mmap: false,
        strip_chop: true,
        dir_1based: None,
        planar: None,
        layout: LayoutSpec::Preserve,
        ignore_errors: false,
        max_mem_bytes: Some(crate::common::DEFAULT_MEM_LIMIT_MIB * 1024 * 1024),
        fill_order: None,
        compression: None,
        page_spec: None,
        edge: Edge::Top,
        units: Units::Pixels,
        margins: None,
        crop_x: None,
        crop_y: None,
        zones: Vec::new(),
        regions: Vec::new(),
        export_mode: ExportMode::Combined,
        flip_h: false,
        flip_v: false,
        rotate_deg: 0,
        invert: None,
        h_res: None,
        v_res: None,
        sections: None,
        inputs: Vec::new(),
        output: PathBuf::new(),
    };
    let expanded = expand_short_flags(args, "hvaBL84MCist", "dpkrwlfcNEUmXYZeFRIHVSPJKO");
    let mut positional = Vec::new();
    let mut idx = 0usize;

    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            positional.extend(expanded[idx + 1..].iter().map(PathBuf::from));
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            positional.push(PathBuf::from(arg));
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-v" => {
                opts.show_version = true;
                return Ok(opts);
            }
            "-a" => opts.append = true,
            "-B" => opts.byte_order = Some(ByteOrder::Big),
            "-L" => opts.byte_order = Some(ByteOrder::Little),
            "-8" => opts.bigtiff = true,
            "-4" => opts.bigtiff = false,
            "-M" => opts.disable_mmap = true,
            "-C" => opts.strip_chop = false,
            "-i" => opts.ignore_errors = true,
            "-s" => {
                opts.layout = LayoutSpec::Stripped {
                    rows_per_strip: None,
                }
            }
            "-t" => {
                if !matches!(opts.layout, LayoutSpec::Tiled { .. }) {
                    opts.layout = LayoutSpec::Tiled {
                        width: None,
                        height: None,
                    };
                }
            }
            "-d" => {
                let v = next_val(&expanded, &mut idx, "-d")?;
                let d = v
                    .parse::<u32>()
                    .map_err(|_| format!("tiffcrop: invalid -d directory '{v}'"))?;
                if d == 0 {
                    return Err("tiffcrop: -d is 1-based and must be >= 1".to_owned());
                }
                opts.dir_1based = Some(d);
            }
            "-p" => {
                let v = next_val(&expanded, &mut idx, "-p")?;
                opts.planar = Some(match v {
                    "contig" => PlanarConfig::Contig,
                    "separate" => PlanarConfig::Separate,
                    _ => return Err(format!("tiffcrop: invalid planar '{v}'")),
                });
            }
            "-k" => {
                let v = next_val(&expanded, &mut idx, "-k")?;
                opts.max_mem_bytes = parse_mib_limit(v, "-k")?;
            }
            "-r" => {
                let v = next_val(&expanded, &mut idx, "-r")?;
                let Ok(rps) = v.parse::<u32>() else {
                    return Err(format!("tiffcrop: invalid -r rows '{v}'"));
                };
                opts.layout = LayoutSpec::Stripped {
                    rows_per_strip: Some(rps),
                };
            }
            "-w" => {
                let v = next_val(&expanded, &mut idx, "-w")?;
                let w = parse_pos_u32(v, "-w")?;
                let h = match opts.layout {
                    LayoutSpec::Tiled { height, .. } => height,
                    _ => None,
                };
                opts.layout = LayoutSpec::Tiled {
                    width: Some(w),
                    height: h,
                };
            }
            "-l" => {
                let v = next_val(&expanded, &mut idx, "-l")?;
                let h = parse_pos_u32(v, "-l")?;
                let w = match opts.layout {
                    LayoutSpec::Tiled { width, .. } => width,
                    _ => None,
                };
                opts.layout = LayoutSpec::Tiled {
                    width: w,
                    height: Some(h),
                };
            }
            "-f" => {
                let v = next_val(&expanded, &mut idx, "-f")?;
                opts.fill_order = Some(match v {
                    "lsb2msb" => FillOrder::Lsb2Msb,
                    "msb2lsb" => FillOrder::Msb2Lsb,
                    _ => return Err(format!("tiffcrop: invalid fill order '{v}'")),
                });
            }
            "-c" => {
                let v = next_val(&expanded, &mut idx, "-c")?;
                opts.compression = Some(parse_compression_spec(v)?);
            }
            "-N" => opts.page_spec = Some(next_val(&expanded, &mut idx, "-N")?.to_owned()),
            "-E" => {
                let v = next_val(&expanded, &mut idx, "-E")?.to_ascii_lowercase();
                opts.edge = match v.as_str() {
                    "t" | "top" => Edge::Top,
                    "l" | "left" => Edge::Left,
                    "r" | "right" => Edge::Right,
                    "b" | "bottom" => Edge::Bottom,
                    _ => return Err(format!("tiffcrop: invalid -E edge '{v}'")),
                };
            }
            "-U" => {
                let v = next_val(&expanded, &mut idx, "-U")?.to_ascii_lowercase();
                opts.units = match v.as_str() {
                    "px" => Units::Pixels,
                    "in" => Units::Inches,
                    "cm" => Units::Centimeters,
                    _ => return Err(format!("tiffcrop: invalid -U units '{v}'")),
                };
            }
            "-m" => {
                let v = next_val(&expanded, &mut idx, "-m")?;
                let parts: Vec<&str> = v.split(',').collect();
                if parts.len() != 4 {
                    return Err(format!(
                        "tiffcrop: -m expects top,left,bottom,right, got '{v}'"
                    ));
                }
                let mut m = [0.0f64; 4];
                for (dst, p) in m.iter_mut().zip(parts) {
                    let Ok(val) = p.parse::<f64>() else {
                        return Err(format!("tiffcrop: invalid margin '{p}'"));
                    };
                    *dst = val;
                    if *dst < 0.0 || !dst.is_finite() {
                        return Err(format!("tiffcrop: negative/invalid margin '{p}'"));
                    }
                }
                opts.margins = Some(m);
            }
            "-X" => {
                let v = next_val(&expanded, &mut idx, "-X")?;
                let x = parse_pos_f64(v, "-X")?;
                opts.crop_x = Some(x);
            }
            "-Y" => {
                let v = next_val(&expanded, &mut idx, "-Y")?;
                let y = parse_pos_f64(v, "-Y")?;
                opts.crop_y = Some(y);
            }
            "-Z" => {
                let v = next_val(&expanded, &mut idx, "-Z")?;
                for item in v.split(',') {
                    let (a, b) = item
                        .split_once(':')
                        .ok_or_else(|| format!("tiffcrop: invalid zone '{item}'"))?;
                    let pos = parse_pos_u32(a, "-Z")?;
                    let tot = parse_pos_u32(b, "-Z")?;
                    if pos > tot {
                        return Err(format!("tiffcrop: zone {pos}:{tot} out of range"));
                    }
                    opts.zones.push((pos, tot));
                }
            }
            "-z" => {
                let v = next_val(&expanded, &mut idx, "-z")?;
                for seg in v.split(':') {
                    let parts: Vec<&str> = seg.split(',').collect();
                    if parts.len() != 4 {
                        return Err(format!("tiffcrop: invalid -z region '{seg}'"));
                    }
                    let mut coords = [0.0f64; 4];
                    for (dst, p) in coords.iter_mut().zip(parts) {
                        let Ok(val) = p.parse::<f64>() else {
                            return Err(format!("tiffcrop: invalid coordinate '{p}'"));
                        };
                        *dst = val;
                    }
                    opts.regions.push(coords);
                }
            }
            "-e" => {
                let v = next_val(&expanded, &mut idx, "-e")?.to_ascii_lowercase();
                opts.export_mode = match v.as_str() {
                    "c" | "combined" => ExportMode::Combined,
                    "d" | "divided" => ExportMode::Divided,
                    "i" | "image" => ExportMode::Image,
                    "m" | "multiple" => ExportMode::Multiple,
                    "s" | "separated" => ExportMode::Separated,
                    _ => return Err(format!("tiffcrop: invalid -e export mode '{v}'")),
                };
            }
            "-F" => {
                let v = next_val(&expanded, &mut idx, "-F")?.to_ascii_lowercase();
                match v.as_str() {
                    "hor" | "horiz" => opts.flip_h = true,
                    "vert" => opts.flip_v = true,
                    "both" => {
                        opts.flip_h = true;
                        opts.flip_v = true;
                    }
                    _ => return Err(format!("tiffcrop: invalid -F flip '{v}'")),
                }
            }
            "-R" => {
                let v = next_val(&expanded, &mut idx, "-R")?;
                opts.rotate_deg = match v {
                    "90" => 90,
                    "180" => 180,
                    "270" => 270,
                    _ => return Err(format!("tiffcrop: -R must be 90, 180, or 270, got '{v}'")),
                };
            }
            "-I" => {
                let v = next_val(&expanded, &mut idx, "-I")?.to_ascii_lowercase();
                opts.invert = Some(match v.as_str() {
                    "black" => InvertMode::Black,
                    "white" => InvertMode::White,
                    "data" => InvertMode::Data,
                    "both" => InvertMode::Both,
                    _ => return Err(format!("tiffcrop: invalid -I invert mode '{v}'")),
                });
            }
            "-H" => opts.h_res = Some(parse_pos_f64(next_val(&expanded, &mut idx, "-H")?, "-H")?),
            "-V" => opts.v_res = Some(parse_pos_f64(next_val(&expanded, &mut idx, "-V")?, "-V")?),
            "-S" => {
                let v = next_val(&expanded, &mut idx, "-S")?;
                let (c, r) = v
                    .split_once(':')
                    .ok_or_else(|| format!("tiffcrop: invalid -S '{v}'"))?;
                opts.sections = Some((parse_pos_u32(c, "-S")?, parse_pos_u32(r, "-S")?));
            }
            "-P" => {
                let v = next_val(&expanded, &mut idx, "-P")?;
                if v.eq_ignore_ascii_case("list") {
                    return Err(String::from(
                        "Supported page sizes: default, letter, legal, tabloid, a0..a10, b0..b6, c0..c6, #.#x#.#",
                    ));
                }
            }
            "-J" | "-K" | "-O" => {
                let _ = next_val(&expanded, &mut idx, arg)?;
            }
            other => return Err(format!("tiffcrop: invalid option -- '{other}'")),
        }
        idx += 1;
    }

    if positional.len() < 2 {
        return Err(String::from(
            "tiffcrop: expected input(s) and destination file",
        ));
    }
    opts.output = positional.pop().expect("len >= 2");
    opts.inputs = positional;
    Ok(opts)
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    let Some(s) = args.get(*idx) else {
        return Err(format!("tiffcrop: {flag} requires an argument"));
    };
    Ok(s.as_str())
}

fn parse_pos_u32(text: &str, flag: &str) -> Result<u32, String> {
    let Ok(v) = text.parse::<u32>() else {
        return Err(format!("tiffcrop: invalid {flag} '{text}'"));
    };
    if v == 0 {
        return Err(format!("tiffcrop: {flag} must be positive"));
    }
    Ok(v)
}

fn parse_pos_f64(text: &str, flag: &str) -> Result<f64, String> {
    let Ok(v) = text.parse::<f64>() else {
        return Err(format!("tiffcrop: invalid {flag} '{text}'"));
    };
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("tiffcrop: {flag} must be positive"));
    }
    Ok(v)
}

/// Executes `tiffcrop` with CLI arguments (excluding `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    run_impl(args, out, err)
}

fn run_impl(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(msg) => {
            let _ = writeln!(err, "{msg}");
            let _ = write!(err, "{USAGE}");
            return 1;
        }
    };
    if opts.show_help {
        let _ = write!(out, "{USAGE}");
        return 0;
    }
    if opts.show_version {
        let _ = write!(out, "{VERSION_TEXT}");
        return 0;
    }
    match run_crop(&opts, err) {
        Ok(()) => 0,
        Err(msg) => {
            if !msg.is_empty() {
                let _ = writeln!(err, "{msg}");
            }
            1
        }
    }
}

fn crop_err(e: impl std::fmt::Display) -> String {
    format!("tiffcrop: {e}")
}

fn run_crop(opts: &CropOptions, err: &mut dyn Write) -> Result<(), String> {
    let open_opts = make_open_options(opts.max_mem_bytes, opts.strip_chop);
    let mut read_mode = String::from(if opts.strip_chop { "rC" } else { "rc" });
    if opts.disable_mmap {
        read_mode.push('m');
    }

    let uses_single_dst = match opts.export_mode {
        ExportMode::Combined => true,
        ExportMode::Divided => opts.sections.is_none(),
        ExportMode::Image | ExportMode::Multiple | ExportMode::Separated => false,
    };

    let mut single_dst: Option<TiffFile<BoxedIo>> = if uses_single_dst {
        let append_existing = opts.append && opts.output.exists();
        let wmode = build_write_mode(
            append_existing,
            opts.bigtiff,
            opts.byte_order,
            opts.disable_mmap,
        );
        let dst = if append_existing {
            open_tiff_file(&opts.output, &wmode, open_opts.clone()).and_then(|mut f| {
                f.create_directory().map_err(tiff_err)?;
                Ok(f)
            })
        } else {
            create_tiff_file(&opts.output, &wmode, open_opts.clone())
        }
        .map_err(crop_err)?;
        Some(dst)
    } else {
        None
    };

    let mut file_seq = 1u32;
    for path in &opts.inputs {
        let mut src = open_tiff_file(path, &read_mode, open_opts.clone())?;
        let total_dirs = src.number_of_directories().map_err(tiff_err)?;
        let dirs = resolve_page_list(total_dirs, opts.dir_1based, opts.page_spec.as_deref())
            .map_err(crop_err)?;

        for dir_idx in dirs {
            let _ = src.set_directory(dir_idx).map_err(tiff_err)?;
            if let Err(e) =
                process_directory(&mut src, opts, &open_opts, &mut single_dst, &mut file_seq)
            {
                let _ = writeln!(err, "tiffcrop: {e}");
                if !opts.ignore_errors {
                    return Err(String::new());
                }
            }
        }
    }

    if let Some(dst) = single_dst {
        dst.close().map_err(tiff_err)?;
    }
    Ok(())
}

fn resolve_page_list(
    total_dirs: u32,
    dir_1based: Option<u32>,
    page_spec: Option<&str>,
) -> Result<Vec<u32>, String> {
    if let Some(d1) = dir_1based {
        if d1 > total_dirs {
            return Err(format!("requested directory {d1} > total {total_dirs}"));
        }
        return Ok(vec![d1 - 1]);
    }
    let Some(spec) = page_spec else {
        return Ok((0..total_dirs).collect());
    };
    let mut out = Vec::new();
    match spec.to_ascii_lowercase().as_str() {
        "odd" => {
            for i in (0..total_dirs).step_by(2) {
                out.push(i);
            }
        }
        "even" => {
            for i in (1..total_dirs).step_by(2) {
                out.push(i);
            }
        }
        _ => {
            for part in spec.split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    let start = parse_1based_token(a, total_dirs)?;
                    let end = parse_1based_token(b, total_dirs)?;
                    let lo = start.min(end);
                    let hi = start.max(end);
                    for d in lo..=hi {
                        out.push(d - 1);
                    }
                } else {
                    let d = parse_1based_token(part, total_dirs)?;
                    out.push(d - 1);
                }
            }
        }
    }
    Ok(out)
}

fn parse_1based_token(tok: &str, total: u32) -> Result<u32, String> {
    if tok.eq_ignore_ascii_case("last") {
        return Ok(total);
    }
    let n = tok
        .parse::<u32>()
        .map_err(|_| format!("invalid -N page token '{tok}'"))?;
    if n == 0 || n > total {
        return Err(format!("page {n} out of range 1..={total}"));
    }
    Ok(n)
}

fn numbered_output_path(base: &Path, seq: u32) -> PathBuf {
    let parent = base.parent();
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("tif");
    let name = format!("{stem}-{seq:03}.{ext}");
    match parent {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

fn unit_to_pixels(val: f64, units: Units, res: f64, res_unit: u16) -> Result<u64, String> {
    let px = match units {
        Units::Pixels => val,
        Units::Inches => {
            let dpi = if res_unit == 3 { res * 2.54 } else { res };
            val * dpi
        }
        Units::Centimeters => {
            let dpcm = if res_unit == 3 { res } else { res / 2.54 };
            val * dpcm
        }
    };
    if !px.is_finite() {
        return Err("non-finite coordinate or margin value".to_owned());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rounded = px.round().clamp(0.0, 1e15) as u64;
    Ok(rounded)
}

fn opt_pos_f64_field(src: &TiffFile<BoxedIo>, tag: u32) -> f64 {
    if let Some(val) = src.get_field(tag)
        && let Some(vec) = val.to_f64_lossy_vec()
        && let Some(&r) = vec.first()
        && r.is_finite()
        && r > 0.0
    {
        return r;
    }
    1.0
}

fn zone_bounds(base: u64, span: u64, pos: u32, tot: u32, reverse: bool) -> (u32, u32) {
    let pos64 = u64::from(pos);
    let tot64 = u64::from(tot);
    let a = span.saturating_mul(pos64 - 1) / tot64;
    let b = span.saturating_mul(pos64) / tot64;
    let (lo, hi) = if reverse {
        let raw_hi = base + span - a;
        let raw_lo = base + span - b;
        if raw_lo == raw_hi {
            (raw_hi.saturating_sub(1).max(base), raw_hi)
        } else {
            (raw_lo, raw_hi)
        }
    } else {
        let lo = base + a;
        let hi = (base + b).max(lo + 1).min(base + span);
        (lo, hi)
    };
    (
        u32::try_from(lo).unwrap_or(0),
        u32::try_from((hi - lo).max(1)).unwrap_or(1),
    )
}

fn quad_xy_to_pixels(
    [x1, y1, x2, y2]: [f64; 4],
    units: Units,
    x_res: f64,
    y_res: f64,
    res_unit: u16,
) -> Result<[u64; 4], String> {
    Ok([
        unit_to_pixels(x1, units, x_res, res_unit)?,
        unit_to_pixels(y1, units, y_res, res_unit)?,
        unit_to_pixels(x2, units, x_res, res_unit)?,
        unit_to_pixels(y2, units, y_res, res_unit)?,
    ])
}

fn compute_crop_boxes(
    src: &TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    opts: &CropOptions,
) -> Result<Vec<CropBox>, String> {
    let res_unit = opt_u16_field(src, tag_ids::RESOLUTIONUNIT).unwrap_or(2);
    let x_res = opt_pos_f64_field(src, tag_ids::XRESOLUTION);
    let y_res = opt_pos_f64_field(src, tag_ids::YRESOLUTION);

    let (mx0, my0, mw, mh) = if let Some([t, l, b, r]) = opts.margins {
        let [left, top, right, bottom] =
            quad_xy_to_pixels([l, t, r, b], opts.units, x_res, y_res, res_unit)?;
        let Some(lr_sum) = left.checked_add(right).filter(|&s| s < u64::from(width)) else {
            return Err("margins exceed image dimensions".to_owned());
        };
        let Some(tb_sum) = top.checked_add(bottom).filter(|&s| s < u64::from(height)) else {
            return Err("margins exceed image dimensions".to_owned());
        };
        (
            left,
            top,
            u64::from(width) - lr_sum,
            u64::from(height) - tb_sum,
        )
    } else {
        (0u64, 0u64, u64::from(width), u64::from(height))
    };

    if !opts.regions.is_empty() {
        let mut boxes = Vec::with_capacity(opts.regions.len());
        for &quad in &opts.regions {
            let [p1x, p1y, p2x, p2y] = quad_xy_to_pixels(quad, opts.units, x_res, y_res, res_unit)?;
            let x0 = mx0.saturating_add(p1x.saturating_sub(1));
            let y0 = my0.saturating_add(p1y.saturating_sub(1));
            let x1 = mx0.saturating_add(p2x).min(mx0 + mw);
            let y1 = my0.saturating_add(p2y).min(my0 + mh);
            if x1 <= x0 || y1 <= y0 {
                return Err("empty or out-of-bounds -z crop region".to_owned());
            }
            boxes.push(CropBox {
                x0: u32::try_from(x0).unwrap_or(0),
                y0: u32::try_from(y0).unwrap_or(0),
                w: u32::try_from(x1 - x0).unwrap_or(1),
                h: u32::try_from(y1 - y0).unwrap_or(1),
            });
        }
        return Ok(boxes);
    }

    if !opts.zones.is_empty() {
        let mut boxes = Vec::with_capacity(opts.zones.len());
        for &(pos, tot) in &opts.zones {
            let b = match opts.edge {
                Edge::Top | Edge::Bottom => {
                    let (y0, h) = zone_bounds(my0, mh, pos, tot, matches!(opts.edge, Edge::Bottom));
                    CropBox {
                        x0: u32::try_from(mx0).unwrap_or(0),
                        y0,
                        w: u32::try_from(mw).unwrap_or(1),
                        h,
                    }
                }
                Edge::Left | Edge::Right => {
                    let (x0, w) = zone_bounds(mx0, mw, pos, tot, matches!(opts.edge, Edge::Right));
                    CropBox {
                        x0,
                        y0: u32::try_from(my0).unwrap_or(0),
                        w,
                        h: u32::try_from(mh).unwrap_or(1),
                    }
                }
            };
            boxes.push(b);
        }
        return Ok(boxes);
    }

    if let Some((cols, rows)) = opts.sections {
        if u64::from(cols) > mw || u64::from(rows) > mh {
            return Err("-S section counts exceed image dimensions".to_owned());
        }
        let Some(total_sections) = usize::try_from(cols)
            .ok()
            .and_then(|c| usize::try_from(rows).ok().and_then(|r| c.checked_mul(r)))
            .filter(|&n| n <= 65_536)
        else {
            return Err("-S section count exceeds limit 65536".to_owned());
        };
        let sec_bytes = total_sections.saturating_mul(std::mem::size_of::<CropBox>());
        let _guard = src
            .tracker()
            .try_alloc(u64::try_from(sec_bytes).unwrap_or(u64::MAX))
            .map_err(tiff_err)?;
        let mut boxes = Vec::with_capacity(total_sections);
        let cols64 = u64::from(cols);
        let rows64 = u64::from(rows);
        for r in 0..rows64 {
            let y0 = my0 + (mh * r) / rows64;
            let y1 = my0 + (mh * (r + 1)) / rows64;
            for c in 0..cols64 {
                let x0 = mx0 + (mw * c) / cols64;
                let x1 = mx0 + (mw * (c + 1)) / cols64;
                boxes.push(CropBox {
                    x0: u32::try_from(x0).unwrap_or(0),
                    y0: u32::try_from(y0).unwrap_or(0),
                    w: u32::try_from(x1.saturating_sub(x0).max(1)).unwrap_or(1),
                    h: u32::try_from(y1.saturating_sub(y0).max(1)).unwrap_or(1),
                });
            }
        }
        return Ok(boxes);
    }

    if opts.crop_x.is_some() || opts.crop_y.is_some() {
        let w = match opts.crop_x {
            Some(x) => unit_to_pixels(x, opts.units, x_res, res_unit)?.min(mw),
            None => mw,
        };
        let h = match opts.crop_y {
            Some(y) => unit_to_pixels(y, opts.units, y_res, res_unit)?.min(mh),
            None => mh,
        };
        if w == 0 || h == 0 {
            return Err("crop region width/height must be non-zero".to_owned());
        }
        let (x0, y0) = match opts.edge {
            Edge::Top | Edge::Left => (mx0, my0),
            Edge::Right => (mx0 + mw - w, my0),
            Edge::Bottom => (mx0, my0 + mh - h),
        };
        return Ok(vec![CropBox {
            x0: u32::try_from(x0).unwrap_or(0),
            y0: u32::try_from(y0).unwrap_or(0),
            w: u32::try_from(w).unwrap_or(1),
            h: u32::try_from(h).unwrap_or(1),
        }]);
    }

    Ok(vec![CropBox {
        x0: u32::try_from(mx0).unwrap_or(0),
        y0: u32::try_from(my0).unwrap_or(0),
        w: u32::try_from(mw).unwrap_or(1),
        h: u32::try_from(mh).unwrap_or(1),
    }])
}

fn is_full_frame(b: CropBox, width: u32, height: u32) -> bool {
    b.x0 == 0 && b.y0 == 0 && b.w == width && b.h == height
}

fn process_directory(
    src: &mut TiffFile<BoxedIo>,
    opts: &CropOptions,
    open_opts: &crate::common::OpenOptions,
    single_dst: &mut Option<TiffFile<BoxedIo>>,
    file_seq: &mut u32,
) -> Result<(), String> {
    let width = req_u32_field(src, tag_ids::IMAGEWIDTH, "ImageWidth")?;
    let height = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
    let boxes = compute_crop_boxes(src, width, height, opts)?;
    let full_frame = boxes.len() == 1 && is_full_frame(boxes[0], width, height);
    if is_subsampled_ycbcr(src)
        && (!full_frame
            || opts.flip_h
            || opts.flip_v
            || opts.rotate_deg != 0
            || opts.planar == Some(PlanarConfig::Separate)
            || matches!(opts.invert, Some(InvertMode::Data | InvertMode::Both)))
    {
        return Err(
            "pixel-wise transform on subsampled YCbCr (Photometric=6) is unsupported".to_owned(),
        );
    }

    let tracker = src.tracker_arc();
    let mut raw = read_raster_buffer(src)?;
    if raw.planar != PlanarConfig::Contig {
        raw = convert_planar_tracked(&raw, PlanarConfig::Contig, &tracker)?;
    }

    let mut selections = Vec::with_capacity(boxes.len());
    if full_frame {
        selections.push(raw);
    } else {
        for b in boxes {
            selections.push(crop_contig_buffer(&raw, b, &tracker)?);
        }
        drop(raw);
    }

    for region in &mut selections {
        if matches!(opts.invert, Some(InvertMode::Data | InvertMode::Both)) {
            invert_samples(region);
        }
        if opts.flip_h || opts.flip_v {
            *region = flip_contig_buffer(region, opts.flip_h, opts.flip_v, &tracker)?;
        }
        if opts.rotate_deg != 0 {
            *region = rotate_contig_buffer(region, opts.rotate_deg, &tracker)?;
        }
    }

    let combine = opts.sections.is_none()
        && matches!(opts.export_mode, ExportMode::Combined | ExportMode::Image);
    let output_images = if combine && selections.len() > 1 {
        vec![combine_selections(&selections, opts.edge, &tracker)?]
    } else {
        selections
    };

    let src_planar = match opt_u16_field(src, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let dst_planar = opts.planar.unwrap_or(src_planar);
    let src_fo = match opt_u16_field(src, tag_ids::FILLORDER).unwrap_or(1) {
        2 => FillOrder::Lsb2Msb,
        _ => FillOrder::Msb2Lsb,
    };
    let dst_fo = opts.fill_order.unwrap_or(src_fo);
    let comp = opts
        .compression
        .unwrap_or_else(|| compression_from_src(src));
    let wmode = build_write_mode(false, opts.bigtiff, opts.byte_order, opts.disable_mmap);

    if let Some(dst) = single_dst.as_mut() {
        for img in &output_images {
            write_cropped_dir(src, dst, img, dst_planar, dst_fo, &comp, opts)?;
        }
    } else if opts.sections.is_none() && matches!(opts.export_mode, ExportMode::Separated) {
        for img in &output_images {
            write_numbered_group(
                src,
                opts,
                open_opts,
                &wmode,
                file_seq,
                std::slice::from_ref(img),
                dst_planar,
                dst_fo,
                &comp,
            )?;
        }
    } else {
        write_numbered_group(
            src,
            opts,
            open_opts,
            &wmode,
            file_seq,
            &output_images,
            dst_planar,
            dst_fo,
            &comp,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_numbered_group(
    src: &TiffFile<BoxedIo>,
    opts: &CropOptions,
    open_opts: &crate::common::OpenOptions,
    wmode: &str,
    file_seq: &mut u32,
    images: &[RasterBuffer],
    dst_planar: PlanarConfig,
    dst_fo: FillOrder,
    comp: &CompressionSpec,
) -> Result<(), String> {
    let out_path = numbered_output_path(&opts.output, *file_seq);
    *file_seq += 1;
    let mut dst = create_tiff_file(&out_path, wmode, open_opts.clone())?;
    for img in images {
        write_cropped_dir(src, &mut dst, img, dst_planar, dst_fo, comp, opts)?;
    }
    dst.close().map_err(tiff_err)?;
    Ok(())
}

fn write_cropped_dir(
    src: &TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    img: &RasterBuffer,
    dst_planar: PlanarConfig,
    dst_fo: FillOrder,
    comp: &CompressionSpec,
    opts: &CropOptions,
) -> Result<(), String> {
    let layout = resolve_layout(Some(src), dst, img.height, opts.layout);
    copy_and_configure_directory(
        src, dst, img.width, img.height, dst_planar, dst_fo, comp, layout,
    )?;

    if let Some(inv) = opts.invert {
        let cur_photo = opt_u16_field(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
        let new_photo = match inv {
            InvertMode::Black => Some(1u16),
            InvertMode::White => Some(0u16),
            InvertMode::Both => match cur_photo {
                0 => Some(1),
                1 => Some(0),
                _ => None,
            },
            InvertMode::Data => None,
        };
        if let Some(p) = new_photo {
            dst.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![p]))
                .map_err(tiff_err)?;
        }
    }
    if let Some(hr) = opts.h_res
        && let Ok(r) = Rational::from_f64(hr)
    {
        dst.set_field(tag_ids::XRESOLUTION, TagValue::Rationals(vec![r]))
            .map_err(tiff_err)?;
    }
    if let Some(vr) = opts.v_res
        && let Ok(r) = Rational::from_f64(vr)
    {
        dst.set_field(tag_ids::YRESOLUTION, TagValue::Rationals(vec![r]))
            .map_err(tiff_err)?;
    }

    let converted;
    let out_buf = if img.planar == dst_planar || img.spp <= 1 {
        img
    } else {
        converted = convert_planar_tracked(img, dst_planar, &src.tracker_arc())?;
        &converted
    };
    write_raster_buffer(dst, out_buf, layout)?;
    let _ = dst.write_directory().map_err(tiff_err)?;
    Ok(())
}

/// Internal pixel representation for cropped raster buffers.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum PixelFormat {
    /// Byte-aligned samples per pixel.
    Bytes(usize),
    /// Sub-byte packed bits per pixel.
    SubByte(usize),
}

impl PixelFormat {
    const fn total_bpp(self) -> usize {
        match self {
            Self::Bytes(n) => n * 8,
            Self::SubByte(bpp) => bpp,
        }
    }
}

fn check_pixel_format(buf: &RasterBuffer) -> Result<PixelFormat, String> {
    let mut total_bits = 0usize;
    for &b in &buf.bps {
        let Some(next) = total_bits.checked_add(usize::from(b)) else {
            return Err("bits per pixel overflows usize".to_owned());
        };
        total_bits = next;
    }
    if total_bits > 0 && total_bits.is_multiple_of(8) {
        Ok(PixelFormat::Bytes(total_bits / 8))
    } else if matches!(total_bits, 1 | 2 | 4) {
        Ok(PixelFormat::SubByte(total_bits))
    } else {
        Err(format!(
            "unsupported pixel bit width {total_bits} for crop/rotate/flip"
        ))
    }
}

/// Allocates a destination buffer for a cropped region.
#[doc(hidden)]
pub fn alloc_crop_out(
    w_px: usize,
    h_px: usize,
    buf: &RasterBuffer,
    tracker: &Arc<AllocTracker>,
) -> Result<(PixelFormat, usize, TrackedVec), String> {
    let fmt = check_pixel_format(buf)?;
    let (stride, total_bytes) = checked_plane_layout(w_px, h_px, fmt.total_bpp())?;
    let out = alloc_budgeted_cli_vec(tracker, total_bytes)?;
    Ok((fmt, stride, out))
}

fn validate_contig_buffer(
    buf: &RasterBuffer,
    fmt: PixelFormat,
) -> Result<(usize, usize, usize), String> {
    if buf.planar != PlanarConfig::Contig {
        return Err("expected contiguous RasterBuffer".to_owned());
    }
    let w = usize::try_from(buf.width).unwrap_or(0);
    let h = usize::try_from(buf.height).unwrap_or(0);
    let (expected_row_bytes, _) = checked_plane_layout(w, h, fmt.total_bpp())?;
    let (Some(plane), Some(&src_stride)) = (buf.planes.first(), buf.strides.first()) else {
        return Err("missing contiguous raster plane data".to_owned());
    };
    if src_stride < expected_row_bytes {
        return Err(format!(
            "raster plane stride {src_stride} < expected row bytes {expected_row_bytes} (subsampled YCbCr?)"
        ));
    }
    let Some(needed) = h.checked_mul(src_stride) else {
        return Err("raster plane byte span overflows usize".to_owned());
    };
    if plane.len() < needed {
        return Err(format!(
            "raster plane length {} < required {needed}",
            plane.len()
        ));
    }
    Ok((w, h, src_stride))
}

#[inline]
fn get_subbyte_pixel(row: &[u8], x: usize, bpp: usize) -> u8 {
    let bit = x * bpp;
    let shift = 8 - bpp - (bit & 7);
    let mask = (1u8 << bpp) - 1;
    (row[bit >> 3] >> shift) & mask
}

#[inline]
fn set_subbyte_pixel(row: &mut [u8], x: usize, bpp: usize, val: u8) {
    let bit = x * bpp;
    let shift = 8 - bpp - (bit & 7);
    row[bit >> 3] |= (val & ((1u8 << bpp) - 1)) << shift;
}

fn copy_subbyte_row_span(
    dst_row: &mut [u8],
    dst_x: usize,
    src_row: &[u8],
    src_x: usize,
    count: usize,
    bpp: usize,
) {
    if (dst_x * bpp).is_multiple_of(8)
        && (src_x * bpp).is_multiple_of(8)
        && (count * bpp).is_multiple_of(8)
    {
        let byte_len = (count * bpp) / 8;
        let d0 = (dst_x * bpp) / 8;
        let s0 = (src_x * bpp) / 8;
        dst_row[d0..d0 + byte_len].copy_from_slice(&src_row[s0..s0 + byte_len]);
    } else {
        for x in 0..count {
            let v = get_subbyte_pixel(src_row, src_x + x, bpp);
            set_subbyte_pixel(dst_row, dst_x + x, bpp, v);
        }
    }
}

/// Crops a contiguous `RasterBuffer` to `b`.
#[doc(hidden)]
pub fn crop_contig_buffer(
    src: &RasterBuffer,
    b: CropBox,
    tracker: &Arc<AllocTracker>,
) -> Result<RasterBuffer, String> {
    let src_fmt = check_pixel_format(src)?;
    let (_, _, src_stride) = validate_contig_buffer(src, src_fmt)?;
    if b.x0.checked_add(b.w).is_none_or(|x1| x1 > src.width)
        || b.y0.checked_add(b.h).is_none_or(|y1| y1 > src.height)
    {
        return Err("crop region exceeds raster dimensions".to_owned());
    }
    let w_usize = usize::try_from(b.w).unwrap_or(0);
    let h_usize = usize::try_from(b.h).unwrap_or(0);
    let (fmt, dst_stride, mut out) = alloc_crop_out(w_usize, h_usize, src, tracker)?;
    let x0_usize = usize::try_from(b.x0).unwrap_or(0);
    let y0_usize = usize::try_from(b.y0).unwrap_or(0);

    match fmt {
        PixelFormat::Bytes(px_bytes) => {
            let x_byte = x0_usize * px_bytes;
            for y in 0..h_usize {
                let s_off = (y0_usize + y) * src_stride + x_byte;
                let d_off = y * dst_stride;
                out[d_off..d_off + dst_stride]
                    .copy_from_slice(&src.planes[0][s_off..s_off + dst_stride]);
            }
        }
        PixelFormat::SubByte(bpp) => {
            for y in 0..h_usize {
                let sy = y0_usize + y;
                let src_row = &src.planes[0][sy * src_stride..(sy + 1) * src_stride];
                let dst_row = &mut out[y * dst_stride..(y + 1) * dst_stride];
                copy_subbyte_row_span(dst_row, 0, src_row, x0_usize, w_usize, bpp);
            }
        }
    }
    let (out_vec, out_res) = out.into_parts();
    Ok(RasterBuffer {
        width: b.w,
        height: b.h,
        spp: src.spp,
        bps: src.bps.clone(),
        planar: PlanarConfig::Contig,
        planes: vec![out_vec],
        strides: vec![dst_stride],
        reservations: out_res.into_iter().collect(),
    })
}

fn invert_samples(buf: &mut RasterBuffer) {
    for byte in &mut buf.planes[0] {
        *byte = !*byte;
    }
}

/// Flips a contiguous `RasterBuffer` horizontally and/or vertically.
#[doc(hidden)]
pub fn flip_contig_buffer(
    src: &RasterBuffer,
    horiz: bool,
    vert: bool,
    tracker: &Arc<AllocTracker>,
) -> Result<RasterBuffer, String> {
    let src_fmt = check_pixel_format(src)?;
    let (w, h, src_stride) = validate_contig_buffer(src, src_fmt)?;
    let (fmt, dst_stride, mut out) = alloc_crop_out(w, h, src, tracker)?;

    for y in 0..h {
        let sy = if vert { h - 1 - y } else { y };
        let row_src = &src.planes[0][sy * src_stride..(sy + 1) * src_stride];
        let row_dst = &mut out[y * dst_stride..(y + 1) * dst_stride];
        if horiz {
            match fmt {
                PixelFormat::Bytes(px_bytes) => {
                    for x in 0..w {
                        let sx = (w - 1 - x) * px_bytes;
                        let dx = x * px_bytes;
                        row_dst[dx..dx + px_bytes].copy_from_slice(&row_src[sx..sx + px_bytes]);
                    }
                }
                PixelFormat::SubByte(bpp) => {
                    for x in 0..w {
                        let v = get_subbyte_pixel(row_src, w - 1 - x, bpp);
                        set_subbyte_pixel(row_dst, x, bpp, v);
                    }
                }
            }
        } else {
            row_dst.copy_from_slice(&row_src[..dst_stride]);
        }
    }
    let (out_vec, out_res) = out.into_parts();
    Ok(RasterBuffer {
        width: src.width,
        height: src.height,
        spp: src.spp,
        bps: src.bps.clone(),
        planar: PlanarConfig::Contig,
        planes: vec![out_vec],
        strides: vec![dst_stride],
        reservations: out_res.into_iter().collect(),
    })
}

fn rotate_bytes_blocked<const N: usize>(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    src_stride: usize,
    dst_stride: usize,
    deg: u16,
) {
    const TILE: usize = 32;
    let src_row_bytes = w * N;
    if deg == 180 {
        for y in 0..h {
            let src_row = &src[y * src_stride..y * src_stride + src_row_bytes];
            let dy_base = (h - 1 - y) * dst_stride;
            let dst_row = &mut dst[dy_base..dy_base + src_row_bytes];
            for x in 0..w {
                let s = (w - 1 - x) * N;
                let d = x * N;
                dst_row[d..d + N].copy_from_slice(&src_row[s..s + N]);
            }
        }
        return;
    }

    let mut tile = [[[0u8; N]; TILE]; TILE];
    for ty in (0..h).step_by(TILE) {
        let bh = (h - ty).min(TILE);
        for tx in (0..w).step_by(TILE) {
            let bw = (w - tx).min(TILE);
            for ry in 0..bh {
                let src_row = &src[(ty + ry) * src_stride + tx * N..][..bw * N];
                let dst_col = if deg == 90 { bh - 1 - ry } else { ry };
                for (rx, dst_col_arr) in tile.iter_mut().take(bw).enumerate() {
                    dst_col_arr[dst_col].copy_from_slice(&src_row[rx * N..(rx + 1) * N]);
                }
            }
            let dx_start = if deg == 90 { h - ty - bh } else { ty };
            for (rx, col_pixels) in tile.iter().take(bw).enumerate() {
                let dy = if deg == 90 {
                    tx + rx
                } else {
                    w - 1 - (tx + rx)
                };
                let dst_slice = &mut dst[dy * dst_stride + dx_start * N..][..bh * N];
                for (chunk, src_px) in dst_slice.chunks_exact_mut(N).zip(&col_pixels[..bh]) {
                    chunk.copy_from_slice(src_px);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rotate_bytes_blocked_dyn(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    src_stride: usize,
    dst_stride: usize,
    px_bytes: usize,
    deg: u16,
) {
    const TILE: usize = 32;
    let src_row_bytes = w * px_bytes;
    if deg == 180 {
        for y in 0..h {
            let src_row = &src[y * src_stride..y * src_stride + src_row_bytes];
            let dy_base = (h - 1 - y) * dst_stride;
            let dst_row = &mut dst[dy_base..dy_base + src_row_bytes];
            for x in 0..w {
                let s = (w - 1 - x) * px_bytes;
                let d = x * px_bytes;
                dst_row[d..d + px_bytes].copy_from_slice(&src_row[s..s + px_bytes]);
            }
        }
        return;
    }
    for ty in (0..h).step_by(TILE) {
        let y_end = (ty + TILE).min(h);
        for tx in (0..w).step_by(TILE) {
            let x_end = (tx + TILE).min(w);
            for y in ty..y_end {
                let src_row = &src[y * src_stride..y * src_stride + src_row_bytes];
                let dx_off = if deg == 90 { h - 1 - y } else { y } * px_bytes;
                for x in tx..x_end {
                    let s = x * px_bytes;
                    let dy = if deg == 90 { x } else { w - 1 - x };
                    let d = dy * dst_stride + dx_off;
                    dst[d..d + px_bytes].copy_from_slice(&src_row[s..s + px_bytes]);
                }
            }
        }
    }
}

fn rotate_contig_buffer(
    src: &RasterBuffer,
    deg: u16,
    tracker: &Arc<AllocTracker>,
) -> Result<RasterBuffer, String> {
    let src_fmt = check_pixel_format(src)?;
    let (w, h, src_stride) = validate_contig_buffer(src, src_fmt)?;
    let (dst_w, dst_h) = if deg == 180 { (w, h) } else { (h, w) };
    let (fmt, dst_stride, mut out) = alloc_crop_out(dst_w, dst_h, src, tracker)?;

    match fmt {
        PixelFormat::Bytes(1) => {
            rotate_bytes_blocked::<1>(&src.planes[0], &mut out, w, h, src_stride, dst_stride, deg);
        }
        PixelFormat::Bytes(3) => {
            rotate_bytes_blocked::<3>(&src.planes[0], &mut out, w, h, src_stride, dst_stride, deg);
        }
        PixelFormat::Bytes(4) => {
            rotate_bytes_blocked::<4>(&src.planes[0], &mut out, w, h, src_stride, dst_stride, deg);
        }
        PixelFormat::Bytes(px_bytes) => {
            rotate_bytes_blocked_dyn(
                &src.planes[0],
                &mut out,
                w,
                h,
                src_stride,
                dst_stride,
                px_bytes,
                deg,
            );
        }
        PixelFormat::SubByte(bpp) => {
            for y in 0..h {
                let src_row = &src.planes[0][y * src_stride..(y + 1) * src_stride];
                for x in 0..w {
                    let (dx, dy) = match deg {
                        90 => (h - 1 - y, x),
                        180 => (w - 1 - x, h - 1 - y),
                        _ => (y, w - 1 - x),
                    };
                    let val = get_subbyte_pixel(src_row, x, bpp);
                    let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];
                    set_subbyte_pixel(dst_row, dx, bpp, val);
                }
            }
        }
    }
    let (out_vec, out_res) = out.into_parts();
    Ok(RasterBuffer {
        width: u32::try_from(dst_w).unwrap_or(0),
        height: u32::try_from(dst_h).unwrap_or(0),
        spp: src.spp,
        bps: src.bps.clone(),
        planar: PlanarConfig::Contig,
        planes: vec![out_vec],
        strides: vec![dst_stride],
        reservations: out_res.into_iter().collect(),
    })
}

/// Sums dimensions with checked overflow checking.
#[doc(hidden)]
pub fn checked_total_dim(vals: impl Iterator<Item = u32>, axis: &str) -> Result<u32, String> {
    let mut total = 0u32;
    for v in vals {
        let Some(next) = total.checked_add(v) else {
            return Err(format!("combined image {axis} overflows u32"));
        };
        total = next;
    }
    Ok(total)
}

/// Combines cropped selections along `edge`.
#[doc(hidden)]
pub fn combine_selections(
    selections: &[RasterBuffer],
    edge: Edge,
    tracker: &Arc<AllocTracker>,
) -> Result<RasterBuffer, String> {
    let Some(first) = selections.first() else {
        return Err("no selections to combine".to_owned());
    };
    let first_fmt = check_pixel_format(first)?;
    for sel in selections {
        let sel_fmt = check_pixel_format(sel)?;
        if sel_fmt.total_bpp() != first_fmt.total_bpp() {
            return Err("cannot combine selections with differing bits per pixel".to_owned());
        }
        let _ = validate_contig_buffer(sel, sel_fmt)?;
    }
    let horiz = matches!(edge, Edge::Left | Edge::Right);

    if horiz {
        let h = first.height;
        if selections.iter().any(|s| s.height != h) {
            return Err(
                "Only equal height regions can be combined for -E left or right".to_owned(),
            );
        }
        let total_w = checked_total_dim(selections.iter().map(|s| s.width), "width")?;
        let h_usize = usize::try_from(h).unwrap_or(0);
        let (fmt, dst_stride, mut out) = alloc_crop_out(
            usize::try_from(total_w).unwrap_or(0),
            h_usize,
            first,
            tracker,
        )?;
        match fmt {
            PixelFormat::Bytes(px_bytes) => {
                let mut x_byte = 0usize;
                for sel in selections {
                    let w_bytes = usize::try_from(sel.width).unwrap_or(0) * px_bytes;
                    for y in 0..h_usize {
                        let s_off = y * sel.strides[0];
                        let d_off = y * dst_stride + x_byte;
                        out[d_off..d_off + w_bytes]
                            .copy_from_slice(&sel.planes[0][s_off..s_off + w_bytes]);
                    }
                    x_byte += w_bytes;
                }
            }
            PixelFormat::SubByte(bpp) => {
                let mut x_px = 0usize;
                for sel in selections {
                    let sel_w = usize::try_from(sel.width).unwrap_or(0);
                    let sel_stride = sel.strides[0];
                    for y in 0..h_usize {
                        let src_row = &sel.planes[0][y * sel_stride..(y + 1) * sel_stride];
                        let dst_row = &mut out[y * dst_stride..(y + 1) * dst_stride];
                        copy_subbyte_row_span(dst_row, x_px, src_row, 0, sel_w, bpp);
                    }
                    x_px += sel_w;
                }
            }
        }
        let (out_vec, out_res) = out.into_parts();
        Ok(RasterBuffer {
            width: total_w,
            height: h,
            spp: first.spp,
            bps: first.bps.clone(),
            planar: PlanarConfig::Contig,
            planes: vec![out_vec],
            strides: vec![dst_stride],
            reservations: out_res.into_iter().collect(),
        })
    } else {
        let w = first.width;
        if selections.iter().any(|s| s.width != w) {
            return Err("Only equal width regions can be combined for -E top or bottom".to_owned());
        }
        let total_h = checked_total_dim(selections.iter().map(|s| s.height), "height")?;
        let (fmt, stride, mut out) = alloc_crop_out(
            usize::try_from(w).unwrap_or(0),
            usize::try_from(total_h).unwrap_or(0),
            first,
            tracker,
        )?;
        let _ = fmt;
        let mut dst_off = 0usize;
        for sel in selections {
            let sel_h = usize::try_from(sel.height).unwrap_or(0);
            let sel_stride = sel.strides[0];
            for y in 0..sel_h {
                let s_off = y * sel_stride;
                out[dst_off..dst_off + stride]
                    .copy_from_slice(&sel.planes[0][s_off..s_off + stride]);
                dst_off += stride;
            }
        }
        let (out_vec, out_res) = out.into_parts();
        Ok(RasterBuffer {
            width: w,
            height: total_h,
            spp: first.spp,
            bps: first.bps.clone(),
            planar: PlanarConfig::Contig,
            planes: vec![out_vec],
            strides: vec![stride],
            reservations: out_res.into_iter().collect(),
        })
    }
}
