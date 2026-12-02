// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffinfo`.

use std::fmt::Write as _;
use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, ByteOrder, FieldRegistry, FillOrder, IfdReadOptions, OpenOptions, PrintFlags,
    TagValue, TiffFile, TiffIo, TrackedVec, alloc_budgeted_cli_vec, expand_short_flags,
    make_open_options, open_tiff_file, opt_u16_field, parse_c_u64, parse_mib_limit, req_u32_field,
    tag_ids, tiff_err,
};

const USAGE: &str = "\
LIBTIFF, Version 4.7.2 (libtiff-rs)
Display information about TIFF files

usage: tiffinfo [options] input...
where options are:
 -D\t\tread data
 -i\t\tignore read errors
 -c\t\tdisplay data for grey/color response curve or colormap
 -d\t\tdisplay raw/decoded image data
 -f lsb2msb\tforce lsb-to-msb FillOrder for input
 -f msb2lsb\tforce msb-to-lsb FillOrder for input
 -j\t\tshow JPEG tables
 -o offset\tset initial directory offset
 -r\t\tread/display raw image data instead of decoded data
 -s\t\tdisplay strip offsets and byte counts
 -w\t\tdisplay raw data in words rather than bytes
 -z\t\tenable strip chopping
 -M size\tset the memory allocation limit in MiB. 0 to disable limit
 -#\t\tset initial directory (first directory is # 0)
 -W\t\twarn about unknown tags
";

/// Internal parsed options for `tiffinfo`.
#[doc(hidden)]
#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct InfoOptions {
    read_data: bool,
    ignore_errors: bool,
    show_curves_colormap: bool,
    show_data: bool,
    force_fill_order: Option<FillOrder>,
    show_jpeg_tables: bool,
    dir_offset: Option<u64>,
    raw_data: bool,
    show_strips: bool,
    show_words: bool,
    strip_chop: bool,
    max_mem_bytes: Option<u64>,
    dir_num: Option<u32>,
    warn_unknown: bool,
    show_help: bool,
    inputs: Vec<PathBuf>,
}

/// Parses `tiffinfo` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<InfoOptions, String> {
    let expanded = expand_short_flags(args, "hDicdjrswzW", "foM");
    let mut opts = InfoOptions {
        max_mem_bytes: Some(crate::common::DEFAULT_MEM_LIMIT_MIB * 1024 * 1024),
        ..InfoOptions::default()
    };
    let mut idx = 0usize;
    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            for rest in &expanded[idx + 1..] {
                opts.inputs.push(PathBuf::from(rest));
            }
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            opts.inputs.push(PathBuf::from(arg));
            idx += 1;
            continue;
        }
        if let Some(num_str) = arg.strip_prefix('-')
            && !num_str.is_empty()
            && num_str.bytes().all(|b| b.is_ascii_digit())
        {
            let n = num_str
                .parse::<u32>()
                .map_err(|_| format!("tiffinfo: invalid directory index '{arg}'"))?;
            opts.dir_num = Some(n);
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-D" => opts.read_data = true,
            "-i" => opts.ignore_errors = true,
            "-c" => opts.show_curves_colormap = true,
            "-d" => {
                opts.show_data = true;
                opts.read_data = true;
            }
            "-j" => opts.show_jpeg_tables = true,
            "-r" => opts.raw_data = true,
            "-s" => opts.show_strips = true,
            "-w" => opts.show_words = true,
            "-z" => opts.strip_chop = true,
            "-W" => opts.warn_unknown = true,
            "-f" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffinfo: option requires an argument -- 'f'"))?;
                opts.force_fill_order = Some(match val.as_str() {
                    "lsb2msb" => FillOrder::Lsb2Msb,
                    "msb2lsb" => FillOrder::Msb2Lsb,
                    _ => return Err(format!("tiffinfo: invalid fill order '{val}'")),
                });
            }
            "-o" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffinfo: option requires an argument -- 'o'"))?;
                opts.dir_offset = Some(parse_c_u64(val)?);
            }
            "-M" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffinfo: option requires an argument -- 'M'"))?;
                opts.max_mem_bytes = parse_mib_limit(val, "-M")?;
            }
            other => {
                return Err(format!("tiffinfo: invalid option -- '{other}'"));
            }
        }
        idx += 1;
    }

    if opts.inputs.is_empty() {
        return Err(String::from("tiffinfo: missing input file"));
    }
    Ok(opts)
}

/// Executes `tiffinfo` with CLI arguments (excluding `argv[0]`), writing output to `out`
/// and errors/warnings to `err`.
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

    let open_opts: OpenOptions = make_open_options(opts.max_mem_bytes, opts.strip_chop);
    let mode = if opts.strip_chop { "rC" } else { "rc" };
    let multiple = opts.inputs.len() > 1;
    let mut exit_code = 0i32;

    for path in &opts.inputs {
        if multiple {
            let _ = writeln!(out, "File {}:", path.display());
        }
        let mut tif = match open_tiff_file(path, mode, open_opts.clone()) {
            Ok(f) => f,
            Err(e) => {
                let _ = writeln!(err, "{e}");
                exit_code = 1;
                continue;
            }
        };

        if let Some(off) = opts.dir_offset {
            if let Err(e) = tif.set_sub_directory(off) {
                let _ = writeln!(
                    err,
                    "TIFFReadDirectory: Failed to read directory at offset {off}: {e}"
                );
                exit_code = 1;
                continue;
            }
            if !process_single_dir(&mut tif, &opts, None, out, err) && !opts.ignore_errors {
                exit_code = 1;
            }
            continue;
        }

        if let Some(dir) = opts.dir_num {
            if tif.set_directory(dir).unwrap_or(false)
                && !process_single_dir(&mut tif, &opts, None, out, err)
                && !opts.ignore_errors
            {
                exit_code = 1;
            }
            continue;
        }

        let mut dir_idx = 0u32;
        loop {
            if !process_single_dir(&mut tif, &opts, Some(dir_idx), out, err) && !opts.ignore_errors
            {
                exit_code = 1;
            }
            let next_res = tif.read_directory();
            if let Ok(true) = next_res {
                dir_idx = dir_idx.saturating_add(1);
            } else {
                if (next_res.is_err() || !tif.last_directory()) && !opts.ignore_errors {
                    let _ = writeln!(err, "TIFFReadDirectory: Failed to read next directory.");
                    exit_code = 1;
                }
                break;
            }
        }
    }

    let _ = IfdReadOptions::default();
    exit_code
}

fn process_single_dir(
    tif: &mut TiffFile<BoxedIo>,
    opts: &InfoOptions,
    dir_header_idx: Option<u32>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> bool {
    if opts.warn_unknown {
        emit_unknown_tag_warnings(tif, err);
    }
    if let Some(idx) = dir_header_idx {
        let _ = writeln!(out, "=== TIFF directory {idx} ===");
    }
    let dir_text = format_tiffinfo_directory(tif, opts);
    let _ = write!(out, "{dir_text}");

    let ok = if opts.read_data || opts.show_data {
        read_and_display_data(tif, opts, out, err)
    } else {
        true
    };
    if dir_header_idx.is_some() {
        let _ = writeln!(out);
    }
    ok
}

fn emit_unknown_tag_warnings(tif: &TiffFile<BoxedIo>, err: &mut dyn Write) {
    let reg = tif.field_registry();
    for idx in 0..reg.tag_list_count() {
        if let Some(tag) = reg.tag_list_entry(idx)
            && let Some(info) = reg.find_field(tag, None)
            && info.is_anonymous
            && tif.has_field(tag)
        {
            let _ = writeln!(
                err,
                "TIFFReadDirectory: Warning, Unknown field with tag {tag} (0x{tag:x}) encountered."
            );
        }
    }
}

fn lookup_label(table: &[(u64, &'static str)], code: u64) -> &'static str {
    for &(k, v) in table {
        if k == code {
            return v;
        }
    }
    "unknown"
}

/// Formats directory metadata string for `tif`.
#[doc(hidden)]
#[must_use]
pub fn format_tiffinfo_directory(tif: &TiffFile<BoxedIo>, opts: &InfoOptions) -> String {
    let mut s = String::new();
    let off = tif.current_dir_offset();
    if off > 0 {
        let _ = writeln!(s, "TIFF Directory at offset 0x{off:x} ({off})");
    }

    if let (Some(w), Some(l)) = (
        get_u64(tif, tag_ids::IMAGEWIDTH),
        get_u64(tif, tag_ids::IMAGELENGTH),
    ) {
        let _ = write!(s, "  Image Width: {w} Image Length: {l}");
        if let Some(d) = get_u64(tif, tag_ids::IMAGEDEPTH) {
            let _ = write!(s, " Image Depth: {d}");
        }
        s.push('\n');
    }

    if let (Some(tw), Some(tl)) = (
        get_u64(tif, tag_ids::TILEWIDTH),
        get_u64(tif, tag_ids::TILELENGTH),
    ) {
        let _ = write!(s, "  Tile Width: {tw} Tile Length: {tl}");
        if let Some(td) = get_u64(tif, tag_ids::TILEDEPTH) {
            let _ = write!(s, " Tile Depth: {td}");
        }
        s.push('\n');
    }

    if let (Some(xr), Some(yr)) = (
        get_f64(tif, tag_ids::XRESOLUTION),
        get_f64(tif, tag_ids::YRESOLUTION),
    ) {
        let _ = write!(s, "  Resolution: {}, {}", format_g(xr), format_g(yr));
        if let Some(unit) = get_u64(tif, tag_ids::RESOLUTIONUNIT) {
            let unit_label = match unit {
                1 => " (unitless)",
                2 => " pixels/inch",
                3 => " pixels/cm",
                _ => "",
            };
            s.push_str(unit_label);
        }
        s.push('\n');
    }

    if let Some(TagValue::Shorts(bps)) = tif.get_field(tag_ids::BITSPERSAMPLE).as_deref() {
        let _ = write!(s, "  Bits/Sample: ");
        for (i, &b) in bps.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{b}");
        }
        s.push('\n');
    }

    if let Some(TagValue::Shorts(sf)) = tif.get_field(tag_ids::SAMPLEFORMAT).as_deref() {
        const SF_LABELS: &[(u64, &str)] = &[
            (1, "unsigned integer"),
            (2, "signed integer"),
            (3, "IEEE floating point"),
            (4, "untyped data"),
            (5, "complex signed integer"),
            (6, "complex IEEE floating point"),
        ];
        let _ = write!(s, "  Sample Format: ");
        for (i, &code) in sf.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(lookup_label(SF_LABELS, u64::from(code)));
        }
        s.push('\n');
    }

    if let Some(comp) = get_u64(tif, tag_ids::COMPRESSION) {
        if let Some(info) = tif.find_codec(u16::try_from(comp).unwrap_or(0)) {
            let _ = writeln!(s, "  Compression Scheme: {}", info.name);
        } else {
            let _ = writeln!(s, "  Compression Scheme: scheme {comp}");
        }
    }

    if let Some(photo) = get_u64(tif, tag_ids::PHOTOMETRIC) {
        const PHOTO_LABELS: &[(u64, &str)] = &[
            (0, "min-is-white"),
            (1, "min-is-black"),
            (2, "RGB color"),
            (3, "palette color (RGB from colormap)"),
            (4, "transparency mask"),
            (5, "separated"),
            (6, "YCbCr"),
            (8, "CIE L*a*b*"),
            (9, "ICC L*a*b*"),
            (10, "ITU L*a*b*"),
            (32803, "CFA"),
            (32844, "CIE Log2(L)"),
            (32845, "CIE Log2(L) (u',v')"),
            (34892, "LinearRaw"),
        ];
        let _ = writeln!(
            s,
            "  Photometric Interpretation: {}",
            lookup_label(PHOTO_LABELS, photo)
        );
    }

    if let Some(TagValue::Shorts(es)) = tif.get_field(tag_ids::EXTRASAMPLES).as_deref() {
        let _ = write!(s, "  Extra Samples: {}<", es.len());
        for (i, &code) in es.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(match code {
                1 => "assoc-alpha",
                2 => "unassoc-alpha",
                _ => "unspecified",
            });
        }
        s.push_str(">\n");
    }

    if let Some(fo) = get_u64(tif, tag_ids::FILLORDER) {
        const FO_LABELS: &[(u64, &str)] = &[(1, "msb-to-lsb"), (2, "lsb-to-msb")];
        let _ = writeln!(s, "  FillOrder: {}", lookup_label(FO_LABELS, fo));
    }

    if let Some(orient) = get_u64(tif, tag_ids::ORIENTATION) {
        const ORIENT_LABELS: &[(u64, &str)] = &[
            (1, "row 0 top, col 0 lhs"),
            (2, "row 0 top, col 0 rhs"),
            (3, "row 0 bottom, col 0 rhs"),
            (4, "row 0 bottom, col 0 lhs"),
            (5, "row 0 lhs, col 0 top"),
            (6, "row 0 rhs, col 0 top"),
            (7, "row 0 rhs, col 0 bottom"),
            (8, "row 0 lhs, col 0 bottom"),
        ];
        let _ = writeln!(s, "  Orientation: {}", lookup_label(ORIENT_LABELS, orient));
    }

    if let Some(spp) = get_u64(tif, tag_ids::SAMPLESPERPIXEL) {
        let _ = writeln!(s, "  Samples/Pixel: {spp}");
    }
    if let Some(rps) = get_u64(tif, tag_ids::ROWSPERSTRIP) {
        let _ = writeln!(s, "  Rows/Strip: {rps}");
    }
    if let Some(pc) = get_u64(tif, tag_ids::PLANARCONFIG) {
        const PC_LABELS: &[(u64, &str)] =
            &[(1, "single image plane"), (2, "separate image planes")];
        let _ = writeln!(s, "  Planar Configuration: {}", lookup_label(PC_LABELS, pc));
    }
    if let Some(TagValue::Shorts(pn)) = tif.get_field(tag_ids::PAGENUMBER).as_deref()
        && pn.len() >= 2
    {
        let _ = writeln!(s, "  Page Number: {}-{}", pn[0], pn[1]);
    }
    // Print remaining explicitly set fields not printed above (excluding managed/special tags).
    let mut base_out = String::new();
    let reg: &FieldRegistry = tif.field_registry();
    let _ = tif.print_directory(&mut base_out, PrintFlags::NONE);
    for line in base_out.lines() {
        // Keep unknown/descriptive tags formatted cleanly while skipping lines already formatted above.
        if is_header_summary_line(line) || line == "  Color Map: (present)" {
            continue;
        }
        if let Some(trimmed) = line.strip_prefix("  ")
            && let Some((label, _)) = trimmed.split_once(": ")
            && let Some(info) = crate::common::lookup_field_by_name_or_id(reg, label)
            && let Some(TagValue::Ascii(raw)) = tif.get_field(info.tag).as_deref()
        {
            let _ = writeln!(s, "  {label}: {raw}");
            continue;
        }
        let _ = writeln!(s, "{line}");
    }

    if let Some(pred) = get_u64(tif, tag_ids::PREDICTOR) {
        const PRED_LABELS: &[(u64, &str)] = &[
            (1, "none"),
            (2, "horizontal differencing"),
            (3, "floating point predictor"),
        ];
        let label = lookup_label(PRED_LABELS, pred);
        let _ = writeln!(s, "  Predictor: {label} {pred} (0x{pred:x})");
    }

    if opts.show_jpeg_tables
        && let Some(TagValue::Undefined(tbl) | TagValue::Bytes(tbl)) =
            tif.get_field(tag_ids::JPEGTABLES).as_deref()
    {
        let _ = writeln!(s, "  JPEG Tables: ({} bytes)", tbl.len());
    }

    if let Some(TagValue::Shorts(cmap)) = tif.get_field(tag_ids::COLORMAP).as_deref() {
        let entries = cmap.len() / 3;
        if opts.show_curves_colormap {
            let _ = writeln!(s, "  Color Map: ");
            for i in 0..entries {
                let r = cmap[i];
                let g = cmap[entries + i];
                let b = cmap[2 * entries + i];
                let _ = writeln!(s, "    {i:4}: {r:5} {g:5} {b:5}");
            }
        } else {
            let _ = writeln!(s, "  Color Map: (present)");
        }
    }

    if let Some(TagValue::Shorts(tf)) = tif.get_field(tag_ids::TRANSFERFUNCTION).as_deref() {
        let bps = opt_u16_field(tif, tag_ids::BITSPERSAMPLE).unwrap_or(8);
        let plane_len = 1usize.checked_shl(u32::from(bps)).unwrap_or(usize::MAX);
        if opts.show_curves_colormap {
            let _ = writeln!(s, "  Transfer Function: ");
            if !tf.is_empty() && bps <= 16 && tf.len().is_multiple_of(plane_len) {
                let planes = tf.len() / plane_len;
                for i in 0..plane_len {
                    let _ = write!(s, "    {i:2}:");
                    for p in 0..planes {
                        let _ = write!(s, " {:5}", tf[p * plane_len + i]);
                    }
                    let _ = writeln!(s);
                }
            } else {
                for (i, &val) in tf.iter().enumerate() {
                    let _ = writeln!(s, "    {i:2}: {val:5}");
                }
            }
        } else {
            let _ = writeln!(s, "  Transfer Function: (present)");
        }
    }

    if opts.show_strips {
        let mut strip_out = String::new();
        let _ = tif.print_directory(&mut strip_out, PrintFlags::STRIPS);
        for line in strip_out.lines() {
            if line.trim_start().ends_with("Strips:")
                || line.trim_start().ends_with("Tiles:")
                || line.trim_start().contains(": [")
            {
                let _ = writeln!(s, "{line}");
            }
        }
    }

    s
}

fn is_header_summary_line(line: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "TIFF Directory at offset",
        "Image Width:",
        "Tile Width:",
        "Resolution:",
        "Bits/Sample:",
        "Sample Format:",
        "Compression Scheme:",
        "Photometric Interpretation:",
        "Extra Samples:",
        "Orientation:",
        "Samples/Pixel:",
        "Rows/Strip:",
        "Planar Configuration:",
        "PageNumber:",
        "FillOrder:",
        "Predictor:",
        "JPEGTables:",
    ];
    let trimmed = line.trim_start();
    PREFIXES.iter().any(|p| trimmed.starts_with(p))
}

fn get_u64(tif: &TiffFile<BoxedIo>, tag: u32) -> Option<u64> {
    tif.get_field(tag).and_then(|v| v.first_u64())
}

fn get_f64(tif: &TiffFile<BoxedIo>, tag: u32) -> Option<f64> {
    tif.get_field(tag)
        .and_then(|v| v.to_f64_lossy_vec())
        .and_then(|v| v.into_iter().next())
}

fn format_g(v: f64) -> String {
    let s = format!("{v:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn read_and_display_data(
    tif: &mut TiffFile<BoxedIo>,
    opts: &InfoOptions,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> bool {
    match read_and_display_inner(tif, opts, out, err) {
        Ok(ok) => ok,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            false
        }
    }
}

/// Reads and formats a single TIFF directory according to `opts`.
#[doc(hidden)]
pub fn read_and_display_inner(
    tif: &mut TiffFile<BoxedIo>,
    opts: &InfoOptions,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<bool, String> {
    let mut ok = true;
    let invert_bits = opts.force_fill_order.is_some_and(|fo| {
        let actual = match opt_u16_field(tif, tag_ids::FILLORDER).unwrap_or(1) {
            2 => FillOrder::Lsb2Msb,
            _ => FillOrder::Msb2Lsb,
        };
        fo != actual
    });

    let total_striles = if tif.is_tiled() {
        tif.number_of_tiles()
    } else {
        tif.number_of_strips()
    }
    .map_err(tiff_err)?;
    if total_striles > 0
        && let Err(e) = tif.strile_offset(total_striles - 1)
    {
        return Err(format!(
            "invalid strile table for {total_striles} expected striles: {e}"
        ));
    }

    let tracker = tif.tracker_arc();
    if opts.raw_data {
        let file_len = tif.io().len().map_err(tiff_err)?;
        let mut buf = TrackedVec::new_untracked(Vec::new());
        let mut consecutive_errs = 0u32;
        for idx in 0..total_striles {
            let sz = tif.strile_byte_count(idx).map_err(tiff_err)?;
            let off = tif.strile_offset(idx).map_err(tiff_err)?;
            if off.checked_add(sz).is_none_or(|end| end > file_len) {
                let _ = writeln!(
                    err,
                    "read error on strile {idx}: byte range {off}..+{sz} exceeds file length {file_len}"
                );
                ok = false;
                consecutive_errs = consecutive_errs.saturating_add(1);
                if !opts.ignore_errors || consecutive_errs >= 16 {
                    break;
                }
                continue;
            }
            let Ok(needed) = usize::try_from(sz) else {
                return Err(format!("strile {idx} byte count {sz} overflows usize"));
            };
            if needed > buf.len() {
                drop(buf);
                buf = alloc_budgeted_cli_vec(&tracker, needed)?;
            }
            let res = if tif.is_tiled() {
                tif.read_raw_tile(idx, &mut buf[..needed])
            } else {
                tif.read_raw_strip(idx, &mut buf[..needed])
            };
            match res {
                Ok(n) => {
                    consecutive_errs = 0;
                    if invert_bits {
                        for b in &mut buf[..n] {
                            *b = b.reverse_bits();
                        }
                    }
                    if opts.show_data {
                        let label = if tif.is_tiled() { "Tile" } else { "Strip" };
                        let _ = writeln!(out, "{label} {idx}:");
                        format_raw_dump(&buf[..n], opts.show_words, tif.format().byte_order, out);
                    }
                }
                Err(e) => {
                    let _ = writeln!(err, "read error on strile {idx}: {e}");
                    ok = false;
                    consecutive_errs = consecutive_errs.saturating_add(1);
                    if !opts.ignore_errors || consecutive_errs >= 16 {
                        break;
                    }
                }
            }
        }
        return Ok(ok);
    }

    if tif.is_tiled() {
        let width = req_u32_field(tif, tag_ids::IMAGEWIDTH, "ImageWidth")?;
        let height = req_u32_field(tif, tag_ids::IMAGELENGTH, "ImageLength")?;
        let tw = req_u32_field(tif, tag_ids::TILEWIDTH, "TileWidth").unwrap_or(width);
        let th = req_u32_field(tif, tag_ids::TILELENGTH, "TileLength").unwrap_or(height);
        let spp = opt_u16_field(tif, tag_ids::SAMPLESPERPIXEL)
            .unwrap_or(1)
            .max(1);
        let planes = if opt_u16_field(tif, tag_ids::PLANARCONFIG).unwrap_or(1) == 2 {
            spp
        } else {
            1
        };
        let tile_bytes = tif.tile_size().map_err(tiff_err)?;
        let tile_row_bytes = tif.tile_row_size().map_err(tiff_err)?;
        let mut buf = alloc_budgeted_cli_vec(&tracker, tile_bytes)?;
        let mut consecutive_errs = 0u32;
        for plane in 0..planes {
            let mut y = 0u32;
            while y < height {
                let mut x = 0u32;
                while x < width {
                    let tile = tif.compute_tile(x, y, 0, plane).map_err(tiff_err)?;
                    match tif.read_encoded_tile(tile, &mut buf) {
                        Ok(n) => {
                            consecutive_errs = 0;
                            if invert_bits {
                                for b in &mut buf[..n] {
                                    *b = b.reverse_bits();
                                }
                            }
                            if opts.show_data {
                                let _ = writeln!(out, "Tile ({x},{y}):");
                                format_decoded_rows(
                                    &buf[..n],
                                    tile_row_bytes,
                                    opts.show_words,
                                    out,
                                );
                            }
                        }
                        Err(e) => {
                            let _ = writeln!(err, "read error on tile ({x},{y}): {e}");
                            ok = false;
                            consecutive_errs = consecutive_errs.saturating_add(1);
                            if !opts.ignore_errors || consecutive_errs >= 16 {
                                return Ok(false);
                            }
                        }
                    }
                    x = x.saturating_add(tw);
                }
                y = y.saturating_add(th);
            }
        }
    } else {
        let row_bytes = tif.vstrip_size(1).map_err(tiff_err)?;
        let max_strip = tif.strip_size().map_err(tiff_err)?;
        let alloc_len = max_strip.max(row_bytes);
        let mut buf = alloc_budgeted_cli_vec(&tracker, alloc_len)?;
        let mut consecutive_errs = 0u32;
        for strip in 0..total_striles {
            match tif.read_encoded_strip(strip, &mut buf) {
                Ok(n) => {
                    consecutive_errs = 0;
                    if invert_bits {
                        for b in &mut buf[..n] {
                            *b = b.reverse_bits();
                        }
                    }
                    if opts.show_data {
                        let _ = writeln!(out, "Strip {strip}:");
                        format_decoded_rows(&buf[..n], row_bytes, opts.show_words, out);
                    }
                }
                Err(e) => {
                    let _ = writeln!(err, "read error on strip {strip}: {e}");
                    ok = false;
                    consecutive_errs = consecutive_errs.saturating_add(1);
                    if !opts.ignore_errors || consecutive_errs >= 16 {
                        break;
                    }
                }
            }
        }
    }
    Ok(ok)
}

fn format_decoded_rows(data: &[u8], row_bytes: usize, _words: bool, out: &mut dyn Write) {
    for row in data.chunks(row_bytes.max(1)) {
        for (i, &b) in row.iter().enumerate() {
            let _ = write!(out, " {b:02x}");
            if (i + 1) % 24 == 0 {
                let _ = writeln!(out);
            }
        }
        let _ = writeln!(out);
    }
}

fn format_raw_dump(data: &[u8], words: bool, _order: ByteOrder, out: &mut dyn Write) {
    if words {
        for (count, chunk) in data.chunks_exact(2).enumerate() {
            if count.is_multiple_of(15) {
                if count > 0 {
                    let _ = writeln!(out);
                }
                let _ = write!(out, " ");
            }
            let w = u16::from_ne_bytes([chunk[0], chunk[1]]);
            let _ = write!(out, " {w:04x}");
        }
        let _ = writeln!(out);
    } else {
        for (i, &b) in data.iter().enumerate() {
            if i % 24 == 0 {
                if i > 0 {
                    let _ = writeln!(out);
                }
                let _ = write!(out, " ");
            }
            let _ = write!(out, " {b:02x}");
        }
        if data.len().is_multiple_of(24) && !data.is_empty() {
            let _ = writeln!(out, "\n ");
        } else {
            let _ = writeln!(out);
        }
    }
}
