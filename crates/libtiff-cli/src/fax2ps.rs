// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `fax2ps`: converts CCITT G3/G4 TIFF facsimile pages
//! into Level 1 PostScript `imagemask` pages.

use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use crate::common::{
    BoxedIo, Photometric, TagValue, TiffFile, alloc_budgeted_bytes_capped, alloc_budgeted_cli_vec,
    checked_mul_msg, compression, dispatch_tool, expand_short_flags, get_resolution_dpi,
    get_u16_defaulted, get_u32, map_io_err, map_tiff_err, next_arg, open_tiff_read,
    open_tiff_read_bytes, parse_f64_arg, parse_pos_u32,
    read_raw_contig_or_separate_scanlines_tracked, tag_ids,
};

/// Usage text for `fax2ps`.
pub const USAGE: &str = "\
usage: fax2ps [options] [input.tif ...]
where options are:
 -w            suppress warning messages
 -l chars      set maximum output line length for generated PostScript
 -p page#      select page to print (can use multiple times)
 -x xres       set default horizontal resolution of input data (dpi)
 -y yres       set default vertical resolution of input data (lpi)
 -S            scale output to page size
 -W width      set output page width (inches), default is 8.5
 -H height     set output page height (inches), default is 11
";

const HEX_LUT: [[u8; 2]; 256] = {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut table = [[0u8; 2]; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = [DIGITS[i >> 4], DIGITS[i & 0x0f]];
        i += 1;
    }
    table
};

/// Internal parsed options for `fax2ps`.
#[doc(hidden)]
pub struct Options {
    suppress_warnings: bool,
    max_line: usize,
    pages: BTreeSet<u32>,
    default_xres: Option<f64>,
    default_yres: Option<f64>,
    scale_to_page: bool,
    page_w: Option<f64>,
    page_h: Option<f64>,
    inputs: Vec<PathBuf>,
    help: bool,
}

/// Parses `fax2ps` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "hwS", "lpxyWH");
    let mut opts = Options {
        suppress_warnings: false,
        max_line: 80,
        pages: BTreeSet::new(),
        default_xres: None,
        default_yres: None,
        scale_to_page: false,
        page_w: None,
        page_h: None,
        inputs: Vec::new(),
        help: false,
    };
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-w" => opts.suppress_warnings = true,
            "-S" => opts.scale_to_page = true,
            "-l" => {
                let raw = next_arg(&args, &mut idx, "-l", "fax2ps", USAGE)?;
                opts.max_line = parse_pos_u32(raw, "-l", "fax2ps", USAGE)? as usize;
            }
            "-p" => {
                let raw = next_arg(&args, &mut idx, "-p", "fax2ps", USAGE)?;
                let Ok(p) = raw.parse::<u32>() else {
                    return Err(format!("fax2ps: invalid page number '{raw}'\n{USAGE}"));
                };
                opts.pages.insert(p);
            }
            "-x" => {
                let raw = next_arg(&args, &mut idx, "-x", "fax2ps", USAGE)?;
                let r = parse_f64_arg(raw, "-x", "fax2ps", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("fax2ps: -x resolution must be > 0\n{USAGE}"));
                }
                opts.default_xres = Some(r);
            }
            "-y" => {
                let raw = next_arg(&args, &mut idx, "-y", "fax2ps", USAGE)?;
                let r = parse_f64_arg(raw, "-y", "fax2ps", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("fax2ps: -y resolution must be > 0\n{USAGE}"));
                }
                opts.default_yres = Some(r);
            }
            "-W" => {
                let raw = next_arg(&args, &mut idx, "-W", "fax2ps", USAGE)?;
                let w = parse_f64_arg(raw, "-W", "fax2ps", USAGE)?;
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!("fax2ps: -W width must be > 0\n{USAGE}"));
                }
                opts.page_w = Some(w);
            }
            "-H" => {
                let raw = next_arg(&args, &mut idx, "-H", "fax2ps", USAGE)?;
                let h = parse_f64_arg(raw, "-H", "fax2ps", USAGE)?;
                if !h.is_finite() || h <= 0.0 {
                    return Err(format!("fax2ps: -H height must be > 0\n{USAGE}"));
                }
                opts.page_h = Some(h);
            }
            other if other.starts_with('-') => {
                return Err(format!("fax2ps: invalid option -- '{other}'\n{USAGE}"));
            }
            path => opts.inputs.push(PathBuf::from(path)),
        }
        idx += 1;
    }
    Ok(opts)
}

/// Writes PostScript hex raster bytes wrapped at `max_line` characters.
#[doc(hidden)]
pub fn write_hex_bytes(out: &mut dyn Write, data: &[u8], max_line: usize, col: &mut usize) {
    let limit = max_line.max(2);
    let max_bytes_per_line = limit / 2;
    let mut line_buf = [0u8; 8192];
    let mut pos = 0usize;
    let mut idx = 0usize;
    while idx < data.len() {
        let avail_bytes = (limit - *col) / 2;
        if avail_bytes == 0 {
            line_buf[pos] = b'\n';
            pos += 1;
            *col = 0;
            if pos >= line_buf.len() - 4 {
                let _ = out.write_all(&line_buf[..pos]);
                pos = 0;
            }
            continue;
        }
        let room_bytes = (line_buf.len() - 4 - pos) / 2;
        let take = avail_bytes
            .min(data.len() - idx)
            .min(room_bytes.max(1).min(max_bytes_per_line));
        for &b in &data[idx..idx + take] {
            let pair = HEX_LUT[usize::from(b)];
            line_buf[pos] = pair[0];
            line_buf[pos + 1] = pair[1];
            pos += 2;
        }
        idx += take;
        *col += take * 2;
        if pos >= line_buf.len() - 4 {
            let _ = out.write_all(&line_buf[..pos]);
            pos = 0;
        }
    }
    if pos > 0 {
        let _ = out.write_all(&line_buf[..pos]);
    }
}

/// Writes a single TIFF page raster as PostScript hex data.
#[doc(hidden)]
pub fn write_page_image_hex(
    file: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    max_line: usize,
    out: &mut dyn Write,
) -> Result<(), String> {
    let row_bytes = (width as usize).div_ceil(8);
    let expected_total = checked_mul_msg(
        row_bytes,
        height as usize,
        "fax2ps: image dimensions overflow byte count",
    )?;
    let mut col = 0usize;

    if file.is_tiled() {
        let _ =
            alloc_budgeted_bytes_capped(crate::common::DEFAULT_CLI_MAX_MEM_BYTES, expected_total)?;
        let (_, _, _, _, _, raw) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        let take = raw.len().min(expected_total);
        write_hex_bytes(out, &raw[..take], max_line, &mut col);
    } else {
        let num_strips = map_tiff_err("fax2ps: failed counting strips", file.number_of_strips())?;
        let rps = get_u32(file, tag_ids::ROWSPERSTRIP)
            .unwrap_or(height)
            .clamp(1, height);
        let max_strip = map_tiff_err("fax2ps: failed computing strip size", file.strip_size())?;
        let mut strip_buf = alloc_budgeted_cli_vec(&file.tracker_arc(), max_strip)?;
        let mut remaining = expected_total;
        for s in 0..num_strips {
            if remaining == 0 {
                break;
            }
            let start_row = s.saturating_mul(rps);
            let strip_rows = rps.min(height.saturating_sub(start_row)).max(1);
            let expected_strip =
                map_tiff_err("fax2ps: strip size overflow", file.vstrip_size(strip_rows))?
                    .min(strip_buf.len());
            let n = map_tiff_err(
                "fax2ps: failed reading strip",
                file.read_encoded_strip(s, &mut strip_buf[..expected_strip]),
            )?;
            let emit_len = n.min(remaining);
            write_hex_bytes(out, &strip_buf[..emit_len], max_line, &mut col);
            remaining -= emit_len;
        }
    }

    if col > 0 {
        let _ = writeln!(out);
    }
    Ok(())
}

fn positive_dpi(val: Option<f64>) -> Option<f64> {
    val.filter(|&v| v.is_finite() && v > 0.0)
}

/// Renders matching directories from `file` to PostScript output `out`.
#[doc(hidden)]
pub fn emit_tiff_pages(
    file: &mut TiffFile<BoxedIo>,
    label: &str,
    opts: &Options,
    header_emitted: &mut bool,
    emitted_pages: &mut u32,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), String> {
    let mut dir_idx = 0u32;
    let mut any_dir_has_page_tag = false;
    loop {
        let comp = get_u16_defaulted(file, tag_ids::COMPRESSION).unwrap_or(1);
        let is_ccitt = matches!(
            comp,
            compression::CCITT_FAX3 | compression::CCITT_FAX4 | compression::CCITT_RLE
        );

        let page_num = match file.get_field(tag_ids::PAGENUMBER).as_deref() {
            Some(TagValue::Shorts(v)) if !v.is_empty() => {
                any_dir_has_page_tag = true;
                u32::from(v[0]) + 1
            }
            _ => {
                if dir_idx == 0 && !opts.pages.is_empty() && !opts.suppress_warnings {
                    let _ = writeln!(err, "{label}: No page numbers, counting directories.");
                }
                dir_idx + 1
            }
        };

        let want_page = opts.pages.is_empty() || opts.pages.contains(&page_num);
        if is_ccitt && want_page {
            let width = get_u32(file, tag_ids::IMAGEWIDTH).unwrap_or(0);
            let height = get_u32(file, tag_ids::IMAGELENGTH).unwrap_or(0);
            let spp = get_u16_defaulted(file, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
            let bps = get_u16_defaulted(file, tag_ids::BITSPERSAMPLE).unwrap_or(1);
            if spp == 1 && bps == 1 && width > 0 && height > 0 {
                let photo = get_u16_defaulted(file, tag_ids::PHOTOMETRIC)
                    .unwrap_or(Photometric::MinIsWhite as u16);
                let polarity = if photo == Photometric::MinIsBlack as u16 {
                    "false"
                } else {
                    "true"
                };
                let (file_xr, file_yr) = get_resolution_dpi(file);
                let xres = positive_dpi(file_xr)
                    .or(opts.default_xres)
                    .unwrap_or(204.0)
                    .max(1.0);
                let yres = positive_dpi(file_yr)
                    .or(opts.default_yres)
                    .unwrap_or(98.0)
                    .max(1.0);

                let img_w_pts = f64::from(width) * 72.0 / xres;
                let img_h_pts = f64::from(height) * 72.0 / yres;
                let pw_pts = opts.page_w.map_or(img_w_pts, |w| w * 72.0);
                let ph_pts = opts.page_h.map_or(img_h_pts, |h| h * 72.0);
                let scale = if opts.scale_to_page {
                    (pw_pts / img_w_pts).min(ph_pts / img_h_pts)
                } else {
                    1.0
                };
                let dw = img_w_pts * scale;
                let dh = img_h_pts * scale;
                let sx = 72.0 * scale / xres;
                let sy = 72.0 * scale / yres;
                let tx = (pw_pts - dw) / 2.0;
                let ty = f64::midpoint(ph_pts, dh);

                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let bbox_w = pw_pts.floor().max(0.0) as u64;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let bbox_h = ph_pts.floor().max(0.0) as u64;

                if !*header_emitted {
                    let _ = writeln!(out, "%!PS-Adobe-3.0");
                    let _ = writeln!(out, "%%Creator: fax2ps");
                    let _ = writeln!(out, "%%Origin: 0 0");
                    let _ = writeln!(out, "%%BoundingBox: 0 0 {bbox_w} {bbox_h}");
                    let _ = writeln!(out, "%%Pages: (atend)");
                    let _ = writeln!(out, "%%EndComments");
                    let _ = writeln!(out, "%%BeginProlog");
                    let _ = writeln!(out, "%%EndProlog");
                    *header_emitted = true;
                }

                let ordinal = *emitted_pages + 1;
                let row_bytes = (width as usize).div_ceil(8);
                let chunk = if row_bytes <= 32_768 { row_bytes } else { 1 };
                let _ = writeln!(out, "%%Page: \"{ordinal}\" {ordinal}");
                let _ = writeln!(out, "%%PageBoundingBox: 0 0 {bbox_w} {bbox_h}");
                let _ = writeln!(out, "/$pageTop save def gsave");
                let _ = writeln!(out, "{tx:.6} {ty:.6} translate");
                let _ = writeln!(out, "{sx:.6} -{sy:.6} scale");
                let _ = writeln!(out, "0 setgray");
                let _ = writeln!(out, "/scanBuf {chunk} string def");
                let _ = writeln!(out, "{width} {height} {polarity} [1 0 0 1 0 0]");
                let _ = writeln!(
                    out,
                    "{{currentfile scanBuf readhexstring pop}} bind imagemask"
                );
                write_page_image_hex(file, width, height, opts.max_line, out)?;
                let _ = writeln!(out, "showpage");
                let _ = writeln!(out, "grestore $pageTop restore");
                *emitted_pages += 1;
            }
        }

        dir_idx += 1;
        match file.read_directory() {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => return Err(format!("{label}: failed reading directory: {e}")),
        }
    }

    if !opts.pages.is_empty()
        && *emitted_pages == 0
        && !any_dir_has_page_tag
        && !opts.suppress_warnings
    {
        for &p in &opts.pages {
            let _ = writeln!(err, "{label}: No page number {p}");
        }
    }
    Ok(())
}

/// Runs `fax2ps` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("fax2ps", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), String> {
    let mut stdin = std::io::stdin();
    run_inner_with_reader(args, out, err, &mut stdin)
}

/// Runs `fax2ps` with an injected `stdin_reader` stream (exposed for integration tests).
#[doc(hidden)]
pub fn run_inner_with_reader(
    args: &[String],
    out: &mut dyn Write,
    err: &mut dyn Write,
    stdin_reader: &mut dyn std::io::Read,
) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut buf_out = BufWriter::with_capacity(256 * 1024, out);
    let mut header_emitted = false;
    let mut emitted_pages = 0u32;

    if opts.inputs.is_empty() {
        let mut stdin_bytes = Vec::new();
        if let Err(e) = stdin_reader.read_to_end(&mut stdin_bytes) {
            let _ = writeln!(err, "fax2ps: failed reading stdin: {e}");
        } else if !stdin_bytes.is_empty() {
            match open_tiff_read_bytes(stdin_bytes, None) {
                Ok(mut tf) => {
                    if let Err(msg) = emit_tiff_pages(
                        &mut tf,
                        "stdin",
                        &opts,
                        &mut header_emitted,
                        &mut emitted_pages,
                        &mut buf_out,
                        err,
                    ) {
                        let _ = writeln!(err, "fax2ps: {msg}");
                    }
                }
                Err(msg) => {
                    if !opts.suppress_warnings {
                        let _ = writeln!(err, "{msg}");
                    }
                }
            }
        } else if !opts.suppress_warnings {
            let _ = writeln!(err, "temp: Cannot read TIFF header.");
        }
    } else {
        for path in &opts.inputs {
            let mut tf = open_tiff_read(path, None)?;
            let label = path.display().to_string();
            emit_tiff_pages(
                &mut tf,
                &label,
                &opts,
                &mut header_emitted,
                &mut emitted_pages,
                &mut buf_out,
                err,
            )?;
        }
    }

    let _ = writeln!(buf_out, "%%Trailer");
    let _ = writeln!(buf_out, "%%Pages: {emitted_pages}");
    let _ = writeln!(buf_out, "%%EOF");
    map_io_err("write error", buf_out.flush())
}
