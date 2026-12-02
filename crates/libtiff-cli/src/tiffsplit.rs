// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffsplit`.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::common::{
    BoxedIo, FillOrder, LayoutSpec, OpenOptions, PlanarConfig, TiffFile, compression_from_src,
    copy_and_configure_directory, copy_raster_pixels, create_tiff_file, expand_short_flags,
    make_open_options, open_tiff_file, opt_u16_field, parse_mib_limit, req_u32_field,
    resolve_layout, tag_ids, tiff_err,
};

const USAGE: &str = "\n\nLIBTIFF, Version 4.7.2 (libtiff-rs)\n\nSplit a multi-image TIFF into single-image TIFF files\n\nusage: tiffsplit [option] input.tif [prefix]\nwhere option is:\n -M size       set the memory allocation limit in MiB. 0 to disable limit.\n";

struct SplitOptions {
    max_mem_bytes: Option<u64>,
    input: PathBuf,
    prefix: String,
    show_help: bool,
}

fn parse_args(args: &[String]) -> Result<SplitOptions, String> {
    let expanded = expand_short_flags(args, "", "M");
    let mut max_mem_bytes = Some(crate::common::DEFAULT_MEM_LIMIT_MIB * 1024 * 1024);
    let mut pos = Vec::new();
    let mut idx = 0usize;

    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            for rest in &expanded[idx + 1..] {
                pos.push(rest.clone());
            }
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            pos.push(arg.clone());
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "--help" => {
                return Ok(SplitOptions {
                    max_mem_bytes,
                    input: PathBuf::new(),
                    prefix: String::from("x"),
                    show_help: true,
                });
            }
            "-M" => {
                idx += 1;
                let val = expanded
                    .get(idx)
                    .ok_or_else(|| String::from("tiffsplit: option requires an argument -- 'M'"))?;
                max_mem_bytes = parse_mib_limit(val, "-M")?;
            }
            other => return Err(format!("tiffsplit: invalid option -- '{other}'")),
        }
        idx += 1;
    }

    if pos.is_empty() || pos.len() > 2 {
        return Err(String::new());
    }
    let input = PathBuf::from(&pos[0]);
    let prefix = pos.get(1).cloned().unwrap_or_else(|| String::from("x"));
    Ok(SplitOptions {
        max_mem_bytes,
        input,
        prefix,
        show_help: false,
    })
}

/// Executes `tiffsplit` with CLI arguments (excluding `argv[0]`).
///
/// Emits `<prefix>%07u.tif` (`1`-indexed) matching installed `LibTIFF` 4.7.2 runtime
/// behavior while preserving `Classic` vs `BigTIFF` and byte order per page.
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    run_impl(args, out, err)
}

fn run_impl(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(msg) => {
            if !msg.is_empty() {
                let _ = writeln!(err, "{msg}");
            }
            let _ = write!(err, "{USAGE}");
            return 1;
        }
    };
    if opts.show_help {
        let _ = write!(out, "{USAGE}");
        return 0;
    }

    let open_opts = make_open_options(opts.max_mem_bytes, true);
    let mut src = match open_tiff_file(&opts.input, "r", open_opts.clone()) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            return 1;
        }
    };

    let mut write_mode = String::from(if src.is_bigtiff() { "w8" } else { "w4" });
    write_mode.push(if src.is_big_endian() { 'b' } else { 'l' });

    let mut page_num = 1u32;
    loop {
        let out_name = format!("{}{page_num:07}.tif", opts.prefix);
        if let Err(e) = split_copy_page(&mut src, Path::new(&out_name), &write_mode, &open_opts) {
            let _ = writeln!(err, "{e}");
            return 1;
        }
        let _ = writeln!(out, "{out_name}");

        if !src.read_directory().unwrap_or(false) {
            break;
        }
        page_num = page_num.saturating_add(1);
    }

    0
}

fn split_copy_page(
    src: &mut TiffFile<BoxedIo>,
    out_path: &Path,
    write_mode: &str,
    open_opts: &OpenOptions,
) -> Result<(), String> {
    let mut dst = create_tiff_file(out_path, write_mode, open_opts.clone())?;
    let w = req_u32_field(src, tag_ids::IMAGEWIDTH, "ImageWidth")?;
    let h = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
    let planar = match opt_u16_field(src, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let fo = match opt_u16_field(src, tag_ids::FILLORDER).unwrap_or(1) {
        2 => FillOrder::Lsb2Msb,
        _ => FillOrder::Msb2Lsb,
    };
    let comp = compression_from_src(src);
    let layout = resolve_layout(Some(src), &dst, h, LayoutSpec::Preserve);
    copy_and_configure_directory(src, &mut dst, w, h, planar, fo, &comp, layout)?;
    copy_raster_pixels(src, &mut dst, planar, layout)?;
    let _ = dst.write_directory().map_err(tiff_err)?;
    let _ = dst.close().map_err(tiff_err)?;
    Ok(())
}
