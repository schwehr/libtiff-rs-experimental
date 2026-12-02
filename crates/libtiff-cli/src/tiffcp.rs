// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust drop-in replacement for `LibTIFF` 4.7.2 `tiffcp`.

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, ByteOrder, CompressionSpec, FillOrder, LayoutSpec, PlanarConfig, RasterBuffer,
    TagValue, TiffFile, build_write_mode, compression_from_src, convert_planar_tracked,
    copy_and_configure_directory, copy_raster_pixels, expand_short_flags, is_subsampled_ycbcr,
    make_open_options, open_tiff_file, opt_u16_field, parse_c_u64, parse_compression_spec,
    parse_mib_limit, read_raster_buffer, req_u32_field, resolve_layout, tag_ids, tiff_err,
    write_raster_buffer,
};

const USAGE: &str = "\
LIBTIFF, Version 4.7.2 (libtiff-rs)
Copy, convert, or combine TIFF files

usage: tiffcp [options] input... output
where options are:
 -a              append to output instead of overwriting
 -o offset       set initial directory offset
 -p contig       pack samples contiguously (e.g. RGBRGB...)
 -p separate     store samples separately (e.g. RRR...GGG...BBB...)
 -s              write output in strips
 -t              write output in tiles
 -x              force the merged tiff pages in sequence
 -8              write BigTIFF instead of default ClassicTIFF
 -4              write ClassicTIFF (explicit)
 -B              write big-endian instead of native byte order
 -L              write little-endian instead of native byte order
 -M              disable use of memory-mapped files
 -C              disable strip chopping
 -i              ignore read errors
 -b file[,#]     bias (dark) monochrome image to be subtracted from all others
 -,=%            use % rather than , to separate image #'s
 -m size         set maximum memory allocation size (MiB). 0 to disable limit.
 -r #            make each strip have no more than # rows
 -w #            set output tile width (pixels)
 -l #            set output tile length (pixels)
 -f lsb2msb      force lsb-to-msb FillOrder for output
 -f msb2lsb      force msb-to-lsb FillOrder for output
 -c codec[:opts] compress output (none, packbits, lzw, zip, g3, g4, lzma, zstd, webp, jpeg, lerc, jbig, pixarlog, sgilog)
";

#[allow(clippy::struct_excessive_bools)]
struct CpOptions {
    append: bool,
    dir_offset: Option<u64>,
    planar: Option<PlanarConfig>,
    layout: LayoutSpec,
    sequence_pages: bool,
    bigtiff: bool,
    byte_order: Option<ByteOrder>,
    disable_mmap: bool,
    strip_chop: bool,
    ignore_errors: bool,
    bias_spec: Option<String>,
    comma_sep: Option<char>,
    max_mem_bytes: Option<u64>,
    fill_order: Option<FillOrder>,
    compression: Option<CompressionSpec>,
    show_help: bool,
    inputs: Vec<String>,
    output: PathBuf,
}

fn parse_args(args: &[String]) -> Result<CpOptions, String> {
    let mut opts = CpOptions {
        append: false,
        dir_offset: None,
        planar: None,
        layout: LayoutSpec::Preserve,
        sequence_pages: false,
        bigtiff: false,
        byte_order: None,
        disable_mmap: false,
        strip_chop: true,
        ignore_errors: false,
        bias_spec: None,
        comma_sep: Some(','),
        max_mem_bytes: Some(crate::common::DEFAULT_MEM_LIMIT_MIB * 1024 * 1024),
        fill_order: None,
        compression: None,
        show_help: false,
        inputs: Vec::new(),
        output: PathBuf::new(),
    };
    let expanded = expand_short_flags(args, "hax84BLMCist", "opfwrclbm");
    let mut positional = Vec::new();
    let mut idx = 0usize;

    while idx < expanded.len() {
        let arg = &expanded[idx];
        if arg == "--" {
            positional.extend(expanded[idx + 1..].iter().cloned());
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            positional.push(arg.clone());
            idx += 1;
            continue;
        }
        if let Some(sep) = arg.strip_prefix("-,=") {
            opts.comma_sep = sep.chars().next();
            idx += 1;
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-a" => opts.append = true,
            "-x" => opts.sequence_pages = true,
            "-8" => opts.bigtiff = true,
            "-4" => opts.bigtiff = false,
            "-B" => opts.byte_order = Some(ByteOrder::Big),
            "-L" => opts.byte_order = Some(ByteOrder::Little),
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
            "-o" => {
                let v = next_arg(&expanded, &mut idx, "-o")?;
                opts.dir_offset = Some(parse_c_u64(v)?);
            }
            "-p" => {
                let v = next_arg(&expanded, &mut idx, "-p")?;
                opts.planar = Some(match v {
                    "contig" => PlanarConfig::Contig,
                    "separate" => PlanarConfig::Separate,
                    _ => return Err(format!("tiffcp: unknown planar config '{v}'")),
                });
            }
            "-f" => {
                let v = next_arg(&expanded, &mut idx, "-f")?;
                opts.fill_order = Some(match v {
                    "lsb2msb" => FillOrder::Lsb2Msb,
                    "msb2lsb" => FillOrder::Msb2Lsb,
                    _ => return Err(format!("tiffcp: unknown fill order '{v}'")),
                });
            }
            "-r" => {
                let v = next_arg(&expanded, &mut idx, "-r")?;
                let rps = if v == "-1" {
                    u32::MAX
                } else if let Ok(n) = v.parse::<u32>() {
                    n
                } else {
                    return Err(format!("tiffcp: invalid -r rows '{v}'"));
                };
                opts.layout = LayoutSpec::Stripped {
                    rows_per_strip: Some(rps),
                };
            }
            "-w" => {
                let v = next_arg(&expanded, &mut idx, "-w")?;
                let w = parse_pos_u32(v, "-w")?;
                let height = match opts.layout {
                    LayoutSpec::Tiled { height, .. } => height,
                    _ => None,
                };
                opts.layout = LayoutSpec::Tiled {
                    width: Some(w),
                    height,
                };
            }
            "-l" => {
                let v = next_arg(&expanded, &mut idx, "-l")?;
                let h = parse_pos_u32(v, "-l")?;
                let width = match opts.layout {
                    LayoutSpec::Tiled { width, .. } => width,
                    _ => None,
                };
                opts.layout = LayoutSpec::Tiled {
                    width,
                    height: Some(h),
                };
            }
            "-c" => {
                let v = next_arg(&expanded, &mut idx, "-c")?;
                opts.compression = Some(parse_compression_spec(v)?);
            }
            "-b" => {
                let v = next_arg(&expanded, &mut idx, "-b")?;
                opts.bias_spec = Some(v.to_owned());
            }
            "-m" => {
                let v = next_arg(&expanded, &mut idx, "-m")?;
                opts.max_mem_bytes = parse_mib_limit(v, "-m")?;
            }
            other => return Err(format!("tiffcp: invalid option -- '{other}'")),
        }
        idx += 1;
    }

    if positional.len() < 2 {
        return Err(String::from(
            "tiffcp: expected at least one input and an output file",
        ));
    }
    opts.output = PathBuf::from(positional.pop().expect("len >= 2"));
    opts.inputs = positional;
    Ok(opts)
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    let Some(s) = args.get(*idx) else {
        return Err(format!("tiffcp: {flag} requires an argument"));
    };
    Ok(s.as_str())
}

fn parse_pos_u32(text: &str, flag: &str) -> Result<u32, String> {
    let Ok(v) = text.parse::<u32>() else {
        return Err(format!("tiffcp: invalid {flag} value '{text}'"));
    };
    if v == 0 {
        return Err(format!("tiffcp: {flag} value must be positive"));
    }
    Ok(v)
}

struct InputSpec {
    path: PathBuf,
    dirs: Vec<u32>,
    tail_from: Option<u32>,
}

fn parse_input_spec(raw: &str, sep: Option<char>) -> Result<InputSpec, String> {
    let Some(ch) = sep else {
        return Ok(InputSpec {
            path: PathBuf::from(raw),
            dirs: Vec::new(),
            tail_from: None,
        });
    };
    let parts: Vec<&str> = raw.split(ch).collect();
    if parts.len() == 1 {
        return Ok(InputSpec {
            path: PathBuf::from(raw),
            dirs: Vec::new(),
            tail_from: None,
        });
    }
    let path = PathBuf::from(parts[0]);
    let mut dirs = Vec::new();
    let mut tail_from = None;
    for (i, part) in parts[1..].iter().enumerate() {
        if part.is_empty() && i + 2 == parts.len() {
            if let Some(&last) = dirs.last() {
                tail_from = Some(last);
            }
            break;
        }
        let Ok(d) = part.parse::<u32>() else {
            return Err(format!(
                "tiffcp: invalid directory index '{part}' in '{raw}'"
            ));
        };
        dirs.push(d);
    }
    Ok(InputSpec {
        path,
        dirs,
        tail_from,
    })
}

fn load_bias_buffer(
    spec_str: &str,
    sep: Option<char>,
    open_opts: &crate::common::OpenOptions,
    read_mode: &str,
) -> Result<RasterBuffer, String> {
    let spec = parse_input_spec(spec_str, sep)?;
    let mut f = open_tiff_file(&spec.path, read_mode, open_opts.clone())?;
    if let Some(&dir) = spec.dirs.first()
        && !f.set_directory(dir).map_err(tiff_err)?
    {
        return Err(format!("bias directory {dir} out of range"));
    }
    if is_subsampled_ycbcr(&f) {
        return Err("bias image on subsampled YCbCr (Photometric=6) is unsupported".to_owned());
    }
    let mut buf = read_raster_buffer(&mut f)?;
    if buf.planar != PlanarConfig::Contig {
        buf = convert_planar_tracked(&buf, PlanarConfig::Contig, &f.tracker_arc())?;
    }
    Ok(buf)
}

fn subtract_bias(img: &mut RasterBuffer, bias: &RasterBuffer) -> Result<(), String> {
    if img.width != bias.width || img.height != bias.height || img.spp != bias.spp {
        return Err("bias image dimensions or SamplesPerPixel mismatch".to_owned());
    }
    if img.bps != bias.bps || img.bps[0] != 8 {
        return Err("bias subtraction requires 8-bit samples matching bias image".to_owned());
    }
    for (p_idx, plane) in img.planes.iter_mut().enumerate() {
        let bias_plane = &bias.planes[p_idx.min(bias.planes.len() - 1)];
        for (px, &bv) in plane.iter_mut().zip(bias_plane.iter()) {
            *px = px.saturating_sub(bv);
        }
    }
    Ok(())
}

/// Executes `tiffcp` with CLI arguments (excluding `argv[0]`).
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
    match run_cp(&opts, err) {
        Ok(()) => 0,
        Err(msg) => {
            if !msg.is_empty() {
                let _ = writeln!(err, "{msg}");
            }
            1
        }
    }
}

fn cp_err(e: impl std::fmt::Display) -> String {
    format!("tiffcp: {e}")
}

fn run_cp(opts: &CpOptions, err: &mut dyn Write) -> Result<(), String> {
    let open_opts = make_open_options(opts.max_mem_bytes, opts.strip_chop);
    let mut read_mode = String::from(if opts.strip_chop { "rC" } else { "rc" });
    if opts.disable_mmap {
        read_mode.push('m');
    }

    let bias = match opts.bias_spec.as_deref() {
        Some(b) => {
            Some(load_bias_buffer(b, opts.comma_sep, &open_opts, &read_mode).map_err(cp_err)?)
        }
        None => None,
    };

    let append_existing = opts.append && opts.output.exists();
    let write_mode = build_write_mode(
        append_existing,
        opts.bigtiff,
        opts.byte_order,
        opts.disable_mmap,
    );
    let mut dst = if append_existing {
        let mut f = open_tiff_file(&opts.output, &write_mode, open_opts.clone())?;
        f.create_directory().map_err(cp_err)?;
        f
    } else {
        crate::common::create_tiff_file(&opts.output, &write_mode, open_opts.clone())?
    };

    let mut page_idx = if append_existing {
        u16::try_from(dst.number_of_directories().unwrap_or(0)).unwrap_or(0)
    } else {
        0u16
    };

    let mut parsed_inputs = Vec::with_capacity(opts.inputs.len());
    for raw in &opts.inputs {
        parsed_inputs.push(parse_input_spec(raw, opts.comma_sep)?);
    }

    for (in_idx, spec) in parsed_inputs.iter().enumerate() {
        let mut src = open_tiff_file(&spec.path, &read_mode, open_opts.clone())?;
        let total_dirs = src.number_of_directories().map_err(tiff_err)?;

        let target_dirs: Vec<u32> = if in_idx == 0 && opts.dir_offset.is_some() {
            Vec::new()
        } else if !spec.dirs.is_empty() {
            let mut list = spec.dirs.clone();
            if let Some(last) = spec.tail_from {
                if last >= total_dirs {
                    return Err(format!(
                        "tiffcp: directory {last} out of range in {}",
                        spec.path.display()
                    ));
                }
                for d in (last + 1)..total_dirs {
                    list.push(d);
                }
            }
            list
        } else {
            (0..total_dirs).collect()
        };

        if in_idx == 0
            && let Some(off) = opts.dir_offset
        {
            src.set_sub_directory(off)
                .map_err(|e| format!("tiffcp: failed to set directory offset {off}: {e}"))?;
            loop {
                if let Err(e) = copy_one_dir(&mut src, &mut dst, opts, bias.as_ref(), &mut page_idx)
                {
                    let _ = writeln!(err, "tiffcp: {e}");
                    if !opts.ignore_errors {
                        return Err(String::new());
                    }
                }
                if !src.read_directory().map_err(cp_err)? {
                    if !src.last_directory() {
                        let _ = writeln!(err, "tiffcp: failed to read next directory");
                        if !opts.ignore_errors {
                            return Err(String::new());
                        }
                    }
                    break;
                }
            }
            continue;
        }

        for dir in target_dirs {
            if !src.set_directory(dir).map_err(cp_err)? {
                return Err(format!(
                    "tiffcp: directory {dir} out of range in {}",
                    spec.path.display()
                ));
            }
            if let Err(e) = copy_one_dir(&mut src, &mut dst, opts, bias.as_ref(), &mut page_idx) {
                let _ = writeln!(err, "tiffcp: {e}");
                if !opts.ignore_errors {
                    return Err(String::new());
                }
            }
        }
    }

    dst.close().map_err(cp_err)?;
    Ok(())
}

fn copy_one_dir(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    opts: &CpOptions,
    bias: Option<&RasterBuffer>,
    page_idx: &mut u16,
) -> Result<(), String> {
    let w = req_u32_field(src, tag_ids::IMAGEWIDTH, "ImageWidth")?;
    let h = req_u32_field(src, tag_ids::IMAGELENGTH, "ImageLength")?;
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
    let layout = resolve_layout(Some(src), dst, h, opts.layout);

    copy_and_configure_directory(src, dst, w, h, dst_planar, dst_fo, &comp, layout)?;

    if opts.sequence_pages {
        dst.set_field(tag_ids::PAGENUMBER, TagValue::Shorts(vec![*page_idx, 0]))
            .map_err(tiff_err)?;
        *page_idx = page_idx.saturating_add(1);
    }

    if let Some(bias_buf) = bias {
        if is_subsampled_ycbcr(src) {
            return Err(
                "bias subtraction on subsampled YCbCr (Photometric=6) is unsupported".to_owned(),
            );
        }
        let tracker = src.tracker_arc();
        let mut buf = read_raster_buffer(src)?;
        if buf.planar != PlanarConfig::Contig {
            buf = convert_planar_tracked(&buf, PlanarConfig::Contig, &tracker)?;
        }
        subtract_bias(&mut buf, bias_buf)?;
        let out_buf = if buf.planar == dst_planar || buf.spp <= 1 {
            buf
        } else {
            convert_planar_tracked(&buf, dst_planar, &tracker)?
        };
        write_raster_buffer(dst, &out_buf, layout)?;
    } else {
        copy_raster_pixels(src, dst, dst_planar, layout)?;
    }

    let _ = dst.write_directory().map_err(tiff_err)?;
    Ok(())
}
