// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `pal2rgb`: converts a palette-color TIFF image to full-color RGB.

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, Photometric, PlanarConfig, TagValue, TiffFile, TrackedVec,
    alloc_budgeted_cli_vec, checked_mul_msg, close_tiff_write, compression, create_tiff_write,
    dispatch_tool, expand_short_flags, get_u16_defaulted, get_u32, map_tiff_err, next_arg,
    open_tiff_read, parse_compression_spec_allowed, parse_pos_u32, prepare_tiff_write,
    read_raw_contig_or_separate_scanlines_tracked, require_codec, tag_ids,
};

/// Usage text for `pal2rgb`.
pub const USAGE: &str = "\
usage: pal2rgb [options] input.tif output.tif
where options are:
 -p contig	pack samples contiguously (e.g. RGBRGB...)
 -p separate	store samples separately (e.g. RRR...GGG...BBB...)
 -r #		make each strip have no more than # rows
 -C 8		assume 8-bit colormap values (instead of 16-bit)
 -C 16		assume 16-bit colormap values

 -c lzw[:opts]	compress output with Lempel-Ziv & Welch encoding
 -c zip[:opts]	compress output with deflate encoding
 -c packbits	compress output with packbits encoding
 -c none	use no compression algorithm on output
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
];

/// Internal parsed options for `pal2rgb`.
#[doc(hidden)]
pub struct Options {
    planar: PlanarConfig,
    rows_per_strip: Option<u32>,
    cmap_bits: Option<u16>,
    compression: Option<CompressionSpec>,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

/// Parses `pal2rgb` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "h", "prCc");
    let mut opts = Options {
        planar: PlanarConfig::Contig,
        rows_per_strip: None,
        cmap_bits: None,
        compression: None,
        input: PathBuf::new(),
        output: PathBuf::new(),
        help: false,
    };
    let mut pos = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-p" => {
                let raw = next_arg(&args, &mut idx, "-p", "pal2rgb", USAGE)?;
                opts.planar = match raw.to_ascii_lowercase().as_str() {
                    "contig" => PlanarConfig::Contig,
                    "separate" => PlanarConfig::Separate,
                    _ => return Err(format!("pal2rgb: unknown planar config '{raw}'\n{USAGE}")),
                };
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "pal2rgb", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "pal2rgb", USAGE)?);
            }
            "-C" => {
                let raw = next_arg(&args, &mut idx, "-C", "pal2rgb", USAGE)?;
                opts.cmap_bits = Some(match raw {
                    "8" => 8,
                    "16" => 16,
                    _ => {
                        return Err(format!(
                            "pal2rgb: -C requires 8 or 16, got '{raw}'\n{USAGE}"
                        ));
                    }
                });
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "pal2rgb", USAGE)?;
                opts.compression = Some(parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("pal2rgb: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if pos.len() != 2 {
        return Err(USAGE.to_owned());
    }
    opts.input = pos.remove(0);
    opts.output = pos.remove(0);
    Ok(opts)
}

fn expand_row_contig(
    row: &[u8],
    img_w: usize,
    spp: usize,
    bps: u16,
    lut: &[[u8; 3]],
    out_rgb: &mut [u8],
) {
    if bps == 8 {
        if spp == 1 {
            for (dst, &idx) in out_rgb.chunks_exact_mut(3).zip(&row[..img_w]) {
                dst.copy_from_slice(&lut[usize::from(idx)]);
            }
        } else {
            for (dst, px) in out_rgb.chunks_exact_mut(3).zip(row.chunks_exact(spp)) {
                dst.copy_from_slice(&lut[usize::from(px[0])]);
            }
        }
    } else {
        let ppb = 8 / usize::from(bps);
        let mask = (1u8 << bps) - 1;
        let bps_usize = usize::from(bps);
        for (x, dst) in out_rgb.chunks_exact_mut(3).enumerate() {
            let sample_idx = x * spp;
            let byte = row[sample_idx / ppb];
            let slot = ppb - 1 - (sample_idx % ppb);
            let val = (byte >> (slot * bps_usize)) & mask;
            dst.copy_from_slice(&lut[usize::from(val)]);
        }
    }
}

fn expand_row_plane(
    row: &[u8],
    img_w: usize,
    spp: usize,
    bps: u16,
    lut: &[[u8; 3]],
    plane: usize,
    out_plane: &mut [u8],
) {
    if bps == 8 {
        if spp == 1 {
            for (dst, &idx) in out_plane.iter_mut().zip(&row[..img_w]) {
                *dst = lut[usize::from(idx)][plane];
            }
        } else {
            for (dst, px) in out_plane.iter_mut().zip(row.chunks_exact(spp)) {
                *dst = lut[usize::from(px[0])][plane];
            }
        }
    } else {
        let ppb = 8 / usize::from(bps);
        let mask = (1u8 << bps) - 1;
        let bps_usize = usize::from(bps);
        for (x, dst) in out_plane.iter_mut().enumerate() {
            let sample_idx = x * spp;
            let byte = row[sample_idx / ppb];
            let slot = ppb - 1 - (sample_idx % ppb);
            let val = (byte >> (slot * bps_usize)) & mask;
            *dst = lut[usize::from(val)][plane];
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn cmap_sample_to_u8(v: u16, is_16bit: bool) -> u8 {
    if is_16bit {
        ((u32::from(v) * 255) / 65_535) as u8
    } else {
        v as u8
    }
}

/// Runs `pal2rgb` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("pal2rgb", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, None)?;
    convert_pal2rgb(&mut src, &opts)
}

/// Validates and converts a palette-color TIFF directory using `opts`.
#[doc(hidden)]
pub fn convert_pal2rgb(src: &mut TiffFile<BoxedIo>, opts: &Options) -> Result<(), String> {
    let photo = get_u16_defaulted(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let in_comp = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(1);
    if photo != Photometric::Palette as u16 {
        return Err(String::from(
            "pal2rgb: input image must have Palette photometric",
        ));
    }
    require_codec(src, in_comp, "pal2rgb")?;

    let Some(width) = get_u32(src, tag_ids::IMAGEWIDTH).filter(|&w| w > 0) else {
        return Err(String::from("pal2rgb: missing or zero ImageWidth tag"));
    };
    let Some(height) = get_u32(src, tag_ids::IMAGELENGTH).filter(|&h| h > 0) else {
        return Err(String::from("pal2rgb: missing or zero ImageLength tag"));
    };
    let spp = get_u16_defaulted(src, tag_ids::SAMPLESPERPIXEL)
        .unwrap_or(1)
        .max(1);
    let bps = get_u16_defaulted(src, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    if !matches!(bps, 1 | 2 | 4 | 8) {
        return Err(format!("pal2rgb: unsupported palette BitsPerSample {bps}"));
    }
    let src_planar = get_u16_defaulted(src, tag_ids::PLANARCONFIG).unwrap_or(1);

    let Some(cmap_val) = src.get_field(tag_ids::COLORMAP) else {
        return Err(String::from("pal2rgb: missing ColorMap tag"));
    };
    let TagValue::Shorts(cmap_entries) = cmap_val.as_ref() else {
        return Err(String::from("pal2rgb: invalid ColorMap tag type"));
    };

    let n_colors = 1usize << bps;
    if cmap_entries.len() != n_colors * 3 {
        return Err(format!(
            "pal2rgb: ColorMap has {} entries, expected {}",
            cmap_entries.len(),
            n_colors * 3
        ));
    }

    let is_16bit = match opts.cmap_bits {
        Some(8) => false,
        Some(_) => true,
        None => !cmap_entries.iter().all(|&v| v < 256),
    };

    let mut lut = vec![[0u8; 3]; n_colors];
    for (i, slot) in lut.iter_mut().enumerate() {
        slot[0] = cmap_sample_to_u8(cmap_entries[i], is_16bit);
        slot[1] = cmap_sample_to_u8(cmap_entries[n_colors + i], is_16bit);
        slot[2] = cmap_sample_to_u8(cmap_entries[2 * n_colors + i], is_16bit);
    }

    let img_w = width as usize;
    let spp_u = usize::from(spp);
    let src_row_bits = checked_mul_msg(img_w, spp_u, "pal2rgb: row size overflows usize")?;
    let src_row_bytes = checked_mul_msg(
        src_row_bits,
        usize::from(bps),
        "pal2rgb: row size overflows usize",
    )?
    .div_ceil(8);

    let stream_direct = !src.is_tiled() && src_planar == 1;
    let fallback_raw = if stream_direct {
        None
    } else {
        Some(read_raw_contig_or_separate_scanlines_tracked(src)?.5)
    };

    let mut dst = create_tiff_write(&opts.output, false)?;
    convert_pal2rgb_to_dst(
        src,
        &mut dst,
        width,
        height,
        bps,
        spp_u,
        img_w,
        src_row_bytes,
        in_comp,
        stream_direct,
        fallback_raw.as_deref(),
        &lut,
        opts,
    )?;
    close_tiff_write(dst, "pal2rgb")
}

/// Writes palette-expanded RGB pixels from `src` to `dst`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn convert_pal2rgb_to_dst(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    bps: u16,
    spp_u: usize,
    img_w: usize,
    src_row_bytes: usize,
    in_comp: u16,
    stream_direct: bool,
    fallback_raw: Option<&[u8]>,
    lut: &[[u8; 3]],
    opts: &Options,
) -> Result<(), String> {
    let comp_spec = opts.compression.unwrap_or(CompressionSpec::simple(in_comp));
    prepare_tiff_write(
        Some(src),
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![opts.planar as u16]),
            ),
        ],
        comp_spec,
        opts.rows_per_strip,
        &[
            tag_ids::XRESOLUTION,
            tag_ids::YRESOLUTION,
            tag_ids::RESOLUTIONUNIT,
            tag_ids::ORIENTATION,
        ],
    )?;

    let tracker = src.tracker_arc();
    let mut src_row_buf = if stream_direct {
        alloc_budgeted_cli_vec(&tracker, src_row_bytes)?
    } else {
        TrackedVec::new_untracked(Vec::new())
    };

    match opts.planar {
        PlanarConfig::Contig => {
            let out_row_bytes = checked_mul_msg(img_w, 3, "pal2rgb: output row overflows usize")?;
            let mut out_row = alloc_budgeted_cli_vec(&tracker, out_row_bytes)?;
            if let Some(raw) = fallback_raw {
                for (row_idx, src_row) in raw
                    .chunks_exact(src_row_bytes)
                    .take(height as usize)
                    .enumerate()
                {
                    expand_row_contig(src_row, img_w, spp_u, bps, lut, &mut out_row);
                    let row = u32::try_from(row_idx).unwrap_or(0);
                    map_tiff_err(
                        "failed writing scanline",
                        dst.write_scanline(&out_row, row, 0),
                    )?;
                }
            } else {
                for row in 0..height {
                    let _ = map_tiff_err(
                        "failed reading scanline",
                        src.read_scanline(&mut src_row_buf, row, 0),
                    )?;
                    expand_row_contig(&src_row_buf, img_w, spp_u, bps, lut, &mut out_row);
                    map_tiff_err(
                        "failed writing scanline",
                        dst.write_scanline(&out_row, row, 0),
                    )?;
                }
            }
        }
        PlanarConfig::Separate => {
            let mut out_row = alloc_budgeted_cli_vec(&tracker, img_w)?;
            for plane in 0..3usize {
                let sample = u16::try_from(plane).unwrap_or(0);
                if let Some(raw) = fallback_raw {
                    for (row_idx, src_row) in raw
                        .chunks_exact(src_row_bytes)
                        .take(height as usize)
                        .enumerate()
                    {
                        expand_row_plane(src_row, img_w, spp_u, bps, lut, plane, &mut out_row);
                        let row = u32::try_from(row_idx).unwrap_or(0);
                        map_tiff_err(
                            "failed writing plane scanline",
                            dst.write_scanline(&out_row, row, sample),
                        )?;
                    }
                } else {
                    for row in 0..height {
                        let _ = map_tiff_err(
                            "failed reading scanline",
                            src.read_scanline(&mut src_row_buf, row, 0),
                        )?;
                        expand_row_plane(&src_row_buf, img_w, spp_u, bps, lut, plane, &mut out_row);
                        map_tiff_err(
                            "failed writing plane scanline",
                            dst.write_scanline(&out_row, row, sample),
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}
