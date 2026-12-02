// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiffdither`: converts 8-bit grayscale TIFF images into
//! 1-bit bi-level TIFFs using Floyd-Steinberg error diffusion.

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, FillOrder, Photometric, PlanarConfig, TagValue, TiffFile,
    alloc_budgeted_cli_vec, alloc_tracked_vec, checked_mul_msg, close_tiff_write, compression,
    create_tiff_write, dispatch_tool, expand_short_flags, get_u16_defaulted, next_arg,
    open_tiff_read, parse_compression_spec_allowed, parse_i32_arg, parse_pos_u32,
    prepare_tiff_write, read_raw_contig_or_separate_scanlines_tracked, tag_ids, write_scanlines,
};

/// Usage text for `tiffdither`.
pub const USAGE: &str = "\
usage: tiffdither [options] input.tif output.tif
where options are:
 -r #      make each strip have no more than # rows
 -t #      set the threshold value for dithering (default 128)
 -f lsb2msb    force lsb-to-msb FillOrder for output
 -f msb2lsb    force msb-to-lsb FillOrder for output

 -c lzw[:opts] compress output with Lempel-Ziv & Welch encoding
 -c zip[:opts] compress output with deflate encoding
 -c packbits   compress output with packbits encoding
 -c g3[:opts]  compress output with CCITT Group 3 encoding
 -c g4         compress output with CCITT Group 4 encoding
 -c none       use no compression algorithm on output
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::CCITT_FAX3,
    compression::CCITT_FAX4,
];

struct Options {
    compression: Option<CompressionSpec>,
    fill_order: Option<FillOrder>,
    rows_per_strip: Option<u32>,
    threshold: i32,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "h", "cfrt");
    let mut opts = Options {
        compression: None,
        fill_order: None,
        rows_per_strip: None,
        threshold: 128,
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
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "tiffdither", USAGE)?;
                opts.compression = Some(parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?);
            }
            "-f" => {
                let raw = next_arg(&args, &mut idx, "-f", "tiffdither", USAGE)?;
                opts.fill_order = Some(match raw.to_ascii_lowercase().as_str() {
                    "lsb2msb" => FillOrder::Lsb2Msb,
                    "msb2lsb" => FillOrder::Msb2Lsb,
                    _ => return Err(format!("tiffdither: unknown FillOrder '{raw}'\n{USAGE}")),
                });
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "tiffdither", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "tiffdither", USAGE)?);
            }
            "-t" => {
                let raw = next_arg(&args, &mut idx, "-t", "tiffdither", USAGE)?;
                let t = parse_i32_arg(raw, "-t", "tiffdither", USAGE)?;
                if !(0..=255).contains(&t) {
                    return Err(format!(
                        "tiffdither: threshold {t} out of range 0..=255\n{USAGE}"
                    ));
                }
                opts.threshold = t;
            }
            other if other.starts_with('-') => {
                return Err(format!("tiffdither: invalid option -- '{other}'\n{USAGE}"));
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

/// Runs `tiffdither` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiffdither", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, None)?;
    let photo = get_u16_defaulted(&src, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let in_comp = get_u16_defaulted(&src, tag_ids::COMPRESSION).unwrap_or(1);
    let in_fo = FillOrder::from_u16(get_u16_defaulted(&src, tag_ids::FILLORDER).unwrap_or(1))
        .unwrap_or(FillOrder::Msb2Lsb);

    let (width, height, spp, bps, _, raw) =
        read_raw_contig_or_separate_scanlines_tracked(&mut src)?;
    if spp != 1 || bps != 8 {
        return Err(format!(
            "tiffdither: input must be 1-sample 8-bit grayscale (got spp={spp}, bps={bps})"
        ));
    }
    if photo != Photometric::MinIsBlack as u16 && photo != Photometric::MinIsWhite as u16 {
        return Err(String::from(
            "tiffdither: input must be grayscale (MinIsBlack or MinIsWhite)",
        ));
    }

    let tracker = src.tracker_arc();
    let w = width as usize;
    let h = height as usize;
    let invert = photo == Photometric::MinIsWhite as u16;
    let mut cur_row = alloc_tracked_vec(Some(&tracker), w, 0i32)?;
    let mut next_row = alloc_tracked_vec(Some(&tracker), w, 0i32)?;
    let row_bytes = w.div_ceil(8);
    let packed_len = checked_mul_msg(
        h,
        row_bytes,
        "tiffdither: packed output size overflows usize",
    )?;
    let mut packed = alloc_budgeted_cli_vec(&tracker, packed_len)?;

    for y in 0..h {
        let row_src = &raw[y * w..(y + 1) * w];
        for ((dst, &b), &err) in cur_row.iter_mut().zip(row_src.iter()).zip(next_row.iter()) {
            let sample = if invert {
                255 - i32::from(b)
            } else {
                i32::from(b)
            };
            *dst = sample + err;
        }
        next_row.fill(0);

        let dst_row = &mut packed[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..w {
            let val = cur_row[x];
            let err_val = if val > opts.threshold {
                dst_row[x >> 3] |= 0x80u8 >> (x & 7);
                val - 255
            } else {
                val
            };
            if x + 1 < w {
                cur_row[x + 1] += (err_val * 7) / 16;
                next_row[x + 1] += err_val / 16;
            }
            if x > 0 {
                next_row[x - 1] += (err_val * 3) / 16;
            }
            next_row[x] += (err_val * 5) / 16;
        }
    }

    let mut dst = create_tiff_write(&opts.output, false)?;
    let comp_spec = opts.compression.unwrap_or(CompressionSpec::simple(in_comp));
    let out_fo = opts.fill_order.unwrap_or(in_fo);
    write_dithered(
        &src, &mut dst, width, height, row_bytes, out_fo, comp_spec, &packed, &opts,
    )?;
    close_tiff_write(dst, "tiffdither")
}

#[allow(clippy::too_many_arguments)]
fn write_dithered(
    src: &TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    row_bytes: usize,
    out_fo: FillOrder,
    comp_spec: CompressionSpec,
    packed: &[u8],
    opts: &Options,
) -> Result<(), String> {
    prepare_tiff_write(
        Some(src),
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
            (tag_ids::FILLORDER, TagValue::Shorts(vec![out_fo as u16])),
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
    let _ = dst.set_field(
        tag_ids::IMAGEDESCRIPTION,
        TagValue::Ascii(format!("Dithered B&W version of {}", opts.input.display())),
    );
    write_scanlines(dst, packed, row_bytes, height)
}
