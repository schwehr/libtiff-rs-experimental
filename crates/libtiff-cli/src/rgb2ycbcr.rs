// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `rgb2ycbcr`: converts RGB, grayscale, or bi-level TIFF images
//! into subsampled `YCbCr` TIFF images using ITU-R BT.601 / JPEG coefficients.

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, Photometric, PlanarConfig, Rational, TagValue, TiffFile,
    alloc_budgeted_cli_vec, apply_compression, checked_mul_msg, checked_raster_bytes,
    checked_u32_mul_msg, close_tiff_write, composite_abgr_to_rgb, compression, copy_tags,
    create_tiff_write, dispatch_tool, expand_short_flags, map_tiff_err, next_arg, open_tiff_read,
    parse_compression_spec_allowed, parse_pos_u32, read_directory_as_rgba_tracked,
    resolve_rows_per_strip, set_tag, set_tags, tag_ids,
};

/// Usage text for `rgb2ycbcr`.
pub const USAGE: &str = "\
usage: rgb2ycbcr [options] src1.tif src2.tif ... dst.tif
where options are:
 -c compress    none, packbits (default), jpeg, zip, lzw
 -h size        horizontal chroma sampling factor: 1, 2 (default), or 4
 -v size        vertical chroma sampling factor: 1, 2 (default), or 4
 -r striprows   rows per strip
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::JPEG,
];

/// Internal parsed options for `rgb2ycbcr`.
#[doc(hidden)]
pub struct Options {
    /// Output compression configuration.
    pub compression: CompressionSpec,
    horiz_sub: u16,
    vert_sub: u16,
    rows_per_strip: Option<u32>,
    inputs: Vec<PathBuf>,
    output: PathBuf,
    help: bool,
}

fn parse_subsampling(val: &str, flag: &str) -> Result<u16, String> {
    let v = parse_pos_u32(val, flag, "rgb2ycbcr", USAGE)?;
    match v {
        1 | 2 | 4 => Ok(u16::try_from(v).unwrap_or(2)),
        _ => Err(format!(
            "rgb2ycbcr: {flag} sampling must be 1, 2, or 4, got {v}\n{USAGE}"
        )),
    }
}

/// Parses `rgb2ycbcr` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "", "chvr");
    let mut opts = Options {
        compression: CompressionSpec::simple(compression::PACKBITS),
        horiz_sub: 2,
        vert_sub: 2,
        rows_per_strip: None,
        inputs: Vec::new(),
        output: PathBuf::new(),
        help: false,
    };
    let mut pos = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "rgb2ycbcr", USAGE)?;
                opts.compression = parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?;
            }
            "-h" => {
                let raw = next_arg(&args, &mut idx, "-h", "rgb2ycbcr", USAGE)?;
                opts.horiz_sub = parse_subsampling(raw, "-h")?;
            }
            "-v" => {
                let raw = next_arg(&args, &mut idx, "-v", "rgb2ycbcr", USAGE)?;
                opts.vert_sub = parse_subsampling(raw, "-v")?;
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "rgb2ycbcr", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "rgb2ycbcr", USAGE)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("rgb2ycbcr: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if pos.len() < 2 {
        return Err(USAGE.to_owned());
    }
    opts.output = pos.pop().expect("len >= 2");
    opts.inputs = pos;
    Ok(opts)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rgb_to_ycbcr(rgb: [u8; 3]) -> [u8; 3] {
    let r = f64::from(rgb[0]);
    let g = f64::from(rgb[1]);
    let b = f64::from(rgb[2]);
    let y = (0.299 * r + 0.587 * g + 0.114 * b)
        .round()
        .clamp(0.0, 255.0) as u8;
    let cb = (128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b)
        .round()
        .clamp(0.0, 255.0) as u8;
    let cr = (128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b)
        .round()
        .clamp(0.0, 255.0) as u8;
    [y, cb, cr]
}

/// Converts a single RGB TIFF directory to YCbCr and writes to `dst`.
#[doc(hidden)]
pub fn convert_directory(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    opts: &Options,
) -> Result<(), String> {
    let tracker = src.tracker_arc();
    let (width, height, abgr) = read_directory_as_rgba_tracked(src)?;
    let w = width as usize;
    let h = height as usize;

    let ycbcr_bytes = checked_raster_bytes(
        width,
        height,
        3,
        "rgb2ycbcr: YCbCr buffer size overflows usize",
    )?;
    let mut ycbcr = alloc_budgeted_cli_vec(&tracker, ycbcr_bytes)?;
    for (dst_px, &px) in ycbcr.chunks_exact_mut(3).zip(abgr.iter()) {
        let rgb = composite_abgr_to_rgb(px, Some(255));
        dst_px.copy_from_slice(&rgb_to_ycbcr(rgb));
    }
    drop(abgr);

    let sh = usize::from(opts.horiz_sub);
    let sv = usize::from(opts.vert_sub);

    let luma_coeffs = vec![
        Rational::new(299, 1000),
        Rational::new(587, 1000),
        Rational::new(114, 1000),
    ];
    let ref_bw = vec![
        Rational::new(0, 1),
        Rational::new(255, 1),
        Rational::new(128, 1),
        Rational::new(255, 1),
        Rational::new(128, 1),
        Rational::new(255, 1),
    ];
    set_tags(
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3])),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
            (
                tag_ids::YCBCRSUBSAMPLING,
                TagValue::Shorts(vec![opts.horiz_sub, opts.vert_sub]),
            ),
            (tag_ids::YCBCRPOSITIONING, TagValue::Shorts(vec![1])),
            (tag_ids::YCBCRCOEFFICIENTS, TagValue::Rationals(luma_coeffs)),
            (tag_ids::REFERENCEBLACKWHITE, TagValue::Rationals(ref_bw)),
            (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
        ],
    )?;
    apply_compression(dst, opts.compression)?;

    let raw_rps = resolve_rows_per_strip(dst, opts.rows_per_strip)?.clamp(1, height);
    let sv_u32 = u32::from(opts.vert_sub);
    let rps = checked_u32_mul_msg(
        raw_rps.div_ceil(sv_u32).max(1),
        sv_u32,
        "rgb2ycbcr: rows per strip overflows u32",
    )?;
    set_tag(dst, tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))?;
    copy_tags(
        src,
        dst,
        &[
            tag_ids::XRESOLUTION,
            tag_ids::YRESOLUTION,
            tag_ids::RESOLUTIONUNIT,
        ],
    );

    let mb_cols = w.div_ceil(sh);
    let mb_size = sh * sv + 2;
    let nstrips = height.div_ceil(rps);

    for strip in 0..nstrips {
        let y0 = (strip * rps) as usize;
        let nrows = (h - y0).min(rps as usize);
        let mb_rows = nrows.div_ceil(sv);
        let strip_cells = checked_mul_msg(
            mb_cols,
            mb_rows,
            "rgb2ycbcr: strip buffer size overflows usize",
        )?;
        let strip_len = checked_mul_msg(
            strip_cells,
            mb_size,
            "rgb2ycbcr: strip buffer size overflows usize",
        )?;
        let mut strip_buf = alloc_budgeted_cli_vec(&tracker, strip_len)?;
        let mut cur = 0usize;

        for mby in 0..mb_rows {
            for mbx in 0..mb_cols {
                let mut cb_sum = 0u32;
                let mut cr_sum = 0u32;
                let count = u32::try_from(sh * sv).unwrap_or(1);
                for dy in 0..sv {
                    let sy = (y0 + mby * sv + dy).min(h - 1);
                    for dx in 0..sh {
                        let sx = (mbx * sh + dx).min(w - 1);
                        let off = (sy * w + sx) * 3;
                        strip_buf[cur] = ycbcr[off];
                        cur += 1;
                        cb_sum += u32::from(ycbcr[off + 1]);
                        cr_sum += u32::from(ycbcr[off + 2]);
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    strip_buf[cur] = (cb_sum / count) as u8;
                    strip_buf[cur + 1] = (cr_sum / count) as u8;
                    cur += 2;
                }
            }
        }
        map_tiff_err(
            "failed to write YCbCr strip",
            dst.write_encoded_strip(strip, &strip_buf),
        )?;
    }
    Ok(())
}

/// Runs `rgb2ycbcr` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("rgb2ycbcr", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut first_src = open_tiff_read(&opts.inputs[0], None)?;
    let mut dst = create_tiff_write(&opts.output, false)?;
    let mut wrote_any = false;
    for (idx, path) in opts.inputs.iter().enumerate() {
        let mut opened;
        let src = if idx == 0 {
            &mut first_src
        } else {
            opened = open_tiff_read(path, None)?;
            &mut opened
        };
        loop {
            if wrote_any {
                map_tiff_err(
                    "rgb2ycbcr: failed to write directory",
                    dst.write_directory(),
                )?;
            }
            convert_directory(src, &mut dst, &opts)?;
            wrote_any = true;
            if !map_tiff_err("rgb2ycbcr: failed reading directory", src.read_directory())? {
                break;
            }
        }
    }
    close_tiff_write(dst, "rgb2ycbcr")
}
