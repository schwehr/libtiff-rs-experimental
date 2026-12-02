// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `thumbnail`: builds an 8-bit grayscale thumbnail at `IFD 0`
//! (`SubfileType = 1`) followed by the full-resolution source directories (`IFD 1..N`).

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, DEFAULT_CLI_MAX_MEM_BYTES, FillOrder, LayoutSpec, Photometric,
    PlanarConfig, ResolvedLayout, TagValue, TiffFile, alloc_budgeted_bytes_capped,
    alloc_budgeted_cli_vec, checked_mul_msg, checked_raster_bytes, close_tiff_write,
    composite_abgr_to_rgb, compression, compression_from_src, copy_and_configure_directory,
    copy_raster_pixels, create_tiff_write, dispatch_tool, expand_short_flags, get_u16_defaulted,
    get_u32, map_tiff_err, next_arg, open_tiff_read, opt_pos_u32_field, parse_pos_u32,
    prepare_tiff_write, read_directory_as_rgba_tracked, require_codec, resolve_layout, tag_ids,
    write_scanlines,
};

/// Usage text for `thumbnail`.
pub const USAGE: &str = "\
usage: thumbnail [options] input.tif output.tif
where options are:
 -w width      thumbnail width in pixels (default 216)
 -h height     thumbnail height in pixels (default 274)
 -c contrast   linear (default), exp50, exp60, exp70, exp80, exp90, exp
";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContrastCurve {
    Linear,
    Exp50,
    Exp60,
    Exp70,
    Exp80,
    Exp90,
    Exp,
}

impl ContrastCurve {
    fn from_name(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "exp50" => Ok(Self::Exp50),
            "exp60" => Ok(Self::Exp60),
            "exp70" => Ok(Self::Exp70),
            "exp80" => Ok(Self::Exp80),
            "exp90" => Ok(Self::Exp90),
            "exp" => Ok(Self::Exp),
            _ => Err(format!(
                "thumbnail: unknown contrast curve '{name}'\n{USAGE}"
            )),
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn build_lut(self) -> [u8; 256] {
        let mut lut = [0u8; 256];
        let p = match self {
            Self::Linear => {
                for (i, slot) in lut.iter_mut().enumerate() {
                    *slot = i as u8;
                }
                return lut;
            }
            Self::Exp50 => 0.50f64,
            Self::Exp60 => 0.60f64,
            Self::Exp70 => 0.70f64,
            Self::Exp80 => 0.80f64,
            Self::Exp90 => 0.90f64,
            Self::Exp => 1.00f64,
        };
        let k = 1.0 - (-2.7f64 * p).exp();
        for (i, slot) in lut.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let x = (i as f64) / 255.0;
            let y = (1.0 - (-2.7 * p * x).exp()) / k;
            *slot = (y * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        lut
    }
}

/// Internal parsed options for `thumbnail`.
#[doc(hidden)]
pub struct Options {
    /// Target thumbnail width in pixels.
    pub thumb_w: u32,
    /// Target thumbnail height in pixels.
    pub thumb_h: u32,
    contrast: ContrastCurve,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

/// Builds the 256-entry contrast curve lookup table for `opts`.
#[doc(hidden)]
#[must_use]
pub fn make_contrast_lut(opts: &Options) -> [u8; 256] {
    opts.contrast.build_lut()
}

/// Parses `thumbnail` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "", "whc");
    let mut opts = Options {
        thumb_w: 216,
        thumb_h: 274,
        contrast: ContrastCurve::Linear,
        input: PathBuf::new(),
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
            "-w" => {
                let raw = next_arg(&args, &mut idx, "-w", "thumbnail", USAGE)?;
                opts.thumb_w = parse_pos_u32(raw, "-w", "thumbnail", USAGE)?;
            }
            "-h" => {
                let raw = next_arg(&args, &mut idx, "-h", "thumbnail", USAGE)?;
                opts.thumb_h = parse_pos_u32(raw, "-h", "thumbnail", USAGE)?;
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "thumbnail", USAGE)?;
                opts.contrast = ContrastCurve::from_name(raw)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("thumbnail: invalid option -- '{other}'\n{USAGE}"));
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

/// Downsamples an 8-bit grayscale raster into thumbnail dimensions with contrast LUT.
#[doc(hidden)]
#[allow(clippy::cast_possible_truncation)]
pub fn downsample_grayscale(
    src_gray: &[u8],
    sw: usize,
    sh: usize,
    tw: usize,
    th: usize,
    lut: &[u8; 256],
) -> Result<Vec<u8>, String> {
    let out_len = checked_mul_msg(tw, th, "thumbnail dimensions overflow usize")?;
    let mut out = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, out_len)?;
    for ty in 0..th {
        let sy0 = (ty * sh) / th;
        let sy1 = (((ty + 1) * sh) / th).max(sy0 + 1).min(sh);
        for tx in 0..tw {
            let sx0 = (tx * sw) / tw;
            let sx1 = (((tx + 1) * sw) / tw).max(sx0 + 1).min(sw);
            let mut sum = 0u64;
            let mut count = 0u64;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    sum += u64::from(src_gray[sy * sw + sx]);
                    count += 1;
                }
            }
            out[ty * tw + tx] = lut[usize::from((sum / count.max(1)) as u8)];
        }
    }
    Ok(out)
}

/// Builds a thumbnail grayscale raster from `src`.
#[doc(hidden)]
pub fn build_thumbnail_bitmap(
    src: &mut TiffFile<BoxedIo>,
    opts: &Options,
    lut: &[u8; 256],
) -> Result<Vec<u8>, String> {
    let tw = opts.thumb_w as usize;
    let th = opts.thumb_h as usize;
    let out_len = checked_mul_msg(tw, th, "thumbnail dimensions overflow usize")?;
    let _ = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, out_len)?;

    let tracker = src.tracker_arc();
    let (sw_u32, sh_u32, rgba_abgr) = read_directory_as_rgba_tracked(src)?;
    let sw = sw_u32 as usize;
    let sh = sh_u32 as usize;
    let npixels = checked_raster_bytes(sw_u32, sh_u32, 1, "source dimensions overflow usize")?;
    let mut gray = alloc_budgeted_cli_vec(&tracker, npixels)?;
    for (dst_px, &px) in gray.iter_mut().zip(rgba_abgr.iter()) {
        let [r, g, b] = composite_abgr_to_rgb(px, Some(255));
        #[allow(clippy::cast_possible_truncation)]
        let lum = ((u32::from(r) * 77 + u32::from(g) * 151 + u32::from(b) * 28) >> 8) as u8;
        *dst_px = lum;
    }
    drop(rgba_abgr);
    downsample_grayscale(&gray, sw, sh, tw, th, lut)
}

/// Writes the thumbnail directory image to `dst`.
#[doc(hidden)]
pub fn write_thumbnail_ifd(
    dst: &mut TiffFile<BoxedIo>,
    thumb: &[u8],
    opts: &Options,
) -> Result<(), String> {
    prepare_tiff_write(
        None,
        dst,
        &[
            (tag_ids::SUBFILETYPE, TagValue::Longs(vec![1])),
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![opts.thumb_w])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![opts.thumb_h])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1])),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
        ],
        CompressionSpec::simple(compression::NONE),
        None,
        &[],
    )?;
    let _ = dst.set_field(
        tag_ids::SOFTWARE,
        TagValue::Ascii(String::from("thumbnail")),
    );
    write_scanlines(dst, thumb, opts.thumb_w as usize, opts.thumb_h)
}

/// Copies a full TIFF directory and raster payload from `src` to `dst`.
#[doc(hidden)]
pub fn copy_full_directory(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
) -> Result<(), String> {
    let comp_id = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    require_codec(src, comp_id, "")?;
    let Some(width) = get_u32(src, tag_ids::IMAGEWIDTH).filter(|&w| w > 0) else {
        return Err(String::from("missing or zero ImageWidth tag"));
    };
    let Some(height) = get_u32(src, tag_ids::IMAGELENGTH).filter(|&h| h > 0) else {
        return Err(String::from("missing or zero ImageLength tag"));
    };
    let planar = match get_u16_defaulted(src, tag_ids::PLANARCONFIG).unwrap_or(1) {
        2 => PlanarConfig::Separate,
        _ => PlanarConfig::Contig,
    };
    let fill_order = match get_u16_defaulted(src, tag_ids::FILLORDER).unwrap_or(1) {
        2 => FillOrder::Lsb2Msb,
        _ => FillOrder::Msb2Lsb,
    };
    let comp_spec = compression_from_src(src);
    let mut layout = resolve_layout(Some(src), dst, height, LayoutSpec::Preserve);

    let in_photo = get_u16_defaulted(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
    if in_photo == Photometric::YCbCr as u16
        && let ResolvedLayout::Stripped { rows_per_strip } = layout
    {
        let v_sub = match src.get_field(tag_ids::YCBCRSUBSAMPLING).as_deref() {
            Some(TagValue::Shorts(v)) if v.len() >= 2 && v[1] > 0 => u32::from(v[1]),
            _ => 2,
        };
        let aligned_rps = opt_pos_u32_field(src, tag_ids::ROWSPERSTRIP)
            .unwrap_or(rows_per_strip.div_ceil(v_sub).max(1).saturating_mul(v_sub));
        layout = ResolvedLayout::Stripped {
            rows_per_strip: aligned_rps.max(v_sub),
        };
    }

    copy_and_configure_directory(
        src, dst, width, height, planar, fill_order, &comp_spec, layout,
    )?;
    if let Some(g4_opts) = src.get_field(tag_ids::GROUP4OPTIONS) {
        let _ = dst.set_field(tag_ids::GROUP4OPTIONS, g4_opts.into_owned());
    }

    if in_photo == Photometric::YCbCr as u16 && !src.is_tiled() {
        let src_rps = get_u32(src, tag_ids::ROWSPERSTRIP).unwrap_or(height);
        let dst_rps = get_u32(dst, tag_ids::ROWSPERSTRIP).unwrap_or(height);
        if src_rps == dst_rps {
            let num_strips = map_tiff_err("failed counting strips", src.number_of_strips())?;
            let max_strip = map_tiff_err("failed computing strip size", src.strip_size())?;
            let mut buf = alloc_budgeted_cli_vec(&src.tracker_arc(), max_strip)?;
            for s in 0..num_strips {
                let n = map_tiff_err(
                    "failed reading YCbCr strip",
                    src.read_encoded_strip(s, &mut buf),
                )?;
                let _ = map_tiff_err(
                    "failed writing YCbCr strip",
                    dst.write_encoded_strip(s, &buf[..n]),
                )?;
            }
            return Ok(());
        }
    }

    copy_raster_pixels(src, dst, planar, layout)
}

/// Runs `thumbnail` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("thumbnail", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, None)?;
    let lut = opts.contrast.build_lut();
    let thumb = build_thumbnail_bitmap(&mut src, &opts, &lut)?;

    let mut dst = create_tiff_write(&opts.output, false)?;
    // IFD 0: 8-bit grayscale thumbnail (SubfileType = 1).
    write_thumbnail_ifd(&mut dst, &thumb, &opts)?;
    drop(thumb);

    // IFD 1..N: original directories in main IFD chain.
    loop {
        map_tiff_err(
            "thumbnail: failed to write directory",
            dst.write_directory(),
        )?;
        copy_full_directory(&mut src, &mut dst)?;
        if !map_tiff_err("thumbnail: failed reading directory", src.read_directory())? {
            break;
        }
    }
    close_tiff_write(dst, "thumbnail")
}
