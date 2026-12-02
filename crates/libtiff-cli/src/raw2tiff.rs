// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `raw2tiff`: creates a TIFF file from raw binary pixel data
//! with optional header skip, sample data types, byte swapping, band/pixel interleaving,
//! and statistical image width estimation.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, ByteOrder, CompressionSpec, DEFAULT_CLI_MAX_MEM_BYTES, FillOrder, Photometric,
    PlanarConfig, SampleFormat, TagValue, TiffFile, alloc_budgeted_bytes_capped, checked_mul_msg,
    close_tiff_write, compression, create_tiff_write, dispatch_tool, expand_short_flags, next_arg,
    parse_compression_spec_allowed, parse_pos_u32, parse_u64_arg, prepare_tiff_write, tag_ids,
    write_scanlines,
};

/// Usage text for `raw2tiff`.
pub const USAGE: &str = "\
usage: raw2tiff [options] input.raw output.tif
where options are:
 -L		input data has LSB2MSB bit order (default)
 -M		input data has MSB2LSB bit order
 -r #		make each strip have no more than # rows
 -H #		size of input image file header in bytes (0 by default)
 -w #		width of input image in pixels
 -l #		length of input image in lines
 -b #		number of bands in input image (1 by default)
 -d data_type	byte|short|long|sbyte|sshort|slong|float|double
 -p photo	miniswhite|minisblack|rgb|cmyk|ycbcr|cielab|icclab|itulab
 -s		swap bytes fetched from input file
 -i config	pixel|band
 -c lzw[:opts]|zip[:opts]|jpeg[:opts]|packbits|none
 -o out.tif	write output to out.tif
 -h		this help message
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::JPEG,
];

#[derive(Clone, Copy)]
enum RawDataType {
    Byte,
    Short,
    Long,
    SByte,
    SShort,
    SLong,
    Float,
    Double,
}

impl RawDataType {
    const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Byte | Self::SByte => 8,
            Self::Short | Self::SShort => 16,
            Self::Long | Self::SLong | Self::Float => 32,
            Self::Double => 64,
        }
    }

    const fn sample_format(self) -> SampleFormat {
        match self {
            Self::Byte | Self::Short | Self::Long => SampleFormat::Uint,
            Self::SByte | Self::SShort | Self::SLong => SampleFormat::Int,
            Self::Float | Self::Double => SampleFormat::IeeeFp,
        }
    }

    const fn byte_width(self) -> usize {
        (self.bits_per_sample() / 8) as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Interleave {
    Pixel,
    Band,
}

struct Options {
    fill_order: FillOrder,
    rows_per_strip: Option<u32>,
    header_bytes: usize,
    width: Option<u32>,
    length: Option<u32>,
    bands: u16,
    data_type: RawDataType,
    photometric: Photometric,
    swap_bytes: bool,
    interleave: Interleave,
    compression: CompressionSpec,
    out_flag: Option<PathBuf>,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let expanded = expand_short_flags(args, "LMsh", "rHwlbdpico");
    let args = expanded.as_slice();
    let mut opts = Options {
        fill_order: FillOrder::Lsb2Msb,
        rows_per_strip: None,
        header_bytes: 0,
        width: None,
        length: None,
        bands: 1,
        data_type: RawDataType::Byte,
        photometric: Photometric::MinIsBlack,
        swap_bytes: false,
        interleave: Interleave::Pixel,
        compression: CompressionSpec::simple(compression::PACKBITS),
        out_flag: None,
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
            "-L" => opts.fill_order = FillOrder::Lsb2Msb,
            "-M" => opts.fill_order = FillOrder::Msb2Lsb,
            "-s" => opts.swap_bytes = true,
            "-r" => {
                let raw = next_arg(args, &mut idx, "-r", "raw2tiff", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "raw2tiff", USAGE)?);
            }
            "-H" => {
                let raw = next_arg(args, &mut idx, "-H", "raw2tiff", USAGE)?;
                let h = parse_u64_arg(raw, "-H", "raw2tiff", USAGE)?;
                opts.header_bytes = usize::try_from(h).unwrap_or(usize::MAX);
            }
            "-w" => {
                let raw = next_arg(args, &mut idx, "-w", "raw2tiff", USAGE)?;
                opts.width = Some(parse_pos_u32(raw, "-w", "raw2tiff", USAGE)?);
            }
            "-l" => {
                let raw = next_arg(args, &mut idx, "-l", "raw2tiff", USAGE)?;
                opts.length = Some(parse_pos_u32(raw, "-l", "raw2tiff", USAGE)?);
            }
            "-b" => {
                let raw = next_arg(args, &mut idx, "-b", "raw2tiff", USAGE)?;
                let b = parse_pos_u32(raw, "-b", "raw2tiff", USAGE)?;
                let Ok(bands) = u16::try_from(b) else {
                    return Err(format!("raw2tiff: -b bands '{raw}' too large\n{USAGE}"));
                };
                opts.bands = bands;
            }
            "-d" => {
                let raw = next_arg(args, &mut idx, "-d", "raw2tiff", USAGE)?;
                opts.data_type = match raw.to_ascii_lowercase().as_str() {
                    "byte" => RawDataType::Byte,
                    "short" => RawDataType::Short,
                    "long" => RawDataType::Long,
                    "sbyte" => RawDataType::SByte,
                    "sshort" => RawDataType::SShort,
                    "slong" => RawDataType::SLong,
                    "float" => RawDataType::Float,
                    "double" => RawDataType::Double,
                    _ => return Err(format!("raw2tiff: unknown data type '{raw}'\n{USAGE}")),
                };
            }
            "-p" => {
                let raw = next_arg(args, &mut idx, "-p", "raw2tiff", USAGE)?;
                opts.photometric = match raw.to_ascii_lowercase().as_str() {
                    "miniswhite" => Photometric::MinIsWhite,
                    "minisblack" => Photometric::MinIsBlack,
                    "rgb" => Photometric::Rgb,
                    "cmyk" => Photometric::Separated,
                    "ycbcr" => Photometric::YCbCr,
                    "cielab" => Photometric::CieLab,
                    "icclab" => Photometric::IccLab,
                    "itulab" => Photometric::ItuLab,
                    _ => return Err(format!("raw2tiff: unknown photometric '{raw}'\n{USAGE}")),
                };
            }
            "-i" => {
                let raw = next_arg(args, &mut idx, "-i", "raw2tiff", USAGE)?;
                opts.interleave = match raw.to_ascii_lowercase().as_str() {
                    "pixel" => Interleave::Pixel,
                    "band" => Interleave::Band,
                    _ => {
                        return Err(format!(
                            "raw2tiff: unknown interleave config '{raw}'\n{USAGE}"
                        ));
                    }
                };
            }
            "-c" => {
                let raw = next_arg(args, &mut idx, "-c", "raw2tiff", USAGE)?;
                opts.compression = parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?;
            }
            "-o" => {
                let raw = next_arg(args, &mut idx, "-o", "raw2tiff", USAGE)?;
                opts.out_flag = Some(PathBuf::from(raw));
            }
            other if other.starts_with('-') => {
                return Err(format!("raw2tiff: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    match (opts.out_flag.take(), pos.len()) {
        (Some(out_p), 1) => {
            opts.input = pos.remove(0);
            opts.output = out_p;
        }
        (None, 2) => {
            opts.input = pos.remove(0);
            opts.output = pos.remove(0);
        }
        _ => return Err(USAGE.to_owned()),
    }
    Ok(opts)
}

#[allow(clippy::cast_precision_loss)]
fn sample_to_f64(bytes: &[u8], dt: RawDataType) -> f64 {
    let bo = ByteOrder::native();
    match dt {
        RawDataType::Byte => f64::from(bytes[0]),
        RawDataType::SByte => f64::from(bytes[0].cast_signed()),
        RawDataType::Short => f64::from(bo.read_u16([bytes[0], bytes[1]])),
        RawDataType::SShort => f64::from(bo.read_i16([bytes[0], bytes[1]])),
        RawDataType::Long => f64::from(bo.read_u32([bytes[0], bytes[1], bytes[2], bytes[3]])),
        RawDataType::SLong => f64::from(bo.read_i32([bytes[0], bytes[1], bytes[2], bytes[3]])),
        RawDataType::Float => f64::from(bo.read_f32([bytes[0], bytes[1], bytes[2], bytes[3]])),
        RawDataType::Double => bo.read_f64([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
    }
}

#[allow(clippy::cast_precision_loss)]
fn guess_width_and_height(
    payload: &[u8],
    bands: usize,
    dt: RawDataType,
) -> Result<(u32, u32), String> {
    let elem = dt.byte_width();
    let px_bytes = bands * elem;
    if px_bytes == 0 || payload.len() < px_bytes * 4 {
        return Err(String::from("raw file too small to guess image dimensions"));
    }
    let total_pixels = payload.len() / px_bytes;
    let mid = payload.len() / 2;
    let mut best_w = 0usize;
    let mut best_corr = -1.0f64;

    let max_w = (total_pixels / 2).min(65536);
    for w in 2..=max_w {
        if !total_pixels.is_multiple_of(w) {
            continue;
        }
        let row_bytes = w * px_bytes;
        let line1_off = (mid / row_bytes).saturating_sub(1) * row_bytes;
        let line2_off = line1_off + row_bytes;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut syy = 0.0f64;
        let mut sxy = 0.0f64;
        let n = w as f64;
        for col in 0..w {
            let x = sample_to_f64(&payload[line1_off + col * px_bytes..], dt);
            let y = sample_to_f64(&payload[line2_off + col * px_bytes..], dt);
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
        }
        let denom = ((n * sxx - sx * sx) * (n * syy - sy * sy)).sqrt();
        let corr = if denom > 0.0 {
            ((n * sxy - sx * sy) / denom).abs()
        } else {
            0.0
        };
        if corr >= best_corr {
            best_corr = corr;
            best_w = w;
        }
    }

    if best_w == 0 {
        return Err(String::from(
            "unable to guess image width from raw file size",
        ));
    }
    let best_h = total_pixels / best_w;
    Ok((
        u32::try_from(best_w).unwrap_or(u32::MAX),
        u32::try_from(best_h).unwrap_or(u32::MAX),
    ))
}

/// Runs `raw2tiff` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("raw2tiff", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let raw_all = match fs::read(&opts.input) {
        Ok(b) => b,
        Err(e) => return Err(format!("raw2tiff: {}: {e}", opts.input.display())),
    };
    if opts.header_bytes > raw_all.len() {
        return Err(format!(
            "raw2tiff: header size {} exceeds file size {}",
            opts.header_bytes,
            raw_all.len()
        ));
    }
    let mut payload = raw_all[opts.header_bytes..].to_vec();
    let elem = opts.data_type.byte_width();
    if opts.swap_bytes && elem > 1 {
        for chunk in payload.chunks_exact_mut(elem) {
            chunk.reverse();
        }
    }

    let bands = usize::from(opts.bands);
    let px_bytes = bands * elem;
    let total_pixels = payload.len() / px_bytes;

    let (width, height) = match (opts.width, opts.length) {
        (Some(w), Some(l)) => (w, l),
        (Some(w), None) => {
            let l = total_pixels / (w as usize);
            if l == 0 {
                return Err(format!("raw2tiff: file too small for width {w}"));
            }
            (w, u32::try_from(l).unwrap_or(u32::MAX))
        }
        (None, Some(l)) => {
            let w = total_pixels / (l as usize);
            if w == 0 {
                return Err(format!("raw2tiff: file too small for length {l}"));
            }
            (u32::try_from(w).unwrap_or(u32::MAX), l)
        }
        (None, None) => {
            let _ = writeln!(err, "Image width and height are not specified.");
            let (gw, gh) = guess_width_and_height(&payload, bands, opts.data_type)?;
            let _ = writeln!(err, "Width is guessed as {gw}, height is guessed as {gh}.");
            (gw, gh)
        }
    };

    let row_bytes = checked_mul_msg(
        width as usize,
        px_bytes,
        "raw2tiff: row byte count overflows usize",
    )?;
    let needed = checked_mul_msg(
        height as usize,
        row_bytes,
        "raw2tiff: image byte count overflows usize",
    )?;
    if payload.len() < needed {
        return Err(format!(
            "raw2tiff: input file truncated (have {} payload bytes, need {needed})",
            payload.len()
        ));
    }

    let raster = if opts.interleave == Interleave::Band && bands > 1 {
        let plane_elems = (width as usize) * (height as usize);
        let plane_bytes = plane_elems * elem;
        let mut interleaved = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, needed)?;
        for px in 0..plane_elems {
            for b in 0..bands {
                let src_off = b * plane_bytes + px * elem;
                let dst_off = (px * bands + b) * elem;
                interleaved[dst_off..dst_off + elem]
                    .copy_from_slice(&payload[src_off..src_off + elem]);
            }
        }
        interleaved
    } else {
        let mut out_buf = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, needed)?;
        out_buf.copy_from_slice(&payload[..needed]);
        out_buf
    };

    let mut dst = create_tiff_write(&opts.output, false)?;
    write_raw_tiff(&mut dst, width, height, row_bytes, &raster, &opts)?;
    close_tiff_write(dst, "raw2tiff")
}

fn write_raw_tiff(
    dst: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    row_bytes: usize,
    raster: &[u8],
    opts: &Options,
) -> Result<(), String> {
    prepare_tiff_write(
        None,
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
            (
                tag_ids::BITSPERSAMPLE,
                TagValue::Shorts(vec![opts.data_type.bits_per_sample()]),
            ),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![opts.bands])),
            (
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![opts.data_type.sample_format() as u16]),
            ),
            (
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![opts.photometric as u16]),
            ),
            (
                tag_ids::FILLORDER,
                TagValue::Shorts(vec![opts.fill_order as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
            (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
        ],
        opts.compression,
        opts.rows_per_strip,
        &[],
    )?;
    write_scanlines(dst, raster, row_bytes, height)
}
