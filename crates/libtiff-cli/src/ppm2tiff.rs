// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `ppm2tiff`: creates a TIFF file from binary Netpbm
//! (`P4` PBM, `P5` PGM, `P6` PPM) image files.

use std::fs;
use std::io::{Read as _, Write};
use std::path::PathBuf;

use crate::common::{
    ByteOrder, CompressionSpec, DEFAULT_CLI_MAX_MEM_BYTES, Photometric, PlanarConfig, Rational,
    TagValue, alloc_budgeted_bytes_capped, checked_mul_msg, checked_raster_bytes, close_tiff_write,
    compression, create_tiff_write, dispatch_tool, expand_short_flags, map_tiff_err, next_arg,
    opt_pos_u32_field, parse_compression_spec_allowed, parse_f64_arg, parse_pos_u32,
    prepare_tiff_write, tag_ids,
};

/// Usage text for `ppm2tiff`.
pub const USAGE: &str = "\
usage: ppm2tiff [options] input.ppm output.tif
where options are:
 -r #		make each strip have no more than # rows
 -R #		set x&y resolution (dpi)

 -c jpeg[:opts] compress output with JPEG encoding
 -c lzw[:opts]  compress output with Lempel-Ziv & Welch encoding
 -c zip[:opts]  compress output with deflate encoding
 -c packbits    compress output with packbits encoding (the default)
 -c g3[:opts]   compress output with CCITT Group 3 encoding
 -c g4          compress output with CCITT Group 4 encoding
 -c none        use no compression algorithm on output
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::JPEG,
    compression::CCITT_FAX3,
    compression::CCITT_FAX4,
];

struct Options {
    rows_per_strip: Option<u32>,
    resolution: Option<f64>,
    compression: CompressionSpec,
    input: Option<PathBuf>,
    output: PathBuf,
    help: bool,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "h", "rRc");
    let mut opts = Options {
        rows_per_strip: None,
        resolution: None,
        compression: CompressionSpec::simple(compression::PACKBITS),
        input: None,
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
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "ppm2tiff", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "ppm2tiff", USAGE)?);
            }
            "-R" => {
                let raw = next_arg(&args, &mut idx, "-R", "ppm2tiff", USAGE)?;
                let r = parse_f64_arg(raw, "-R", "ppm2tiff", USAGE)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("ppm2tiff: -R resolution must be > 0\n{USAGE}"));
                }
                opts.resolution = Some(r);
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "ppm2tiff", USAGE)?;
                opts.compression = parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("ppm2tiff: invalid option -- '{other}'\n{USAGE}"));
            }
            path => pos.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    match pos.len() {
        0 => return Err(format!("ppm2tiff: Too few arguments\n{USAGE}")),
        1 => opts.output = pos.remove(0),
        2 => {
            opts.input = Some(pos.remove(0));
            opts.output = pos.remove(0);
        }
        _ => return Err(USAGE.to_owned()),
    }
    Ok(opts)
}

fn next_token(data: &[u8], cursor: &mut usize) -> Option<String> {
    loop {
        while *cursor < data.len() && data[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        if *cursor < data.len() && data[*cursor] == b'#' {
            while *cursor < data.len() && data[*cursor] != b'\n' {
                *cursor += 1;
            }
            continue;
        }
        break;
    }
    if *cursor >= data.len() {
        return None;
    }
    let start = *cursor;
    while *cursor < data.len() && !data[*cursor].is_ascii_whitespace() && data[*cursor] != b'#' {
        *cursor += 1;
    }
    Some(String::from_utf8_lossy(&data[start..*cursor]).into_owned())
}

struct ParsedNetpbm<'a> {
    kind: u8,
    width: u32,
    height: u32,
    maxval: u32,
    payload: &'a [u8],
}

fn parse_netpbm(data: &[u8]) -> Result<ParsedNetpbm<'_>, String> {
    if data.len() < 3 || data[0] != b'P' || !matches!(data[1], b'4' | b'5' | b'6') {
        return Err(String::from("Not a PPM file."));
    }
    let kind = data[1] - b'0';
    let mut cur = 2usize;
    let Some(w_tok) = next_token(data, &mut cur) else {
        return Err(String::from("Not a PPM file."));
    };
    let Some(h_tok) = next_token(data, &mut cur) else {
        return Err(String::from("Not a PPM file."));
    };
    let Ok(width) = w_tok.parse::<u32>() else {
        return Err(String::from("bad PPM/PGM/PBM dimensions"));
    };
    if width == 0 {
        return Err(String::from("bad PPM/PGM/PBM dimensions"));
    }
    let Ok(height) = h_tok.parse::<u32>() else {
        return Err(String::from("bad PPM/PGM/PBM dimensions"));
    };
    if height == 0 {
        return Err(String::from("bad PPM/PGM/PBM dimensions"));
    }
    let maxval = if kind == 4 {
        1
    } else {
        let Some(m_tok) = next_token(data, &mut cur) else {
            return Err(String::from("Not a PPM file."));
        };
        let Ok(mv) = m_tok.parse::<u32>() else {
            return Err(String::from("bad PPM/PGM maxval"));
        };
        if !(1..=65535).contains(&mv) {
            return Err(String::from("bad PPM/PGM maxval"));
        }
        mv
    };
    if cur >= data.len() || !data[cur].is_ascii_whitespace() {
        return Err(String::from("Not a PPM file."));
    }
    cur += 1;
    Ok(ParsedNetpbm {
        kind,
        width,
        height,
        maxval,
        payload: &data[cur..],
    })
}

/// Runs `ppm2tiff` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("ppm2tiff", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let raw = if let Some(path) = &opts.input {
        match fs::read(path) {
            Ok(b) => b,
            Err(e) => return Err(format!("ppm2tiff: {}: {e}", path.display())),
        }
    } else {
        let mut buf = Vec::new();
        if let Err(e) = std::io::stdin().read_to_end(&mut buf) {
            return Err(format!("ppm2tiff: stdin read error: {e}"));
        }
        buf
    };

    let parsed = parse_netpbm(&raw)?;

    let (spp, bps, photo): (u16, u16, Photometric) = match parsed.kind {
        4 => (1, 1, Photometric::MinIsWhite),
        5 => (
            1,
            if parsed.maxval > 255 { 16 } else { 8 },
            Photometric::MinIsBlack,
        ),
        _ => (
            3,
            if parsed.maxval > 255 { 16 } else { 8 },
            Photometric::Rgb,
        ),
    };

    let w = parsed.width as usize;
    let h = parsed.height as usize;
    let row_bytes = if bps == 1 {
        w.div_ceil(8)
    } else {
        checked_raster_bytes(
            parsed.width,
            1,
            usize::from(spp) * usize::from(bps / 8),
            "ppm2tiff: row byte count overflows usize",
        )?
    };
    let expected = checked_mul_msg(row_bytes, h, "ppm2tiff: image byte count overflows usize")?;
    if parsed.payload.len() < expected {
        return Err(format!(
            "ppm2tiff: truncated image data (got {}, need {expected})",
            parsed.payload.len()
        ));
    }

    let raster: std::borrow::Cow<'_, [u8]> = if bps == 1 || (bps == 8 && parsed.maxval == 255) {
        std::borrow::Cow::Borrowed(&parsed.payload[..expected])
    } else {
        let mut buf = alloc_budgeted_bytes_capped(DEFAULT_CLI_MAX_MEM_BYTES, expected)?;
        if bps == 8 {
            for (dst, &v) in buf.iter_mut().zip(&parsed.payload[..expected]) {
                let clamped = u32::from(v).min(parsed.maxval);
                #[allow(clippy::cast_possible_truncation)]
                let scaled = (clamped * 255 / parsed.maxval) as u8;
                *dst = scaled;
            }
        } else {
            let native = ByteOrder::native();
            for (dst, chunk) in buf
                .chunks_exact_mut(2)
                .zip(parsed.payload[..expected].chunks_exact(2))
            {
                let raw16 = u16::from_be_bytes([chunk[0], chunk[1]]);
                let scaled = if parsed.maxval == 65535 {
                    raw16
                } else {
                    let clamped = u32::from(raw16).min(parsed.maxval);
                    #[allow(clippy::cast_possible_truncation)]
                    ((clamped * 65535 / parsed.maxval) as u16)
                };
                dst.copy_from_slice(&native.write_u16(scaled));
            }
        }
        std::borrow::Cow::Owned(buf)
    };

    let res_rat = match opts.resolution {
        Some(res) => match Rational::from_f64(res) {
            Ok(r) => Some(r),
            Err(e) => return Err(format!("ppm2tiff: invalid resolution: {e}")),
        },
        None => None,
    };
    let mut dst = create_tiff_write(&opts.output, false)?;
    write_ppm_tiff(
        &mut dst, &parsed, bps, spp, photo, res_rat, &raster, row_bytes, &opts,
    )?;
    close_tiff_write(dst, "ppm2tiff")
}

#[allow(clippy::too_many_arguments)]
fn write_ppm_tiff(
    dst: &mut crate::common::TiffFile<crate::common::BoxedIo>,
    parsed: &ParsedNetpbm<'_>,
    bps: u16,
    spp: u16,
    photo: Photometric,
    res_rat: Option<Rational>,
    raster: &[u8],
    row_bytes: usize,
    opts: &Options,
) -> Result<(), String> {
    let mut tags = vec![
        (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![parsed.width])),
        (tag_ids::IMAGELENGTH, TagValue::Longs(vec![parsed.height])),
        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps])),
        (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp])),
        (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16])),
        (
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        ),
        (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
    ];
    if let Some(rat) = res_rat {
        tags.push((tag_ids::XRESOLUTION, TagValue::Rationals(vec![rat])));
        tags.push((tag_ids::YRESOLUTION, TagValue::Rationals(vec![rat])));
        tags.push((tag_ids::RESOLUTIONUNIT, TagValue::Shorts(vec![2])));
    }
    prepare_tiff_write(None, dst, &tags, opts.compression, opts.rows_per_strip, &[])?;
    let rps = opt_pos_u32_field(dst, tag_ids::ROWSPERSTRIP)
        .unwrap_or(parsed.height)
        .clamp(1, parsed.height.max(1));
    let mut row = 0u32;
    let mut strip = 0u32;
    while row < parsed.height {
        let rows_here = (parsed.height - row).min(rps);
        let start = (row as usize) * row_bytes;
        let end = start + (rows_here as usize) * row_bytes;
        let _ = map_tiff_err(
            "failed to write strip",
            dst.write_encoded_strip(strip, &raster[start..end]),
        )?;
        row += rows_here;
        strip += 1;
    }
    Ok(())
}
