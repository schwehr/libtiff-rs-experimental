// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiff2bw`: converts RGB or Palette TIFF images into 8-bit grayscale.

use std::io::Write;
use std::path::PathBuf;

use libtiff_core::TiffIo as _;

use crate::common::{
    BoxedIo, ColorMap, CompressionSpec, PaletteTable, Photometric, PlanarConfig, TagValue,
    TiffFile, alloc_budgeted_cli_vec, checked_mul_msg, close_tiff_write, compression,
    create_tiff_write, dispatch_tool, expand_short_flags, get_u16_defaulted, get_u32, map_tiff_err,
    next_arg, open_tiff_read, parse_compression_spec_allowed, parse_pos_u32, prepare_tiff_write,
    read_raw_contig_or_separate_scanlines_tracked, require_codec, tag_ids,
};

/// Usage text for `tiff2bw`.
pub const USAGE: &str = "\
usage: tiff2bw [options] input.tif output.tif
where options are:
 -R %		use #% from red channel
 -G %		use #% from green channel
 -B %		use #% from blue channel

 -r #		make each strip have no more than # rows

 -c lzw[:opts]	compress output with Lempel-Ziv & Welch encoding
 -c zip[:opts]	compress output with deflate encoding
 -c packbits	compress output with packbits encoding
 -c g3[:opts]	compress output with CCITT Group 3 encoding
 -c g4		compress output with CCITT Group 4 encoding
 -c none	use no compression algorithm on output
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::CCITT_FAX3,
    compression::CCITT_FAX4,
];

/// Internal parsed options for `tiff2bw`.
#[doc(hidden)]
pub struct Options {
    red_pct: u32,
    green_pct: u32,
    blue_pct: u32,
    rows_per_strip: Option<u32>,
    /// Output compression configuration.
    pub compression: CompressionSpec,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

fn parse_pct(val: &str, flag: &str) -> Result<u32, String> {
    let pct = val
        .parse::<u32>()
        .map_err(|_| format!("tiff2bw: invalid {flag} percentage '{val}'\n{USAGE}"))?;
    if pct > 100 {
        return Err(format!("tiff2bw: {flag} percentage {pct} > 100\n{USAGE}"));
    }
    Ok(pct)
}

/// Parses `tiff2bw` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "h", "RGBrc");
    let mut opts = Options {
        red_pct: 30,
        green_pct: 59,
        blue_pct: 11,
        rows_per_strip: None,
        compression: CompressionSpec::simple(compression::NONE),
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
            "-R" => {
                let raw = next_arg(&args, &mut idx, "-R", "tiff2bw", USAGE)?;
                opts.red_pct = parse_pct(raw, "-R")?;
            }
            "-G" => {
                let raw = next_arg(&args, &mut idx, "-G", "tiff2bw", USAGE)?;
                opts.green_pct = parse_pct(raw, "-G")?;
            }
            "-B" => {
                let raw = next_arg(&args, &mut idx, "-B", "tiff2bw", USAGE)?;
                opts.blue_pct = parse_pct(raw, "-B")?;
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "tiff2bw", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "tiff2bw", USAGE)?);
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "tiff2bw", USAGE)?;
                opts.compression = parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("tiff2bw: invalid option -- '{other}'\n{USAGE}"));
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

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn rgb_to_gray(r: u8, g: u8, b: u8, rw: u32, gw: u32, bw: u32) -> u8 {
    let sum = u32::from(r) * rw + u32::from(g) * gw + u32::from(b) * bw;
    (sum >> 8).min(255) as u8
}

fn tag_first_u64(src: &TiffFile<BoxedIo>, tag: u32) -> Option<u64> {
    src.get_field(tag).and_then(|v| v.first_u64())
}

enum SourceConverter {
    Rgb8 { spp: usize },
    Rgb16 { spp: usize },
    Palette { lut: Box<[u8; 256]>, spp: usize },
}

/// Internal validated input metadata for `tiff2bw`.
#[doc(hidden)]
pub struct ValidatedInput {
    width: u32,
    height: u32,
    planar: PlanarConfig,
    converter: SourceConverter,
}

/// Validates a source TIFF directory for `tiff2bw` conversion.
#[doc(hidden)]
pub fn validate_input(src: &TiffFile<BoxedIo>, opts: &Options) -> Result<ValidatedInput, String> {
    if matches!(
        opts.compression.scheme,
        compression::CCITT_FAX3 | compression::CCITT_FAX4
    ) {
        return Err(String::from(
            "CCITT G3/G4 compression requires 1-bit bilevel data (tiff2bw outputs 8-bit grayscale)",
        ));
    }

    let comp_id = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
    require_codec(src, comp_id, "")?;

    let Some(width) = get_u32(src, tag_ids::IMAGEWIDTH).filter(|&w| w > 0) else {
        return Err(String::from("missing or zero ImageWidth tag"));
    };
    let Some(height) = get_u32(src, tag_ids::IMAGELENGTH).filter(|&h| h > 0) else {
        return Err(String::from("missing or zero ImageLength tag"));
    };
    let spp = get_u16_defaulted(src, tag_ids::SAMPLESPERPIXEL)
        .unwrap_or(1)
        .max(1);
    let bps = get_u16_defaulted(src, tag_ids::BITSPERSAMPLE).unwrap_or(8);
    if !matches!(bps, 8 | 16) {
        return Err(format!("unsupported BitsPerSample {bps}; expected 8 or 16"));
    }
    let planar_raw = get_u16_defaulted(src, tag_ids::PLANARCONFIG).unwrap_or(1);
    let planar = map_tiff_err("invalid PlanarConfig", PlanarConfig::from_u16(planar_raw))?;

    let photo_raw = get_u16_defaulted(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let photo = map_tiff_err("invalid Photometric", Photometric::from_u16(photo_raw))?;

    let rw = (opts.red_pct * 256 + 50) / 100;
    let gw = (opts.green_pct * 256 + 50) / 100;
    let bw = (opts.blue_pct * 256 + 50) / 100;

    let converter = match photo {
        Photometric::Rgb => {
            if spp < 3 {
                return Err(format!("RGB image must have >= 3 samples, got {spp}"));
            }
            if bps == 8 {
                SourceConverter::Rgb8 {
                    spp: usize::from(spp),
                }
            } else {
                SourceConverter::Rgb16 {
                    spp: usize::from(spp),
                }
            }
        }
        Photometric::Palette => {
            if bps != 8 {
                return Err(format!("palette tiff2bw requires 8-bit samples, got {bps}"));
            }
            let Some(cmap_val) = src.get_field(tag_ids::COLORMAP) else {
                return Err(String::from("palette image missing ColorMap tag"));
            };
            let TagValue::Shorts(entries) = cmap_val.as_ref() else {
                return Err(String::from("invalid ColorMap tag type"));
            };
            let cmap = map_tiff_err("invalid ColorMap", ColorMap::from_tag_slice(entries, 8))?;
            let table = map_tiff_err("invalid palette", PaletteTable::from_colormap(&cmap, 8))?;
            let mut lut = Box::new([0u8; 256]);
            for (i, &abgr) in table.entries().iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                let r = (abgr & 0xff) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let g = ((abgr >> 8) & 0xff) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let b = ((abgr >> 16) & 0xff) as u8;
                lut[i] = rgb_to_gray(r, g, b, rw, gw, bw);
            }
            SourceConverter::Palette {
                lut,
                spp: usize::from(spp),
            }
        }
        other => {
            return Err(format!(
                "unsupported PhotometricInterpretation {other:?}; expected RGB or Palette"
            ));
        }
    };

    Ok(ValidatedInput {
        width,
        height,
        planar,
        converter,
    })
}

fn convert_row(
    src_row: &[u8],
    dst_row: &mut [u8],
    conv: &SourceConverter,
    rw: u32,
    gw: u32,
    bw: u32,
) {
    match conv {
        SourceConverter::Rgb8 { spp } => {
            if *spp == 3 {
                if rw + gw + bw <= 256 {
                    for (d, px) in dst_row.iter_mut().zip(src_row.chunks_exact(3)) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *d = ((u32::from(px[0]) * rw
                                + u32::from(px[1]) * gw
                                + u32::from(px[2]) * bw)
                                >> 8) as u8;
                        }
                    }
                } else {
                    for (d, px) in dst_row.iter_mut().zip(src_row.chunks_exact(3)) {
                        *d = rgb_to_gray(px[0], px[1], px[2], rw, gw, bw);
                    }
                }
            } else {
                for (d, px) in dst_row.iter_mut().zip(src_row.chunks_exact(*spp)) {
                    *d = rgb_to_gray(px[0], px[1], px[2], rw, gw, bw);
                }
            }
        }
        SourceConverter::Rgb16 { spp } => {
            for (d, px) in dst_row.iter_mut().zip(src_row.chunks_exact(*spp * 2)) {
                // `TiffFile` already swabbed 16-bit samples to host-native byte order.
                #[allow(clippy::cast_possible_truncation)]
                let r = (u16::from_ne_bytes([px[0], px[1]]) >> 8) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let g = (u16::from_ne_bytes([px[2], px[3]]) >> 8) as u8;
                #[allow(clippy::cast_possible_truncation)]
                let b = (u16::from_ne_bytes([px[4], px[5]]) >> 8) as u8;
                *d = rgb_to_gray(r, g, b, rw, gw, bw);
            }
        }
        SourceConverter::Palette { lut, spp } => {
            for (d, px) in dst_row.iter_mut().zip(src_row.chunks_exact(*spp)) {
                *d = lut[usize::from(px[0])];
            }
        }
    }
}

/// Converts a validated TIFF directory to grayscale and writes to `dst`.
#[doc(hidden)]
pub fn convert_dir(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    info: &ValidatedInput,
    opts: &Options,
) -> Result<(), String> {
    let width = info.width;
    let height = info.height;
    let rw = (opts.red_pct * 256 + 50) / 100;
    let gw = (opts.green_pct * 256 + 50) / 100;
    let bw = (opts.blue_pct * 256 + 50) / 100;

    prepare_tiff_write(
        Some(src),
        dst,
        &[
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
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
        opts.compression,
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
        TagValue::Ascii(format!("B&W version of {}", opts.input.display())),
    );
    let _ = dst.set_field(tag_ids::SOFTWARE, TagValue::Ascii(String::from("tiff2bw")));

    let tracker = src.tracker_arc();
    let w_usize = width as usize;
    let dst_rps = get_u32(dst, tag_ids::ROWSPERSTRIP)
        .unwrap_or(height)
        .clamp(1, height);
    let dst_strip_cap = checked_mul_msg(
        w_usize,
        dst_rps as usize,
        "destination strip size overflows usize",
    )?;
    let mut dst_strip = alloc_budgeted_cli_vec(&tracker, dst_strip_cap)?;

    if !src.is_tiled() && info.planar == PlanarConfig::Contig {
        let src_row_bytes = map_tiff_err("failed computing scanline size", src.vstrip_size(1))?;
        let src_comp = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(compression::NONE);
        let fill_order = get_u16_defaulted(src, tag_ids::FILLORDER).unwrap_or(1);
        let is_8bit = !matches!(info.converter, SourceConverter::Rgb16 { .. });
        let single_uncomp = src_comp == compression::NONE
            && fill_order == 1
            && (is_8bit || !src.is_big_endian())
            && src.number_of_strips().unwrap_or(0) == 1;

        let used_fast = if single_uncomp
            && let (Some(off0), Some(bc0), Ok(file_len)) = (
                tag_first_u64(src, tag_ids::STRIPOFFSETS),
                tag_first_u64(src, tag_ids::STRIPBYTECOUNTS),
                src.io().len(),
            )
            && let Some(total_src) = u64::from(height).checked_mul(src_row_bytes as u64)
            && bc0 >= total_src
            && off0
                .checked_add(total_src)
                .is_some_and(|end| end <= file_len)
        {
            let chunk_cap = checked_mul_msg(
                src_row_bytes,
                dst_rps as usize,
                "source strip chunk overflows usize",
            )?;
            let mut src_chunk = alloc_budgeted_cli_vec(&tracker, chunk_cap)?;
            let num_dst_strips = height.div_ceil(dst_rps);
            let mut pos = off0;
            for s in 0..num_dst_strips {
                let rows = dst_rps
                    .min(height.saturating_sub(s.saturating_mul(dst_rps)))
                    .max(1) as usize;
                let src_len = rows * src_row_bytes;
                let dst_len = rows * w_usize;
                map_tiff_err(
                    "failed reading source strip chunk",
                    src.io().read_at(pos, &mut src_chunk[..src_len]),
                )?;
                pos += src_len as u64;
                convert_row(
                    &src_chunk[..src_len],
                    &mut dst_strip[..dst_len],
                    &info.converter,
                    rw,
                    gw,
                    bw,
                );
                let _ = map_tiff_err(
                    "failed writing strip",
                    dst.write_encoded_strip(s, &dst_strip[..dst_len]),
                )?;
            }
            true
        } else {
            false
        };

        if !used_fast {
            let mut src_row = alloc_budgeted_cli_vec(&tracker, src_row_bytes)?;
            let num_dst_strips = height.div_ceil(dst_rps);
            for s in 0..num_dst_strips {
                let start_row = s.saturating_mul(dst_rps);
                let rows = dst_rps.min(height.saturating_sub(start_row)).max(1);
                for local_r in 0..rows {
                    let row = start_row + local_r;
                    let _ = map_tiff_err(
                        "failed reading scanline",
                        src.read_scanline(&mut src_row, row, 0),
                    )?;
                    let off = (local_r as usize) * w_usize;
                    convert_row(
                        &src_row,
                        &mut dst_strip[off..off + w_usize],
                        &info.converter,
                        rw,
                        gw,
                        bw,
                    );
                }
                let dst_len = (rows as usize) * w_usize;
                let _ = map_tiff_err(
                    "failed writing strip",
                    dst.write_encoded_strip(s, &dst_strip[..dst_len]),
                )?;
            }
        }
    } else {
        let mut dst_row = alloc_budgeted_cli_vec(&tracker, w_usize)?;
        let (_, _, _, _, _, raw) = read_raw_contig_or_separate_scanlines_tracked(src)?;
        let src_row_bytes = match &info.converter {
            SourceConverter::Rgb16 { spp } => w_usize * *spp * 2,
            SourceConverter::Rgb8 { spp } | SourceConverter::Palette { spp, .. } => w_usize * *spp,
        };
        for (row_idx, src_row) in raw
            .chunks_exact(src_row_bytes)
            .take(height as usize)
            .enumerate()
        {
            convert_row(src_row, &mut dst_row, &info.converter, rw, gw, bw);
            let row = u32::try_from(row_idx).unwrap_or(0);
            map_tiff_err(
                "failed writing scanline",
                dst.write_scanline(&dst_row, row, 0),
            )?;
        }
    }
    Ok(())
}

/// Runs `tiff2bw` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiff2bw", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, None)?;
    let info = validate_input(&src, &opts)?;
    let mut dst = create_tiff_write(&opts.output, false)?;
    convert_dir(&mut src, &mut dst, &info, &opts)?;
    close_tiff_write(dst, "tiff2bw")
}
