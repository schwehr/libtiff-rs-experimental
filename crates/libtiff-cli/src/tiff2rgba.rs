// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiff2rgba`: converts arbitrary TIFF directories into
//! 8-bit contiguous `RGB` or `RGBA` TIFFs.

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, Orientation, Photometric, PlanarConfig, TagValue, TiffFile,
    alloc_budgeted_cli_vec, apply_compression, checked_mul_msg, checked_raster_bytes,
    close_tiff_write, composite_abgr_to_rgb, compression, copy_tags, create_tiff_write,
    dispatch_tool, ensure_rgba_ready, expand_short_flags, map_tiff_err, next_arg, open_tiff_read,
    parse_compression_spec_allowed, parse_pos_u32, parse_u64_arg, prepare_tiff_write,
    read_directory_as_rgba_tracked, read_rgba_strip, set_tags, tag_ids, write_scanlines,
};

/// Usage text for `tiff2rgba`.
pub const USAGE: &str = "\
usage: tiff2rgba [options] input output
where options are:
 -c jpeg      JPEG encoding
 -c zip       Zip/Deflate encoding
 -c lzw       Lempel-Ziv & Welch encoding
 -c packbits  PackBits encoding
 -c none      no compression

 -r rows/strip
 -t rows/strip (same as -r)
 -b (progress by block rather than as a whole image)
 -n don't emit alpha component.
 -B use this value as the background when doing alpha compositing
 -8 write BigTIFF file instead of ClassicTIFF
 -M set the memory allocation limit in MiB. 0 to disable limit
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
    compression::JPEG,
];

/// Internal parsed options for `tiff2rgba`.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools)]
pub struct Options {
    /// Output compression configuration.
    pub compression: CompressionSpec,
    rows_per_strip: Option<u32>,
    by_block: bool,
    no_alpha: bool,
    background: Option<u8>,
    bigtiff: bool,
    max_mem_mib: Option<u64>,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

/// Parses `tiff2rgba` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "bn8h", "crtBM");
    let mut opts = Options {
        compression: CompressionSpec::simple(compression::PACKBITS),
        rows_per_strip: None,
        by_block: false,
        no_alpha: false,
        background: None,
        bigtiff: false,
        max_mem_mib: Some(256),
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
                let raw = next_arg(&args, &mut idx, "-c", "tiff2rgba", USAGE)?;
                opts.compression = parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?;
            }
            "-r" | "-t" => {
                let raw = next_arg(&args, &mut idx, arg, "tiff2rgba", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, arg, "tiff2rgba", USAGE)?);
            }
            "-b" => opts.by_block = true,
            "-n" => opts.no_alpha = true,
            "-B" => {
                let raw = next_arg(&args, &mut idx, "-B", "tiff2rgba", USAGE)?;
                let val = raw
                    .parse::<u16>()
                    .map_err(|_| format!("tiff2rgba: invalid -B background '{raw}'\n{USAGE}"))?;
                opts.background = Some(u8::try_from(val.min(255)).unwrap_or(255));
            }
            "-8" => opts.bigtiff = true,
            "-M" => {
                let raw = next_arg(&args, &mut idx, "-M", "tiff2rgba", USAGE)?;
                opts.max_mem_mib = Some(parse_u64_arg(raw, "-M", "tiff2rgba", USAGE)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("tiff2rgba: invalid option -- '{other}'\n{USAGE}"));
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

fn pack_abgr_to_output(abgr: &[u32], out: &mut [u8], opts: &Options) {
    if opts.no_alpha {
        for (dst, &px) in out.chunks_exact_mut(3).zip(abgr.iter()) {
            let rgb = composite_abgr_to_rgb(px, opts.background);
            dst[0] = rgb[0];
            dst[1] = rgb[1];
            dst[2] = rgb[2];
        }
    } else {
        for (dst, &px) in out.chunks_exact_mut(4).zip(abgr.iter()) {
            let [r, g, b, a] = libtiff_core::unpack_abgr(px);
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
            dst[3] = a;
        }
    }
}

fn base_rgba_tags(width: u32, height: u32, out_spp: u16) -> Vec<(u32, TagValue)> {
    let mut tags = vec![
        (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width])),
        (tag_ids::IMAGELENGTH, TagValue::Longs(vec![height])),
        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8])),
        (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![out_spp])),
        (
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        ),
        (
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
        ),
        (tag_ids::ORIENTATION, TagValue::Shorts(vec![1])),
    ];
    if out_spp == 4 {
        tags.push((tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1])));
    }
    tags
}

/// Converts a single TIFF directory to RGBA and writes to `dst`.
#[doc(hidden)]
pub fn convert_directory(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    opts: &Options,
) -> Result<(), String> {
    let out_spp: u16 = if opts.no_alpha { 3 } else { 4 };
    ensure_rgba_ready(src)?;
    let hdr = src.rgba_header().clone();

    if opts.by_block && hdr.orientation == Orientation::TopLeft {
        let width = hdr.width;
        let height = hdr.height;
        let w_usize = width as usize;
        let h_usize = height as usize;

        if hdr.is_tiled {
            let tw = hdr.tile_width.max(1);
            let th = hdr.tile_length.max(1);
            let tw_usize = tw as usize;
            let th_usize = th as usize;
            let tile_row_bytes = checked_mul_msg(
                tw_usize,
                usize::from(out_spp),
                "tile row size overflows usize",
            )?;
            let tile_bytes =
                checked_mul_msg(th_usize, tile_row_bytes, "tile buffer size overflows usize")?;
            let mut tile_out = alloc_budgeted_cli_vec(&src.tracker_arc(), tile_bytes)?;

            let mut tags = base_rgba_tags(width, height, out_spp);
            tags.push((tag_ids::TILEWIDTH, TagValue::Longs(vec![tw])));
            tags.push((tag_ids::TILELENGTH, TagValue::Longs(vec![th])));
            set_tags(dst, &tags)?;
            apply_compression(dst, opts.compression)?;
            copy_tags(
                src,
                dst,
                &[
                    tag_ids::XRESOLUTION,
                    tag_ids::YRESOLUTION,
                    tag_ids::RESOLUTIONUNIT,
                    tag_ids::SUBFILETYPE,
                ],
            );
            let _ = dst.set_field(
                tag_ids::SOFTWARE,
                TagValue::Ascii(String::from("LIBTIFF, Version 4.7.2")),
            );

            for y in (0..h_usize).step_by(th_usize) {
                for x in (0..w_usize).step_by(tw_usize) {
                    let block = map_tiff_err(
                        "failed reading RGBA tile",
                        src.read_rgba_tile_clipped(
                            u32::try_from(x).unwrap_or(0),
                            u32::try_from(y).unwrap_or(0),
                            Orientation::TopLeft,
                            true,
                        ),
                    )?;
                    let bw = block.width as usize;
                    let bh = block.height as usize;
                    tile_out.fill(0);
                    for r in 0..bh {
                        let dst_off = r * tile_row_bytes;
                        let dst_len = bw * usize::from(out_spp);
                        let src_row = &block.pixels[r * bw..(r + 1) * bw];
                        pack_abgr_to_output(
                            src_row,
                            &mut tile_out[dst_off..dst_off + dst_len],
                            opts,
                        );
                    }
                    let tile_idx = map_tiff_err(
                        "failed computing tile index",
                        dst.compute_tile(
                            u32::try_from(x).unwrap_or(0),
                            u32::try_from(y).unwrap_or(0),
                            0,
                            0,
                        ),
                    )?;
                    let _ = map_tiff_err(
                        "failed writing RGBA tile",
                        dst.write_encoded_tile(tile_idx, &tile_out),
                    )?;
                }
            }
            return Ok(());
        }

        let row_bytes = checked_mul_msg(
            w_usize,
            usize::from(out_spp),
            "raster row size overflows usize",
        )?;
        let rps = hdr.rows_per_strip.max(1) as usize;
        let max_strip_bytes = checked_mul_msg(
            rps.min(h_usize.max(1)),
            row_bytes,
            "strip output size overflows usize",
        )?;
        let mut strip_out = alloc_budgeted_cli_vec(&src.tracker_arc(), max_strip_bytes)?;

        let tags = base_rgba_tags(width, height, out_spp);
        prepare_tiff_write(
            Some(src),
            dst,
            &tags,
            opts.compression,
            opts.rows_per_strip,
            &[
                tag_ids::XRESOLUTION,
                tag_ids::YRESOLUTION,
                tag_ids::RESOLUTIONUNIT,
                tag_ids::SUBFILETYPE,
            ],
        )?;
        let _ = dst.set_field(
            tag_ids::SOFTWARE,
            TagValue::Ascii(String::from("LIBTIFF, Version 4.7.2")),
        );

        for y in (0..h_usize).step_by(rps) {
            let block = map_tiff_err(
                "failed reading RGBA strip",
                read_rgba_strip(
                    src,
                    u32::try_from(y).unwrap_or(0),
                    Orientation::TopLeft,
                    true,
                ),
            )?;
            let bh = block.height as usize;
            let bytes = bh * row_bytes;
            pack_abgr_to_output(&block.pixels, &mut strip_out[..bytes], opts);
            for r in 0..bh {
                let row = u32::try_from(y + r).unwrap_or(0);
                map_tiff_err(
                    "failed to write scanline",
                    dst.write_scanline(&strip_out[r * row_bytes..(r + 1) * row_bytes], row, 0),
                )?;
            }
        }
        return Ok(());
    }

    let _ = checked_raster_bytes(hdr.width, hdr.height, 4, "RGBA buffer size overflows usize")?;
    let tracker = src.tracker_arc();
    let (width, height, packed_abgr) = read_directory_as_rgba_tracked(src)?;
    let row_bytes = checked_raster_bytes(
        width,
        1,
        usize::from(out_spp),
        "raster row size overflows usize",
    )?;
    let out_len = checked_raster_bytes(
        width,
        height,
        usize::from(out_spp),
        "raster output size overflows usize",
    )?;
    let mut out_bytes = alloc_budgeted_cli_vec(&tracker, out_len)?;

    let tags = base_rgba_tags(width, height, out_spp);
    prepare_tiff_write(
        Some(src),
        dst,
        &tags,
        opts.compression,
        opts.rows_per_strip,
        &[
            tag_ids::XRESOLUTION,
            tag_ids::YRESOLUTION,
            tag_ids::RESOLUTIONUNIT,
            tag_ids::SUBFILETYPE,
        ],
    )?;
    let _ = dst.set_field(
        tag_ids::SOFTWARE,
        TagValue::Ascii(String::from("LIBTIFF, Version 4.7.2")),
    );

    pack_abgr_to_output(&packed_abgr, &mut out_bytes, opts);
    drop(packed_abgr);
    write_scanlines(dst, &out_bytes, row_bytes, height)
}

/// Runs `tiff2rgba` with CLI arguments (without `argv[0]`), writing stdout to `out` and stderr to `err`.
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiff2rgba", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, opts.max_mem_mib)?;
    ensure_rgba_ready(&src)?;
    let mut dst = create_tiff_write(&opts.output, opts.bigtiff)?;

    loop {
        convert_directory(&mut src, &mut dst, &opts)?;
        if !map_tiff_err(
            "tiff2rgba: failed reading next directory",
            src.read_directory(),
        )? {
            break;
        }
        map_tiff_err(
            "tiff2rgba: failed to write directory",
            dst.write_directory(),
        )?;
    }
    close_tiff_write(dst, "tiff2rgba")
}
