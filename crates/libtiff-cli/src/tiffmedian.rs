// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiffmedian`: Paul Heckbert's median-cut color quantization
//! from 8-bit RGB TIFF to 8-bit Palette TIFF (with optional Floyd-Steinberg dithering).

use std::io::Write;
use std::path::PathBuf;

use crate::common::{
    BoxedIo, CompressionSpec, Photometric, PlanarConfig, TagValue, TiffFile, TrackedBuf,
    TrackedVec, alloc_budgeted_cli_vec, alloc_tracked_vec, checked_mul_msg, close_tiff_write,
    compression, create_tiff_write, dispatch_tool, expand_short_flags, get_u16_defaulted, get_u32,
    map_tiff_err, next_arg, open_tiff_read, parse_compression_spec_allowed, parse_pos_u32,
    prepare_tiff_write, read_raw_contig_or_separate_scanlines_tracked, require_codec, tag_ids,
};

/// Usage text for `tiffmedian`.
pub const USAGE: &str = "\
usage: tiffmedian [options] input.tif output.tif
where options are:
 -r #  make each strip have no more than # rows
 -C #  create a colormap with # entries
 -f    use Floyd-Steinberg dithering

 -c lzw[:opts] compress output with Lempel-Ziv & Welch encoding
 -c zip[:opts] compress output with deflate encoding
 -c packbits   compress output with packbits encoding
 -c none       use no compression algorithm on output
";

const ALLOWED_COMPRESSIONS: &[u16] = &[
    compression::NONE,
    compression::PACKBITS,
    compression::LZW,
    compression::ADOBE_DEFLATE,
];

/// Internal parsed options for `tiffmedian`.
#[doc(hidden)]
pub struct Options {
    /// Target palette color count (`2..=256`).
    pub colors: usize,
    floyd_steinberg: bool,
    rows_per_strip: Option<u32>,
    compression: Option<CompressionSpec>,
    input: PathBuf,
    output: PathBuf,
    help: bool,
}

/// Parses `tiffmedian` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "fh", "rCc");
    let mut opts = Options {
        colors: 256,
        floyd_steinberg: false,
        rows_per_strip: None,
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
            "-C" => {
                let raw = next_arg(&args, &mut idx, "-C", "tiffmedian", USAGE)?;
                let c = parse_pos_u32(raw, "-C", "tiffmedian", USAGE)? as usize;
                if !(2..=256).contains(&c) {
                    return Err(format!(
                        "tiffmedian: -C colors must be in 2..=256, got {c}\n{USAGE}"
                    ));
                }
                opts.colors = c;
            }
            "-f" => opts.floyd_steinberg = true,
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "tiffmedian", USAGE)?;
                opts.rows_per_strip = Some(parse_pos_u32(raw, "-r", "tiffmedian", USAGE)?);
            }
            "-c" => {
                let raw = next_arg(&args, &mut idx, "-c", "tiffmedian", USAGE)?;
                opts.compression = Some(parse_compression_spec_allowed(raw, ALLOWED_COMPRESSIONS)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("tiffmedian: invalid option -- '{other}'\n{USAGE}"));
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

#[derive(Clone, Copy)]
struct ColorBox {
    rmin: usize,
    rmax: usize,
    gmin: usize,
    gmax: usize,
    bmin: usize,
    bmax: usize,
    total: u64,
}

impl ColorBox {
    fn shrink(&mut self, hist: &[u32]) {
        let (mut r0, mut r1) = (31usize, 0usize);
        let (mut g0, mut g1) = (31usize, 0usize);
        let (mut b0, mut b1) = (31usize, 0usize);
        let mut total = 0u64;
        for r in self.rmin..=self.rmax {
            for g in self.gmin..=self.gmax {
                let base = (r << 10) | (g << 5);
                for b in self.bmin..=self.bmax {
                    let count = hist[base | b];
                    if count > 0 {
                        r0 = r0.min(r);
                        r1 = r1.max(r);
                        g0 = g0.min(g);
                        g1 = g1.max(g);
                        b0 = b0.min(b);
                        b1 = b1.max(b);
                        total += u64::from(count);
                    }
                }
            }
        }
        self.rmin = r0;
        self.rmax = r1;
        self.gmin = g0;
        self.gmax = g1;
        self.bmin = b0;
        self.bmax = b1;
        self.total = total;
    }

    const fn can_split(&self) -> bool {
        self.rmax > self.rmin || self.gmax > self.gmin || self.bmax > self.bmin
    }

    fn split(self, hist: &[u32]) -> (Self, Self) {
        let r_span = self.rmax - self.rmin;
        let g_span = self.gmax - self.gmin;
        let b_span = self.bmax - self.bmin;
        let axis = if r_span >= g_span && r_span >= b_span {
            0
        } else if g_span >= b_span {
            1
        } else {
            2
        };

        let half = self.total / 2;
        let mut acc = 0u64;
        let mut split_at = match axis {
            0 => self.rmin,
            1 => self.gmin,
            _ => self.bmin,
        };

        let (lo, hi) = match axis {
            0 => (self.rmin, self.rmax),
            1 => (self.gmin, self.gmax),
            _ => (self.bmin, self.bmax),
        };
        for pos in lo..hi {
            let mut slice_sum = 0u64;
            match axis {
                0 => {
                    for g in self.gmin..=self.gmax {
                        for b in self.bmin..=self.bmax {
                            slice_sum += u64::from(hist[(pos << 10) | (g << 5) | b]);
                        }
                    }
                }
                1 => {
                    for r in self.rmin..=self.rmax {
                        for b in self.bmin..=self.bmax {
                            slice_sum += u64::from(hist[(r << 10) | (pos << 5) | b]);
                        }
                    }
                }
                _ => {
                    for r in self.rmin..=self.rmax {
                        for g in self.gmin..=self.gmax {
                            slice_sum += u64::from(hist[(r << 10) | (g << 5) | pos]);
                        }
                    }
                }
            }
            acc += slice_sum;
            split_at = pos;
            if acc >= half {
                break;
            }
        }

        let mut left = self;
        let mut right = self;
        match axis {
            0 => {
                left.rmax = split_at;
                right.rmin = split_at + 1;
            }
            1 => {
                left.gmax = split_at;
                right.gmin = split_at + 1;
            }
            _ => {
                left.bmax = split_at;
                right.bmin = split_at + 1;
            }
        }
        left.shrink(hist);
        right.shrink(hist);
        (left, right)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn centroid(&self, hist: &[u32]) -> [u8; 3] {
        let (mut sr, mut sg, mut sb, mut tot) = (0u64, 0u64, 0u64, 0u64);
        for r in self.rmin..=self.rmax {
            for g in self.gmin..=self.gmax {
                let base = (r << 10) | (g << 5);
                for b in self.bmin..=self.bmax {
                    let cnt = u64::from(hist[base | b]);
                    if cnt > 0 {
                        sr += cnt * (r as u64);
                        sg += cnt * (g as u64);
                        sb += cnt * (b as u64);
                        tot += cnt;
                    }
                }
            }
        }
        let tot = tot.max(1);
        #[allow(clippy::cast_possible_truncation)]
        let r5 = (sr / tot) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let g5 = (sg / tot) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let b5 = (sb / tot) as u8;
        [
            (r5 << 3) | (r5 >> 2),
            (g5 << 3) | (g5 >> 2),
            (b5 << 3) | (b5 >> 2),
        ]
    }
}

fn nearest_palette_idx(r: i32, g: i32, b: i32, palette: &[[u8; 3]]) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = i32::MAX;
    for (idx, &[pr, pg, pb]) in palette.iter().enumerate() {
        let dr = r - i32::from(pr);
        let dg = g - i32::from(pg);
        let db = b - i32::from(pb);
        let dist = dr * dr + dg * dg + db * db;
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
            if dist == 0 {
                break;
            }
        }
    }
    best_idx
}

#[inline]
fn map_pixel_cube(r: u8, g: u8, b: u8, cube_lut: &mut [u16], palette: &[[u8; 3]]) -> u8 {
    let key = (usize::from(r >> 3) << 10) | (usize::from(g >> 3) << 5) | usize::from(b >> 3);
    let cached = cube_lut[key];
    if cached != u16::MAX {
        #[allow(clippy::cast_possible_truncation)]
        return cached as u8;
    }
    let idx = nearest_palette_idx(i32::from(r), i32::from(g), i32::from(b), palette);
    #[allow(clippy::cast_possible_truncation)]
    let idx_u8 = idx as u8;
    cube_lut[key] = u16::from(idx_u8);
    idx_u8
}

#[allow(clippy::too_many_arguments)]
fn quantize_and_write_row(
    src_row: &[u8],
    row_y: u32,
    img_w: usize,
    spp_u: usize,
    floyd_steinberg: bool,
    palette: &[[u8; 3]],
    cube_lut: &mut [u16],
    cur: &mut [[i32; 3]],
    nxt: &mut [[i32; 3]],
    out_row: &mut [u8],
    dst: &mut TiffFile<BoxedIo>,
) -> Result<(), String> {
    if floyd_steinberg {
        for (x, cell) in cur.iter_mut().enumerate() {
            let p = x * spp_u;
            *cell = [
                (i32::from(src_row[p]) + nxt[x][0]).clamp(0, 255),
                (i32::from(src_row[p + 1]) + nxt[x][1]).clamp(0, 255),
                (i32::from(src_row[p + 2]) + nxt[x][2]).clamp(0, 255),
            ];
        }
        nxt.fill([0, 0, 0]);
        for x in 0..img_w {
            let [red, grn, blu] = cur[x];
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = map_pixel_cube(
                red.clamp(0, 255) as u8,
                grn.clamp(0, 255) as u8,
                blu.clamp(0, 255) as u8,
                cube_lut,
                palette,
            );
            out_row[x] = idx;
            let [pr, pg, pb] = palette[usize::from(idx)];
            let err = [
                red - i32::from(pr),
                grn - i32::from(pg),
                blu - i32::from(pb),
            ];
            for (c, &ec) in err.iter().enumerate() {
                if x + 1 < img_w {
                    cur[x + 1][c] += (ec * 7) / 16;
                    nxt[x + 1][c] += ec / 16;
                }
                if x > 0 {
                    nxt[x - 1][c] += (ec * 3) / 16;
                }
                nxt[x][c] += (ec * 5) / 16;
            }
        }
    } else if spp_u == 3 {
        for (dst_px, px) in out_row.iter_mut().zip(src_row.chunks_exact(3)) {
            *dst_px = map_pixel_cube(px[0], px[1], px[2], cube_lut, palette);
        }
    } else {
        for (dst_px, px) in out_row.iter_mut().zip(src_row.chunks_exact(spp_u)) {
            *dst_px = map_pixel_cube(px[0], px[1], px[2], cube_lut, palette);
        }
    }
    map_tiff_err(
        "tiffmedian: failed writing scanline",
        dst.write_scanline(out_row, row_y, 0),
    )
}

fn accumulate_hist(raw_pixels: &[u8], pixel_count: usize, spp_u: usize, hist: &mut [u32]) {
    if spp_u == 3 {
        for px in raw_pixels.chunks_exact(3).take(pixel_count) {
            let key = (usize::from(px[0] >> 3) << 10)
                | (usize::from(px[1] >> 3) << 5)
                | usize::from(px[2] >> 3);
            hist[key] = hist[key].saturating_add(1);
        }
    } else {
        for px in raw_pixels.chunks_exact(spp_u).take(pixel_count) {
            let key = (usize::from(px[0] >> 3) << 10)
                | (usize::from(px[1] >> 3) << 5)
                | usize::from(px[2] >> 3);
            hist[key] = hist[key].saturating_add(1);
        }
    }
}

/// Runs `tiffmedian` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiffmedian", args, out, err, run_inner)
}

fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    let mut src = open_tiff_read(&opts.input, None)?;
    convert_median(&mut src, &opts)
}

/// Runs median-cut quantization and writes output to `opts.output`.
#[doc(hidden)]
pub fn convert_median(src: &mut TiffFile<BoxedIo>, opts: &Options) -> Result<(), String> {
    let photo = get_u16_defaulted(src, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let in_comp = get_u16_defaulted(src, tag_ids::COMPRESSION).unwrap_or(1);
    if photo != Photometric::Rgb as u16 {
        return Err(String::from("tiffmedian: input must have RGB photometric"));
    }
    require_codec(src, in_comp, "tiffmedian")?;

    let Some(width) = get_u32(src, tag_ids::IMAGEWIDTH).filter(|&w| w > 0) else {
        return Err(String::from("tiffmedian: missing or zero ImageWidth tag"));
    };
    let Some(height) = get_u32(src, tag_ids::IMAGELENGTH).filter(|&h| h > 0) else {
        return Err(String::from("tiffmedian: missing or zero ImageLength tag"));
    };
    let spp = get_u16_defaulted(src, tag_ids::SAMPLESPERPIXEL)
        .unwrap_or(1)
        .max(1);
    let bps = get_u16_defaulted(src, tag_ids::BITSPERSAMPLE).unwrap_or(8);
    if bps != 8 || spp < 3 {
        return Err(format!(
            "tiffmedian: requires 8-bit RGB image (got bps={bps}, spp={spp})"
        ));
    }

    let planar = get_u16_defaulted(src, tag_ids::PLANARCONFIG).unwrap_or(1);
    let spp_u = usize::from(spp);
    let img_w = width as usize;
    let img_h = height as usize;
    let src_row_bytes = checked_mul_msg(img_w, spp_u, "tiffmedian: row size overflows usize")?;
    let stream_contig = !src.is_tiled() && planar == 1;

    let tracker = src.tracker_arc();
    let mut hist = vec![0u32; 32768].into_boxed_slice();
    let mut cached_raw: Option<TrackedVec> = None;
    let mut strip_buf = TrackedVec::new_untracked(Vec::new());
    let rps = get_u32(src, tag_ids::ROWSPERSTRIP)
        .unwrap_or(height)
        .clamp(1, height);

    if stream_contig {
        let num_strips = map_tiff_err("tiffmedian: strip count error", src.number_of_strips())?;
        let max_strip = map_tiff_err("tiffmedian: strip size error", src.strip_size())?;
        strip_buf = alloc_budgeted_cli_vec(&tracker, max_strip)?;
        for s in 0..num_strips {
            let start_row = s.saturating_mul(rps);
            let strip_rows = rps.min(height.saturating_sub(start_row)).max(1);
            let expected =
                map_tiff_err("tiffmedian: vstrip size error", src.vstrip_size(strip_rows))?
                    .min(strip_buf.len());
            let _ = map_tiff_err(
                "tiffmedian: failed reading strip",
                src.read_encoded_strip(s, &mut strip_buf[..expected]),
            )?;
            let strip_pixels = img_w.saturating_mul(strip_rows as usize);
            accumulate_hist(&strip_buf[..expected], strip_pixels, spp_u, &mut hist);
        }
    } else {
        let (_, _, _, _, _, raw) = read_raw_contig_or_separate_scanlines_tracked(src)?;
        accumulate_hist(&raw, img_w * img_h, spp_u, &mut hist);
        cached_raw = Some(raw);
    }

    let mut root = ColorBox {
        rmin: 0,
        rmax: 31,
        gmin: 0,
        gmax: 31,
        bmin: 0,
        bmax: 31,
        total: 0,
    };
    root.shrink(&hist);
    let mut boxes = vec![root];
    while boxes.len() < opts.colors {
        let Some((split_idx, _)) = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.can_split() && b.total > 1)
            .max_by_key(|(_, b)| b.total)
        else {
            break;
        };
        let chosen = boxes.swap_remove(split_idx);
        let (left, right) = chosen.split(&hist);
        boxes.push(left);
        boxes.push(right);
    }

    let palette: Vec<[u8; 3]> = boxes.iter().map(|b| b.centroid(&hist)).collect();
    let mut cmap = vec![0u16; 256 * 3];
    for (idx, &[red, grn, blu]) in palette.iter().enumerate() {
        cmap[idx] = u16::from(red) * 257;
        cmap[256 + idx] = u16::from(grn) * 257;
        cmap[512 + idx] = u16::from(blu) * 257;
    }

    let mut dst = create_tiff_write(&opts.output, false)?;
    convert_median_to_dst(
        src,
        &mut dst,
        width,
        height,
        in_comp,
        rps,
        spp_u,
        img_w,
        img_h,
        src_row_bytes,
        opts,
        &palette,
        cmap,
        &mut strip_buf,
        cached_raw.as_deref(),
    )?;
    close_tiff_write(dst, "tiffmedian")
}

/// Writes quantized palette pixels from `src` to `dst`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn convert_median_to_dst(
    src: &mut TiffFile<BoxedIo>,
    dst: &mut TiffFile<BoxedIo>,
    width: u32,
    height: u32,
    in_comp: u16,
    rps: u32,
    spp_u: usize,
    img_w: usize,
    img_h: usize,
    src_row_bytes: usize,
    opts: &Options,
    palette: &[[u8; 3]],
    cmap: Vec<u16>,
    strip_buf: &mut [u8],
    cached_raw: Option<&[u8]>,
) -> Result<(), String> {
    let comp_spec = opts.compression.unwrap_or(CompressionSpec::simple(in_comp));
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
                TagValue::Shorts(vec![Photometric::Palette as u16]),
            ),
            (
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
            ),
            (tag_ids::COLORMAP, TagValue::Shorts(cmap)),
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
    let mut cube_lut = vec![u16::MAX; 32768].into_boxed_slice();
    let mut cur = if opts.floyd_steinberg {
        alloc_tracked_vec(Some(&tracker), img_w, [0i32; 3])?
    } else {
        TrackedBuf::new_untracked(Vec::new())
    };
    let mut nxt = if opts.floyd_steinberg {
        alloc_tracked_vec(Some(&tracker), img_w, [0i32; 3])?
    } else {
        TrackedBuf::new_untracked(Vec::new())
    };
    let mut out_row = alloc_budgeted_cli_vec(&tracker, img_w)?;

    if let Some(raw) = cached_raw {
        for (row_idx, src_row) in raw.chunks_exact(src_row_bytes).take(img_h).enumerate() {
            quantize_and_write_row(
                src_row,
                u32::try_from(row_idx).unwrap_or(0),
                img_w,
                spp_u,
                opts.floyd_steinberg,
                palette,
                &mut cube_lut,
                &mut cur,
                &mut nxt,
                &mut out_row,
                dst,
            )?;
        }
    } else {
        let num_strips = map_tiff_err("tiffmedian: strip count error", src.number_of_strips())?;
        let mut y = 0u32;
        for s in 0..num_strips {
            if y >= height {
                break;
            }
            let start_row = s.saturating_mul(rps);
            let strip_rows = rps.min(height.saturating_sub(start_row)).max(1);
            let expected =
                map_tiff_err("tiffmedian: vstrip size error", src.vstrip_size(strip_rows))?
                    .min(strip_buf.len());
            let _ = map_tiff_err(
                "tiffmedian: failed reading strip",
                src.read_encoded_strip(s, &mut strip_buf[..expected]),
            )?;
            for src_row in strip_buf[..expected]
                .chunks_exact(src_row_bytes)
                .take(strip_rows as usize)
            {
                quantize_and_write_row(
                    src_row,
                    y,
                    img_w,
                    spp_u,
                    opts.floyd_steinberg,
                    palette,
                    &mut cube_lut,
                    &mut cur,
                    &mut nxt,
                    &mut out_row,
                    dst,
                )?;
                y += 1;
            }
        }
    }
    Ok(())
}
