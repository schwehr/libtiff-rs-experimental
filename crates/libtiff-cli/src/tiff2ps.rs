// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Drop-in implementation of `tiff2ps`: converts TIFF images into PostScript Level 1, 2, or 3
//! or Encapsulated PostScript (EPS).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use crate::common::{
    AllocTracker, BoxedIo, Photometric, TiffFile, TrackedVec, alloc_budgeted_cli_vec,
    checked_raster_bytes, composite_abgr_to_rgb, dispatch_tool, expand_short_flags, get_f64,
    get_u16_defaulted, get_u32, map_io_err, map_tiff_err, next_arg, open_tiff_read, parse_f64_arg,
    parse_i32_arg, parse_u64_arg, read_directory_as_rgba_tracked,
    read_raw_contig_or_separate_scanlines_tracked, tag_ids,
};
use crate::pdf_streams::{
    ascii_hex_encode, ascii_hex_raw, ascii85_encode, ascii85_write, rle_encode_ps, zlib_compress,
};

/// Usage text for `tiff2ps`.
pub const USAGE: &str = "\
usage: tiff2ps [options] input.tif ...
where options are:
 -1            generate PostScript Level 1 (default)
 -2            generate PostScript Level 2
 -3            generate PostScript Level 3
 -8            disable use of ASCII85 encoding with PostScript Level 2/3
 -a            convert all directories in file (default is first), Not EPS
 -b #          set the bottom margin to # inches
 -c            center image (-b and -l still add to this)
 -C name       set postscript document creator name
 -d #          set initial directory to # counting from zero
 -D            enable duplex printing (two pages per sheet of paper)
 -e            generate Encapsulated PostScript (EPS) (implies -z)
 -h #          set printed page height to # inches (no default)
 -w #          set printed page width to # inches (no default)
 -H #          split image if height is more than # inches
 -W #          split image if width is more than # inches
 -L #          overLap split images by # inches
 -i #          enable/disable (Nz/0) pixel interpolation (default: enable)
 -l #          set the left margin to # inches
 -m            use \"imagemask\" operator instead of \"image\"
 -M size       set the memory allocation limit in MiB. 0 to disable limit
 -o #          convert directory at file offset # bytes
 -O file       write PostScript to file instead of standard output
 -p            generate regular (non-encapsulated) PostScript
 -P L or P     set optional PageOrientation DSC comment to Landscape or Portrait
 -r # or auto  rotate by 90, 180, 270 degrees or auto
 -s            generate PostScript for a single image
 -t name       set postscript document title. Otherwise the filename is used
 -T            print pages for top edge binding
 -x            override resolution units as centimeters
 -y            override resolution units as inches
 -z            enable printing in the deadzone (only for PostScript Level 2/3)
";

#[derive(Clone, Copy, PartialEq, Eq)]
enum RotateMode {
    None,
    Deg90,
    Deg180,
    Deg270,
    Auto,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResUnitOverride {
    FromFile,
    Cm,
    Inch,
}

/// Internal parsed options for `tiff2ps`.
#[doc(hidden)]
#[allow(clippy::struct_excessive_bools)]
pub struct Options {
    level: u8,
    ascii85: bool,
    all_dirs: bool,
    bottom_margin: f64,
    left_margin: f64,
    center: bool,
    creator: String,
    dir_index: Option<u32>,
    dir_offset: Option<u64>,
    duplex: bool,
    top_edge_bind: bool,
    eps: Option<bool>,
    page_w: Option<f64>,
    page_h: Option<f64>,
    split_w: Option<f64>,
    split_h: Option<f64>,
    overlap: f64,
    interpolate: bool,
    imagemask: bool,
    max_mem_mib: Option<u64>,
    out_file: Option<PathBuf>,
    page_orientation: Option<&'static str>,
    rotate: RotateMode,
    title: Option<String>,
    res_override: ResUnitOverride,
    deadzone: bool,
    inputs: Vec<PathBuf>,
    help: bool,
}

fn parse_pos_nonzero(raw: &str, flag: &str) -> Result<f64, String> {
    let v = parse_f64_arg(raw, flag, "tiff2ps", USAGE)?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("tiff2ps: {flag} must be > 0\n{USAGE}"));
    }
    Ok(v)
}

fn parse_split_dim(raw: &str, flag: &str) -> Result<f64, String> {
    let v = parse_pos_nonzero(raw, flag)?;
    if v < 1e-3 {
        return Err(format!("tiff2ps: {flag} must be >= 1e-3 inches\n{USAGE}"));
    }
    Ok(v)
}

fn parse_nonneg_finite(raw: &str, flag: &str) -> Result<f64, String> {
    let v = parse_f64_arg(raw, flag, "tiff2ps", USAGE)?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("tiff2ps: {flag} must be >= 0\n{USAGE}"));
    }
    Ok(v)
}

/// Parses `tiff2ps` CLI arguments.
#[doc(hidden)]
pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let args = expand_short_flags(args, "1238acDempsTxyz", "bCdhwHWLilMoOPrt");
    let mut opts = Options {
        level: 1,
        ascii85: true,
        all_dirs: false,
        bottom_margin: 0.0,
        left_margin: 0.0,
        center: false,
        creator: String::from("tiff2ps"),
        dir_index: None,
        dir_offset: None,
        duplex: false,
        top_edge_bind: false,
        eps: None,
        page_w: None,
        page_h: None,
        split_w: None,
        split_h: None,
        overlap: 0.0,
        interpolate: true,
        imagemask: false,
        max_mem_mib: Some(256),
        out_file: None,
        page_orientation: None,
        rotate: RotateMode::None,
        title: None,
        res_override: ResUnitOverride::FromFile,
        deadzone: false,
        inputs: Vec::new(),
        help: false,
    };

    let mut idx = 0usize;
    while idx < args.len() {
        let arg = &args[idx];
        match arg.as_str() {
            "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "-1" => opts.level = 1,
            "-2" => opts.level = 2,
            "-3" => opts.level = 3,
            "-8" => opts.ascii85 = false,
            "-a" => {
                opts.all_dirs = true;
                opts.eps = Some(false);
            }
            "-b" => {
                let raw = next_arg(&args, &mut idx, "-b", "tiff2ps", USAGE)?;
                opts.bottom_margin = parse_nonneg_finite(raw, "-b")?;
            }
            "-l" => {
                let raw = next_arg(&args, &mut idx, "-l", "tiff2ps", USAGE)?;
                opts.left_margin = parse_nonneg_finite(raw, "-l")?;
            }
            "-c" => opts.center = true,
            "-C" => {
                next_arg(&args, &mut idx, "-C", "tiff2ps", USAGE)?.clone_into(&mut opts.creator);
            }
            "-d" => {
                let raw = next_arg(&args, &mut idx, "-d", "tiff2ps", USAGE)?;
                let d = parse_i32_arg(raw, "-d", "tiff2ps", USAGE)?;
                if d < 0 {
                    return Err(format!("tiff2ps: -d directory must be >= 0\n{USAGE}"));
                }
                opts.dir_index = Some(d.cast_unsigned());
            }
            "-D" => opts.duplex = true,
            "-T" => opts.top_edge_bind = true,
            "-e" => {
                opts.eps = Some(true);
                opts.deadzone = true;
            }
            "-p" => opts.eps = Some(false),
            "-s" => opts.all_dirs = false,
            "-h" => {
                let raw = next_arg(&args, &mut idx, "-h", "tiff2ps", USAGE)?;
                opts.page_h = Some(parse_pos_nonzero(raw, "-h")?);
            }
            "-w" => {
                let raw = next_arg(&args, &mut idx, "-w", "tiff2ps", USAGE)?;
                opts.page_w = Some(parse_pos_nonzero(raw, "-w")?);
            }
            "-H" => {
                let raw = next_arg(&args, &mut idx, "-H", "tiff2ps", USAGE)?;
                opts.split_h = Some(parse_split_dim(raw, "-H")?);
            }
            "-W" => {
                let raw = next_arg(&args, &mut idx, "-W", "tiff2ps", USAGE)?;
                opts.split_w = Some(parse_split_dim(raw, "-W")?);
            }
            "-L" => {
                let raw = next_arg(&args, &mut idx, "-L", "tiff2ps", USAGE)?;
                opts.overlap = parse_nonneg_finite(raw, "-L")?;
            }
            "-i" => {
                let raw = next_arg(&args, &mut idx, "-i", "tiff2ps", USAGE)?;
                opts.interpolate = parse_i32_arg(raw, "-i", "tiff2ps", USAGE)? != 0;
            }
            "-m" => opts.imagemask = true,
            "-M" => {
                let raw = next_arg(&args, &mut idx, "-M", "tiff2ps", USAGE)?;
                opts.max_mem_mib = Some(parse_u64_arg(raw, "-M", "tiff2ps", USAGE)?);
            }
            "-o" => {
                let raw = next_arg(&args, &mut idx, "-o", "tiff2ps", USAGE)?;
                opts.dir_offset = Some(parse_u64_arg(raw, "-o", "tiff2ps", USAGE)?);
            }
            "-O" => {
                let raw = next_arg(&args, &mut idx, "-O", "tiff2ps", USAGE)?;
                opts.out_file = Some(PathBuf::from(raw));
            }
            "-P" => {
                let raw = next_arg(&args, &mut idx, "-P", "tiff2ps", USAGE)?;
                opts.page_orientation = Some(match raw {
                    "L" | "l" => "Landscape",
                    "P" | "p" => "Portrait",
                    _ => return Err(format!("tiff2ps: -P requires L or P, got '{raw}'\n{USAGE}")),
                });
            }
            "-r" => {
                let raw = next_arg(&args, &mut idx, "-r", "tiff2ps", USAGE)?;
                opts.rotate = match raw {
                    "90" => RotateMode::Deg90,
                    "180" => RotateMode::Deg180,
                    "270" => RotateMode::Deg270,
                    "auto" => RotateMode::Auto,
                    _ => {
                        return Err(format!(
                            "tiff2ps: -r requires 90, 180, 270, or auto, got '{raw}'\n{USAGE}"
                        ));
                    }
                };
            }
            "-t" => {
                opts.title = Some(next_arg(&args, &mut idx, "-t", "tiff2ps", USAGE)?.to_owned());
            }
            "-x" => opts.res_override = ResUnitOverride::Cm,
            "-y" => opts.res_override = ResUnitOverride::Inch,
            "-z" => opts.deadzone = true,
            other if other.starts_with('-') => {
                return Err(format!("tiff2ps: invalid option -- '{other}'\n{USAGE}"));
            }
            path => opts.inputs.push(PathBuf::from(path)),
        }
        idx += 1;
    }

    if opts.inputs.is_empty() {
        return Err(USAGE.to_owned());
    }
    if opts.level == 1 && opts.imagemask {
        return Err(format!(
            "tiff2ps: -m : imagemask operator requires Postscript Level2 or Level3.\n{USAGE}"
        ));
    }
    if opts.split_h.is_some() && opts.split_w.is_some() {
        return Err(format!(
            "tiff2ps: Use only one of -H or -W to define a viewport.\n{USAGE}"
        ));
    }
    if opts.split_w.is_some() && opts.overlap > 0.0 {
        return Err(format!(
            "tiff2ps: -L and -W are mutually exclusive\n{USAGE}"
        ));
    }
    if let Some(sh) = opts.split_h
        && opts.overlap >= sh
    {
        return Err(format!(
            "tiff2ps: -L overlap must be smaller than -H height\n{USAGE}"
        ));
    }
    Ok(opts)
}

/// Internal extracted PostScript raster image.
#[doc(hidden)]
pub struct ImageData {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Component count (`1`, `3`, or `4`).
    pub components: u8,
    /// Bits per component.
    pub bps: u8,
    /// Whether samples are CMYK separated.
    pub is_cmyk: bool,
    /// Packed image payload bytes.
    pub pixels: TrackedVec,
    /// Natural width in PostScript points.
    pub nat_w_pts: f64,
    /// Natural height in PostScript points.
    pub nat_h_pts: f64,
    /// Allocation tracker associated with the source file, if any.
    #[doc(hidden)]
    pub tracker: Option<Arc<AllocTracker>>,
}

/// Extracts PostScript-ready pixel data from the current TIFF directory.
#[doc(hidden)]
pub fn extract_ps_image(file: &mut TiffFile<BoxedIo>, opts: &Options) -> Result<ImageData, String> {
    let Some(width) = get_u32(file, tag_ids::IMAGEWIDTH) else {
        return Err(String::from("missing ImageWidth tag"));
    };
    let Some(height) = get_u32(file, tag_ids::IMAGELENGTH) else {
        return Err(String::from("missing ImageLength tag"));
    };
    let photo = get_u16_defaulted(file, tag_ids::PHOTOMETRIC).unwrap_or(1);
    let bps = get_u16_defaulted(file, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    let spp = get_u16_defaulted(file, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
    let tracker = Some(file.tracker_arc());

    let unit = match opts.res_override {
        ResUnitOverride::Cm => 3,
        ResUnitOverride::Inch => 2,
        ResUnitOverride::FromFile => get_u16_defaulted(file, tag_ids::RESOLUTIONUNIT).unwrap_or(2),
    };
    let unit_scale = if unit == 3 { 2.54 } else { 1.0 };
    let xres = get_f64(file, tag_ids::XRESOLUTION).map(|r| r * unit_scale);
    let yres = get_f64(file, tag_ids::YRESOLUTION).map(|r| r * unit_scale);
    let (nat_w_pts, nat_h_pts) = match (xres, yres) {
        (Some(xr), Some(yr)) if xr.is_finite() && yr.is_finite() && xr > 0.0 && yr > 0.0 => {
            (f64::from(width) * 72.0 / xr, f64::from(height) * 72.0 / yr)
        }
        _ => (f64::from(width), f64::from(height)),
    };

    if bps == 1 && spp == 1 && matches!(photo, 0 | 1) {
        let (_, _, _, _, _, mut raw) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        if photo == Photometric::MinIsWhite as u16 {
            for b in &mut *raw {
                *b = !*b;
            }
        }
        return Ok(ImageData {
            width,
            height,
            components: 1,
            bps: 1,
            is_cmyk: false,
            pixels: raw,
            nat_w_pts,
            nat_h_pts,
            tracker,
        });
    }

    if photo == Photometric::Separated as u16 && bps == 8 && spp == 4 {
        let (_, _, _, _, _, raw) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        return Ok(ImageData {
            width,
            height,
            components: 4,
            bps: 8,
            is_cmyk: true,
            pixels: raw,
            nat_w_pts,
            nat_h_pts,
            tracker,
        });
    }

    if matches!(photo, 0 | 1) && bps == 8 && spp == 1 {
        let (_, _, _, _, _, mut raw) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        if photo == Photometric::MinIsWhite as u16 {
            for b in &mut *raw {
                *b = 255 - *b;
            }
        }
        return Ok(ImageData {
            width,
            height,
            components: 1,
            bps: 8,
            is_cmyk: false,
            pixels: raw,
            nat_w_pts,
            nat_h_pts,
            tracker,
        });
    }

    let orient = get_u16_defaulted(file, tag_ids::ORIENTATION).unwrap_or(1);
    if photo == Photometric::Rgb as u16
        && bps == 8
        && spp == 3
        && orient == 1
        && file.get_field(tag_ids::EXTRASAMPLES).is_none()
    {
        let (_, _, _, _, _, raw) = read_raw_contig_or_separate_scanlines_tracked(file)?;
        return Ok(ImageData {
            width,
            height,
            components: 3,
            bps: 8,
            is_cmyk: false,
            pixels: raw,
            nat_w_pts,
            nat_h_pts,
            tracker,
        });
    }

    // General path (RGBA, Palette, YCbCr, Lab, 16-bit, oriented): composite onto white.
    let (rw, rh, abgr) = read_directory_as_rgba_tracked(file)?;
    let rgb_len = checked_raster_bytes(rw, rh, 3, "RGB buffer size overflows usize")?;
    let mut rgb = alloc_budgeted_cli_vec(&file.tracker_arc(), rgb_len)?;
    for (dst, &px) in rgb.chunks_exact_mut(3).zip(abgr.iter()) {
        let c = composite_abgr_to_rgb(px, Some(255));
        dst[0] = c[0];
        dst[1] = c[1];
        dst[2] = c[2];
    }
    Ok(ImageData {
        width: rw,
        height: rh,
        components: 3,
        bps: 8,
        is_cmyk: false,
        pixels: rgb,
        nat_w_pts,
        nat_h_pts,
        tracker,
    })
}

const MAX_SPLIT_PAGES: u32 = 65_536;

struct DrawBounds {
    rot_deg: u16,
    pw: f64,
    ph: f64,
    draw_w: f64,
    draw_h: f64,
    base_tx: f64,
    base_ty: f64,
}

type ViewportLayout = (Vec<(f64, f64)>, f64, f64);

fn resolve_rot_and_bounds(img: &ImageData, opts: &Options) -> (u16, f64, f64, f64, f64) {
    let rot_deg = match opts.rotate {
        RotateMode::None => 0,
        RotateMode::Deg90 => 90,
        RotateMode::Deg180 => 180,
        RotateMode::Deg270 => 270,
        RotateMode::Auto => {
            if let (Some(w), Some(h)) = (opts.page_w, opts.page_h)
                && (img.nat_w_pts > img.nat_h_pts) != (w > h)
            {
                90
            } else {
                0
            }
        }
    };
    let (eff_w, eff_h) = if rot_deg == 90 || rot_deg == 270 {
        (img.nat_h_pts, img.nat_w_pts)
    } else {
        (img.nat_w_pts, img.nat_h_pts)
    };
    let pw = opts.page_w.map_or(eff_w, |w| w * 72.0);
    let ph = opts.page_h.map_or(eff_h, |h| h * 72.0);
    (rot_deg, eff_w, eff_h, pw, ph)
}

fn compute_draw_bounds(img: &ImageData, opts: &Options) -> Result<DrawBounds, String> {
    let (rot_deg, eff_w, eff_h, pw, ph) = resolve_rot_and_bounds(img, opts);
    if !eff_w.is_finite()
        || eff_w <= 0.0
        || !eff_h.is_finite()
        || eff_h <= 0.0
        || !pw.is_finite()
        || pw <= 0.0
        || !ph.is_finite()
        || ph <= 0.0
    {
        return Err("tiff2ps: non-finite or non-positive page/image dimensions".to_owned());
    }
    let (draw_w, draw_h, base_tx, base_ty) = if opts.page_w.is_some() && opts.page_h.is_some() {
        let scale = (pw / eff_w).min(ph / eff_h);
        let dw = eff_w * scale;
        let dh = eff_h * scale;
        let cx = if opts.center { (pw - dw) / 2.0 } else { 0.0 };
        let cy = if opts.center { (ph - dh) / 2.0 } else { 0.0 };
        (
            dw,
            dh,
            opts.left_margin * 72.0 + cx,
            opts.bottom_margin * 72.0 + cy,
        )
    } else {
        (pw, ph, opts.left_margin * 72.0, opts.bottom_margin * 72.0)
    };
    if !draw_w.is_finite()
        || draw_w <= 0.0
        || !draw_h.is_finite()
        || draw_h <= 0.0
        || !base_tx.is_finite()
        || !base_ty.is_finite()
    {
        return Err("tiff2ps: non-finite or non-positive PostScript viewport bounds".to_owned());
    }
    Ok(DrawBounds {
        rot_deg,
        pw,
        ph,
        draw_w,
        draw_h,
        base_tx,
        base_ty,
    })
}

fn alloc_split_pages(span: f64, step: f64) -> Result<Vec<(f64, f64)>, String> {
    let est = ((span - 1e-6) / step).ceil();
    if !est.is_finite() || est > f64::from(MAX_SPLIT_PAGES) {
        return Err(format!(
            "tiff2ps: viewport split count exceeds limit {MAX_SPLIT_PAGES}"
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = (est as usize).max(1);
    let mut pages = Vec::new();
    if pages.try_reserve_exact(count).is_err() {
        return Err(format!(
            "tiff2ps: failed allocating {count} split viewports"
        ));
    }
    Ok(pages)
}

fn finish_viewports(
    pages: Vec<(f64, f64)>,
    w_pts: f64,
    h_pts: f64,
    opts: &Options,
) -> Result<ViewportLayout, String> {
    let bb_w = opts.left_margin * 72.0 + w_pts;
    let bb_h = opts.bottom_margin * 72.0 + h_pts;
    if !bb_w.is_finite() || !bb_h.is_finite() {
        return Err("tiff2ps: BoundingBox dimensions overflow f64".to_owned());
    }
    Ok((pages, bb_w, bb_h))
}

fn compute_viewport_offsets(img: &ImageData, opts: &Options) -> Result<ViewportLayout, String> {
    let db = compute_draw_bounds(img, opts)?;

    if let Some(sh_in) = opts.split_h {
        let vp_h = sh_in * 72.0;
        if !vp_h.is_finite() {
            return Err("tiff2ps: -H viewport height overflows f64".to_owned());
        }
        if db.draw_h > vp_h + 1e-6 {
            let step = (vp_h - opts.overlap * 72.0).max(1e-3);
            let mut pages = alloc_split_pages(db.draw_h, step)?;
            let mut y_top = db.draw_h;
            while y_top > 1e-6 {
                pages.push((db.base_tx, db.base_ty + vp_h - y_top));
                y_top -= step;
            }
            let h_pts = if opts.page_h.is_some() { db.ph } else { vp_h };
            return finish_viewports(pages, db.pw, h_pts, opts);
        }
    }

    if let Some(sw_in) = opts.split_w {
        let vp_w = sw_in * 72.0;
        if !vp_w.is_finite() {
            return Err("tiff2ps: -W viewport width overflows f64".to_owned());
        }
        if db.draw_w > vp_w + 1e-6 {
            let mut pages = alloc_split_pages(db.draw_w, vp_w)?;
            let mut x_off = 0.0f64;
            while x_off + 1e-6 < db.draw_w {
                pages.push((db.base_tx - x_off, db.base_ty));
                x_off += vp_w;
            }
            let w_pts = if opts.page_w.is_some() { db.pw } else { vp_w };
            return finish_viewports(pages, w_pts, db.ph, opts);
        }
    }

    finish_viewports(vec![(db.base_tx, db.base_ty)], db.pw, db.ph, opts)
}

fn sanitize_dsc_text(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii() && !c.is_ascii_control() {
                c
            } else {
                ' '
            }
        })
        .collect()
}

fn is_likely_highly_compressible(data: &[u8]) -> bool {
    const WIN: usize = 8192;
    if data.len() < 131_072 {
        return true;
    }
    let mid = data.len() / 2 - WIN / 2;
    let sample = &data[mid..mid + WIN];
    let mut ht = [u16::MAX; 2048];
    let mut hits = 0usize;
    for i in (0..WIN - 4).step_by(2) {
        let v = u32::from_le_bytes([sample[i], sample[i + 1], sample[i + 2], sample[i + 3]]);
        let h = (v.wrapping_mul(0x1E35_A7BD) >> 21) as usize;
        let prev = usize::from(ht[h]);
        #[allow(clippy::cast_possible_truncation)]
        {
            ht[h] = i as u16;
        }
        if prev < i
            && u32::from_le_bytes([
                sample[prev],
                sample[prev + 1],
                sample[prev + 2],
                sample[prev + 3],
            ]) == v
        {
            hits += 1;
        }
    }
    hits * 100 >= (WIN / 2) * 45
}

#[derive(Clone, Copy)]
enum PsPagePayload<'a> {
    StreamAscii85(&'a [u8]),
    PreEncoded(&'a [u8]),
}

fn write_ps_payload(out: &mut dyn Write, payload: PsPagePayload<'_>) -> Result<(), String> {
    match payload {
        PsPagePayload::StreamAscii85(src) => ascii85_write(src, out),
        PsPagePayload::PreEncoded(bytes) => map_io_err("write error", out.write_all(bytes)),
    }
}

fn compress_ps_pixels(
    img: &ImageData,
    opts: &Options,
    use_flate: bool,
) -> Result<Option<TrackedVec>, String> {
    let tracker = img.tracker.as_ref();
    if use_flate {
        Ok(Some(zlib_compress(&img.pixels, tracker)?))
    } else if opts.level == 2 {
        Ok(Some(rle_encode_ps(&img.pixels, tracker)?))
    } else {
        Ok(None)
    }
}

fn encode_ps_payload(
    img: &ImageData,
    opts: &Options,
    use_flate: bool,
) -> Result<TrackedVec, String> {
    let tracker = img.tracker.as_ref();
    if opts.level < 2 {
        return ascii_hex_raw(&img.pixels, tracker);
    }
    let compressed = compress_ps_pixels(img, opts, use_flate)?;
    let src = compressed.as_deref().unwrap_or(&img.pixels);
    if opts.ascii85 {
        ascii85_encode(src, tracker)
    } else {
        ascii_hex_encode(src, tracker)
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_page_slice(
    out: &mut dyn Write,
    img: &ImageData,
    opts: &Options,
    use_flate: bool,
    page_num: u32,
    (tx, ty): (f64, f64),
    is_eps: bool,
    payload: PsPagePayload<'_>,
) -> Result<(), String> {
    let DrawBounds {
        rot_deg,
        draw_w,
        draw_h,
        ..
    } = compute_draw_bounds(img, opts)?;

    let _ = writeln!(out, "%%Page: {page_num} {page_num}");
    let _ = writeln!(out, "gsave");
    let _ = writeln!(out, "100 dict begin");
    if tx != 0.0 || ty != 0.0 {
        let _ = writeln!(out, "{tx:.6} {ty:.6} translate");
    }
    match rot_deg {
        90 => {
            let _ = writeln!(out, "{draw_w:.6} 0 translate 90 rotate");
            let _ = writeln!(out, "{draw_h:.6} {draw_w:.6} scale");
        }
        180 => {
            let _ = writeln!(out, "{draw_w:.6} {draw_h:.6} translate 180 rotate");
            let _ = writeln!(out, "{draw_w:.6} {draw_h:.6} scale");
        }
        270 => {
            let _ = writeln!(out, "0 {draw_h:.6} translate 270 rotate");
            let _ = writeln!(out, "{draw_h:.6} {draw_w:.6} scale");
        }
        _ => {
            let _ = writeln!(out, "{draw_w:.6} {draw_h:.6} scale");
        }
    }

    if opts.level >= 2 {
        let cs = if img.is_cmyk {
            "/DeviceCMYK"
        } else if img.components == 3 {
            "/DeviceRGB"
        } else {
            "/DeviceGray"
        };
        let comp_filter = if use_flate {
            " /FlateDecode filter"
        } else if opts.level == 2 {
            " /RunLengthDecode filter"
        } else {
            ""
        };
        let enc_filter = if opts.ascii85 {
            "/ASCII85Decode filter"
        } else {
            "/ASCIIHexDecode filter"
        };
        let _ = writeln!(out, "% PostScript Level {} only.", opts.level);
        let _ = writeln!(out, "{cs} setcolorspace");
        let decode = if img.is_cmyk {
            "[0 1 0 1 0 1 0 1]"
        } else if img.components == 3 {
            "[0 1 0 1 0 1]"
        } else {
            "[0 1]"
        };
        let interp = if opts.interpolate { "true" } else { "false" };
        let _ = writeln!(out, "{{ % exec");
        let _ = writeln!(out, " /im_stream currentfile {enc_filter}{comp_filter} def");
        let _ = writeln!(out, " <<");
        let _ = writeln!(out, "  /ImageType 1");
        let _ = writeln!(out, "  /Width {}", img.width);
        let _ = writeln!(out, "  /Height {}", img.height);
        let _ = writeln!(
            out,
            "  /ImageMatrix [ {} 0 0 -{} 0 {} ]",
            img.width, img.height, img.height
        );
        let _ = writeln!(out, "  /BitsPerComponent {}", img.bps);
        let _ = writeln!(out, "  /Interpolate {interp}");
        let _ = writeln!(out, "  /Decode {decode}");
        let _ = writeln!(out, "  /DataSource im_stream");
        let op = if opts.imagemask && img.bps == 1 && img.components == 1 {
            "imagemask"
        } else {
            "image"
        };
        let _ = writeln!(out, " >> {op}");
        let _ = writeln!(out, " im_stream status {{ im_stream flushfile }} if");
        let _ = writeln!(out, "}}");
        let _ = writeln!(out, "exec");
        write_ps_payload(out, payload)?;
    } else {
        // PostScript Level 1
        let row_bytes = if img.bps == 1 {
            (img.width as usize).div_ceil(8)
        } else {
            (img.width as usize) * usize::from(img.components)
        };
        let _ = writeln!(out, "/scanLine {row_bytes} string def");
        let _ = writeln!(out, "{} {} {}", img.width, img.height, img.bps);
        let _ = writeln!(out, "[{} 0 0 -{} 0 {}]", img.width, img.height, img.height);
        let _ = writeln!(out, "{{currentfile scanLine readhexstring pop}} bind");
        if img.components >= 3 {
            let _ = writeln!(out, "false {}", img.components);
            let _ = writeln!(out, "colorimage");
        } else {
            let _ = writeln!(out, "image");
        }
        write_ps_payload(out, payload)?;
    }

    if !is_eps {
        let _ = writeln!(out, "showpage");
    }
    let _ = writeln!(out, "end");
    let _ = writeln!(out, "grestore");
    Ok(())
}

fn open_and_seek_input(
    path: &std::path::Path,
    opts: &Options,
) -> Result<TiffFile<BoxedIo>, String> {
    let mut tf = open_tiff_read(path, opts.max_mem_mib)?;
    if let Some(off) = opts.dir_offset {
        if let Err(e) = tf.set_sub_directory(off) {
            return Err(format!("{}: invalid offset {off}: {e}", path.display()));
        }
    } else if let Some(d) = opts.dir_index {
        match tf.set_directory(d) {
            Ok(true) => {}
            Ok(false) => return Err(format!("{}: missing directory {d}", path.display())),
            Err(e) => return Err(format!("{}: directory {d} error: {e}", path.display())),
        }
    }
    Ok(tf)
}

fn write_ps_header(
    out: &mut dyn Write,
    opts: &Options,
    bb_w: f64,
    bb_h: f64,
    fixed_pages: Option<usize>,
    is_eps: bool,
) {
    let title = opts
        .title
        .as_ref()
        .map_or_else(|| opts.inputs[0].display().to_string(), Clone::clone);
    if is_eps {
        let _ = writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0");
    } else {
        let _ = writeln!(out, "%!PS-Adobe-3.0");
    }
    let _ = writeln!(out, "%%Creator: {}", sanitize_dsc_text(&opts.creator));
    let _ = writeln!(out, "%%Title: {}", sanitize_dsc_text(&title));
    let _ = writeln!(out, "%%DocumentData: Clean7Bit");
    let _ = writeln!(out, "%%Origin: 0 0");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let _ = writeln!(
        out,
        "%%BoundingBox: 0 0 {} {}",
        bb_w.ceil().max(0.0) as u64,
        bb_h.ceil().max(0.0) as u64
    );
    if let Some(orient) = opts.page_orientation {
        let _ = writeln!(out, "%%PageOrientation: {orient}");
    }
    let _ = writeln!(out, "%%LanguageLevel: {}", opts.level);
    if is_eps {
        let _ = writeln!(out, "%%Pages: 1");
    } else if let Some(n) = fixed_pages {
        let _ = writeln!(out, "%%Pages: {n}");
    } else {
        let _ = writeln!(out, "%%Pages: (atend)");
    }
    let _ = writeln!(out, "%%EndComments");

    if !is_eps {
        let _ = writeln!(out, "%%BeginSetup");
        if opts.duplex {
            let tumble = if opts.top_edge_bind { "true" } else { "false" };
            let _ = writeln!(out, "<< /Duplex true /Tumble {tumble} >> setpagedevice");
        }
        if !opts.deadzone && opts.level >= 2 {
            let _ = writeln!(out, "gsave newpath clippath pathbbox grestore");
            let _ = writeln!(
                out,
                "/dzUry exch def /dzUrx exch def /dzLly exch def /dzLlx exch def"
            );
            let _ = writeln!(out, "dzLlx dzLly translate");
            let _ = writeln!(out, "currentpagedevice /PageSize known {{");
            let _ = writeln!(out, "  currentpagedevice /PageSize get aload pop");
            let _ = writeln!(out, "  dzUry dzLly sub exch div exch");
            let _ = writeln!(out, "  dzUrx dzLlx sub exch div");
            let _ = writeln!(out, "  2 copy gt {{ exch }} if pop");
            let _ = writeln!(out, "  dup 1 lt {{ dup scale }} {{ pop }} ifelse");
            let _ = writeln!(out, "}} if");
        }
        let _ = writeln!(out, "%%EndSetup");
    }
}

/// Emits PostScript pages for `img` slices.
#[doc(hidden)]
pub fn emit_image_pages(
    out: &mut dyn Write,
    img: &ImageData,
    slices: &[(f64, f64)],
    opts: &Options,
    page_counter: &mut u32,
    is_eps: bool,
) -> Result<(), String> {
    let use_flate = opts.level >= 3 && is_likely_highly_compressible(&img.pixels);
    if slices.len() == 1 && opts.level >= 2 && opts.ascii85 {
        let compressed = compress_ps_pixels(img, opts, use_flate)?;
        let src = compressed.as_deref().unwrap_or(&img.pixels);
        *page_counter = page_counter.saturating_add(1);
        return emit_page_slice(
            out,
            img,
            opts,
            use_flate,
            *page_counter,
            slices[0],
            is_eps,
            PsPagePayload::StreamAscii85(src),
        );
    }
    let payload = encode_ps_payload(img, opts, use_flate)?;
    for &(tx, ty) in slices {
        *page_counter = page_counter.saturating_add(1);
        emit_page_slice(
            out,
            img,
            opts,
            use_flate,
            *page_counter,
            (tx, ty),
            is_eps,
            PsPagePayload::PreEncoded(&payload),
        )?;
    }
    Ok(())
}

/// Runs `tiff2ps` with CLI arguments (without `argv[0]`).
pub fn run<W1: Write, W2: Write>(args: &[String], out: &mut W1, err: &mut W2) -> i32 {
    dispatch_tool("tiff2ps", args, out, err, run_inner)
}

/// Executes `tiff2ps` directly into `&mut dyn Write`.
#[doc(hidden)]
pub fn run_inner(args: &[String], out: &mut dyn Write, _err: &mut dyn Write) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        let _ = write!(out, "{USAGE}");
        return Ok(());
    }

    // Extract first image before creating any `-O` output file so bad inputs do not clobber files.
    let mut tf0 = open_and_seek_input(&opts.inputs[0], &opts)?;
    let img0 = extract_ps_image(&mut tf0, &opts)?;
    let (slices0, bb_w0, bb_h0) = compute_viewport_offsets(&img0, &opts)?;
    let is_eps = opts.eps.unwrap_or(false);
    let single_pass_known = !opts.all_dirs && opts.inputs.len() == 1;
    let fixed_pages = if single_pass_known {
        Some(slices0.len())
    } else {
        None
    };

    let mut out_file_handle;
    let target: &mut dyn Write = if let Some(out_path) = &opts.out_file {
        out_file_handle = match File::create(out_path) {
            Ok(f) => f,
            Err(e) => return Err(format!("tiff2ps: {}: {e}", out_path.display())),
        };
        &mut out_file_handle
    } else {
        out
    };
    let buf_cap = if opts.max_mem_mib.is_some_and(|mib| mib > 0 && mib < 16) {
        256 * 1024
    } else {
        2 * 1024 * 1024
    };
    let mut bw = BufWriter::with_capacity(buf_cap, target);

    write_ps_header(&mut bw, &opts, bb_w0, bb_h0, fixed_pages, is_eps);

    let mut page_counter = 0u32;
    emit_image_pages(&mut bw, &img0, &slices0, &opts, &mut page_counter, is_eps)?;
    drop(img0);

    if opts.all_dirs {
        while map_tiff_err("directory read error", tf0.read_directory())? {
            let img = extract_ps_image(&mut tf0, &opts)?;
            let (slices, _, _) = compute_viewport_offsets(&img, &opts)?;
            emit_image_pages(&mut bw, &img, &slices, &opts, &mut page_counter, is_eps)?;
        }
    }
    drop(tf0);

    for path in opts.inputs.iter().skip(1) {
        let mut tf = open_and_seek_input(path, &opts)?;
        loop {
            let img = extract_ps_image(&mut tf, &opts)?;
            let (slices, _, _) = compute_viewport_offsets(&img, &opts)?;
            emit_image_pages(&mut bw, &img, &slices, &opts, &mut page_counter, is_eps)?;
            if !opts.all_dirs {
                break;
            }
            if !map_tiff_err("directory read error", tf.read_directory())? {
                break;
            }
        }
    }

    if !is_eps {
        let _ = writeln!(bw, "%%Trailer");
        if fixed_pages.is_none() {
            let _ = writeln!(bw, "%%Pages: {page_counter}");
        }
    }
    let _ = writeln!(bw, "%%EOF");
    map_io_err("write error", bw.flush())
}
